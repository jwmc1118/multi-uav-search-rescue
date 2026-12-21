"""U 노드 κ (확정 여부) 점검 — 모델 (models/role/net.py) 이 결정 차례마다 만드는 그래프의 κ 가 정의 (env/role/graph_obs.py) 와 같은지.

    python -m tests.role.test_kappa

κ_j (UAV i 의 그래프, role · rescue · explore 그래프 공통):
    1 = j 가 이번 이벤트에서 재결정하지 않음 (env 관측 team_kappa) 또는 i 보다 먼저 결정을 끝냄 (같은 그룹 번호 순)
    i 자신은 0
UAV 0~3 은 한 그룹, UAV 4 는 그룹 밖 (그래프에 없음 — κ 0). 역할은 행동을 주어 고정 (taken = 학습 재생 경로) — UAV 0 RESCUE, 1 EXPLORE,
2 RETURN, 3 EXPLORE:
[1] id 순서 (learn_learn_learn): UAV 마다 역할 -> 바로 구조 / 1 단계 그래프, 그래프마다 κ (뒤 차례 UAV 는 아직 0 — UAV 1 의
    1 단계 그래프에서 UAV 2 · 3 은 0)
[2] id 순서 (learn_cbba_utility): 앞 차례 RESCUE UAV 0 은 생존자가 없어도 κ = 1, 목표 = 현재 위치 (목표 없음)
[3] 한 대 재결정 (UAV 2 만, 이벤트 "2"): 다른 그룹 UAV 는 모두 1 (재결정 안 함), 자신 0, 그룹 밖 0
"""
import numpy as np
import torch

from env.core.modes import Mode
from env.role.graph_obs import U_FEATURES
from tests.role.test_cbba import _model, as_torch
from tests.role.test_events_targeted import add_victim, fresh
from tests.role.test_explore import connect, line, place, set_front, tick

K = U_FEATURES.index("kappa")                     # U 노드 κ 열 (마지막, 9)

E, R, D = Mode.EXPLORE.value, Mode.RESCUE.value, Mode.RETURN.value
LLL = {"role": "learn", "rescue": "learn", "explore": "learn"}
CBBAU = {"role": "learn", "rescue": "cbba", "explore": "utility"}
ROLES = [R, E, D, E, E]                                               # UAV 4 는 재결정하지 않음 (그룹 밖) — 값은 무시


def scene(components=LLL):
    sim = fresh(5, components=components)
    place(sim, [(15, 10), (15, 14), (15, 18), (15, 22), (2, 38)])
    connect(sim, [[0, 1, 2, 3], [4]])
    set_front(sim, line(25, 5, 30))
    add_victim(sim, (15, 8), deadline=100)
    tick(sim)
    sim.agents[2].capacity = 1                                        # 부분 귀환 허용 (RETURN 이 마스크 안)
    return sim


def run(sim, events):
    from models.role.net import stack_role_obs
    sim.events = events
    sim._set_decide_order()
    ob = sim.rl_observation()
    model = _model(sim)
    o = stack_role_obs(as_torch(ob))
    S = sim.s_max
    task = [S if r == E else 0 for r in ROLES]                         # RESCUE = 슬롯 0, EXPLORE = 덩어리 0
    taken = {"role": torch.tensor([ROLES]), "task": torch.tensor([task])}
    model.net.debug_trace = []
    with torch.no_grad():
        out = model.net(o, taken=taken)
    return ob, model.net.debug_trace, out["stage"]["rank"], model.net.modes


def expected(ob, i, rank, deciding):
    """정의대로 계산한 κ (UAV i 의 그래프 — role / rescue / s1 공통)."""
    n = len(ROLES)
    group = ob["group"][i] > 0.5
    rr = rank["role"][0].numpy()
    out = np.zeros(n)
    for j in range(n):
        if j == i or not group[j]:
            continue                                                  # 자신 · 그룹 밖
        out[j] = float(j not in deciding or rr[j] < rr[i])            # 재결정 안 함 또는 앞 차례에 결정을 끝냄
    return out


def check(sim, events, tag):
    ob, trace, rank, modes = run(sim, events)
    deciding = {j for j in range(len(ROLES)) if events[j]}
    n_graph, stages = 0, set()
    for e in trace:
        kap = e["graph"]["x"]["U"][..., K].numpy()
        for r, i in enumerate(e["graph"]["ii"].tolist()):
            want = expected(ob, i, rank, deciding)
            assert np.array_equal(kap[r], want), (tag, e["stage"], i, kap[r], want)
            n_graph += 1
            stages.add(e["stage"])
    assert n_graph > 0
    seq = {k: [int(j) for j in np.argsort(v[0].numpy()) if v[0, j] > 0] for k, v in rank.items()}
    return n_graph, seq, trace, sorted(stages)


def main():
    sim = scene()
    n, seq, trace, st = check(sim, [{"periodic"}] * 4 + [set()], "id")
    assert seq["role"] == [0, 1, 2, 3] and seq["s1"] == [1, 3] and st == ["rescue", "role", "s1"], (seq, st)
    stages = [(e["stage"], e["graph"]["ii"].tolist()) for e in trace]
    assert stages == [("role", [0]), ("rescue", [0]), ("role", [1]), ("s1", [1]), ("role", [2]), ("role", [3]), ("s1", [3])], stages
    k1 = next(e["graph"]["x"]["U"][0, :, K].numpy() for e in trace if e["stage"] == "s1" and e["graph"]["ii"].tolist() == [1])
    assert k1.tolist() == [1.0, 0.0, 0.0, 0.0, 0.0], k1               # UAV 1 의 1 단계: 앞 차례 0 만 1, 뒤 차례 2 · 3 은 0
    g2 = next(e["graph"] for e in trace if e["stage"] == "role" and e["graph"]["ii"].tolist() == [2])
    assert g2["edge"]["UF"][0, 1, 0, 1].item() == 1.0                  # UAV 2 의 역할 그래프: UAV 1 이 고른 덩어리 0 (U–F asg 간선)
    assert g2["x"]["U"][0, 1, K].item() == 1.0 and g2["edge"]["UF"][0, 3, 0, 1].item() == 0.0   # 뒤 차례 UAV 3 은 아직 덩어리 없음
    print(f"[1] learn_learn_learn id order: role {seq['role']}, stage 1 {seq['s1']}, graphs in order {stages} — κ matches the "
          f"common definition in {n} graphs {st} (UAV 1's stage-1 graph: UAV 0 done 1, later UAVs 2 / 3 still 0; out-of-group UAV 4 0)")
    sim = scene(components=CBBAU)
    n, seq, trace, st = check(sim, [{"periodic"}] * 4 + [set()], "cbba")
    g1 = next(e["graph"] for e in trace if e["stage"] == "role" and e["graph"]["ii"].tolist() == [1])
    u0 = g1["x"]["U"][0, 0].numpy()                                   # UAV 1 의 그래프에서 앞 차례 RESCUE UAV 0
    GX, RR = U_FEATURES.index("goal_x"), U_FEATURES.index("role_rescue")
    assert u0[K] == 1.0 and np.allclose(u0[GX:GX + 2], u0[0:2]) and u0[RR] == 1.0, u0
    print(f"[2] learn_cbba_utility id order: role {seq['role']} — previous RESCUE UAV 0 has κ 1 with no survivor yet (goal = its "
          f"position, role RESCUE) in UAV 1's graph; κ matches in {n} graphs {st}")
    sim = scene()
    n, _, _, st = check(sim, [set(), set(), {"2"}, set(), set()], "single")
    print(f"[3] single re-decision (UAV 2, event 2): κ = 1 for the non-deciding group UAVs, 0 for itself / out-of-group "
          f"({n} graphs {st})")
    print("test_kappa: all ok")


if __name__ == "__main__":
    main()

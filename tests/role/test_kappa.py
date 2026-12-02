"""U 노드 κ (확정 여부) 점검 — 모델 (models/role/net.py) 이 결정 차례마다 만드는 그래프의 κ 가 정의 (env/role/graph_obs.py) 와 같은지.

    python -m tests.role.test_kappa

κ_j (UAV i 의 그래프, 단계별):
    역할 단계 (role · rescue 그래프)  1 = j 가 이번 이벤트에서 재결정하지 않음 (env 관측 team_kappa) 또는 i 보다 먼저 역할을 정함
    탐색 1 단계 (explore 그래프)     1 = j 가 이번 1 단계에 참여하지 않음 또는 i 보다 먼저 덩어리를 고름
    i 자신 · 메모리 노드는 0
UAV 0~3 은 한 그룹, UAV 4 는 그룹 밖 (메모리 노드). 역할은 행동을 주어 고정 (taken = 학습 재생 경로) — UAV 0 RESCUE, 1 EXPLORE,
2 RETURN, 3 EXPLORE:
[1] id 순서 (learn_learn_learn) 그룹 모드: 역할 단계 (role · rescue 그래프) · 탐색 1 단계 그래프마다 κ
[2] id 순서 (learn_cbba_utility): 앞 차례 RESCUE UAV 0 은 생존자가 없어도 κ = 1, 목표 = 현재 위치 (목표 없음)
[3] 한 대 재결정 (UAV 2 만, 이벤트 "2"): 다른 연결 UAV 는 모두 1 (재결정 안 함), 자신 0, 메모리 노드 0
[4] learn_llf_learn: UAV 0 의 RESCUE 가 구조 할당을 못 받은 fallback (행동 task = 덩어리) -> 탐색 1 단계에 참여 (κ 0 에서 시작),
    같은 정의
"""
import numpy as np
import torch

from env.core.modes import Mode
from tests.role.test_cbba import _model, as_torch
from tests.role.test_events_targeted import add_victim, fresh
from tests.role.test_explore import connect, line, place, set_front, tick

E, R, D = Mode.EXPLORE.value, Mode.RESCUE.value, Mode.RETURN.value
LLL = {"role": "learn", "rescue": "learn", "explore": "learn"}
CBBAU = {"role": "learn", "rescue": "cbba", "explore": "utility"}
LLFL = {"role": "learn", "rescue": "llf", "explore": "learn"}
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


def run(sim, events, fallback=()):
    from models.role.net import stack_role_obs
    sim.events = events
    sim._set_decide_order()
    ob = sim.rl_observation()
    model = _model(sim)
    o = stack_role_obs(as_torch(ob))
    S = sim.s_max
    task = [S if (r == E or j in fallback) else 0 for j, r in enumerate(ROLES)]   # RESCUE = 슬롯 0 (fallback = 덩어리 0), EXPLORE = 덩어리 0
    taken = {"role": torch.tensor([ROLES]), "task": torch.tensor([task])}
    model.net.debug_trace = []
    with torch.no_grad():
        out = model.net(o, taken=taken)
    return ob, model.net.debug_trace, out["stage"]["rank"], model.net.modes


def expected(ob, stage, i, rank, deciding, modes, fallback=()):
    """정의대로 계산한 κ (UAV i 의 그래프, stage = role / rescue / s1)."""
    n = len(ROLES)
    group = ob["group"][i] > 0.5
    rr, rs = rank["role"][0].numpy(), rank["s1"][0].numpy()
    part = {j for j in deciding if ROLES[j] == E or j in fallback} if modes["explore"] == "learn" else set()   # 1 단계 참여자
    out = np.zeros(n)
    for j in range(n):
        if j == i or not group[j]:
            continue                                                  # 자신 · 메모리 노드
        if stage in ("role", "rescue"):                               # 역할 단계: 재결정 안 함 또는 앞 차례에 역할을 정함
            out[j] = float(j not in deciding or rr[j] < rr[i])
        else:                                                         # 1 단계: 참여하지 않음 또는 앞 차례에 덩어리를 고름
            out[j] = float(j not in part or rs[j] < rs[i])
    return out


def check(sim, events, tag, fallback=()):
    ob, trace, rank, modes = run(sim, events, fallback)
    deciding = {j for j in range(len(ROLES)) if events[j]}
    n_graph, stages = 0, set()
    for e in trace:
        kap = e["graph"]["x"]["U"][..., 12].numpy()
        for r, i in enumerate(e["graph"]["ii"].tolist()):
            want = expected(ob, e["stage"], i, rank, deciding, modes, fallback)
            assert np.array_equal(kap[r], want), (tag, e["stage"], i, kap[r], want)
            n_graph += 1
            stages.add(e["stage"])
    assert n_graph > 0
    seq = {k: [int(j) for j in np.argsort(v[0].numpy()) if v[0, j] > 0] for k, v in rank.items()}
    return n_graph, seq, trace, sorted(stages)


def main():
    sim = scene()
    n, seq, _, st = check(sim, [{"periodic"}] * 4 + [set()], "id")
    assert seq["role"] == [0, 1, 2, 3] and seq["s1"] == [1, 3] and st == ["rescue", "role", "s1"], (seq, st)
    print(f"[1] learn_learn_learn id order: role {seq['role']}, stage 1 {seq['s1']} — κ matches the stage definition in {n} "
          f"graphs {st} (role stage: earlier role turns 1; stage 1: non-participants 1, earlier picks 1; memory node 4 always 0)")
    sim = scene(components=CBBAU)
    n, seq, trace, st = check(sim, [{"periodic"}] * 4 + [set()], "cbba")
    g1 = next(e["graph"] for e in trace if e["stage"] == "role" and e["graph"]["ii"].tolist() == [1])
    u0 = g1["x"]["U"][0, 0].numpy()                                   # UAV 1 의 그래프에서 앞 차례 RESCUE UAV 0
    assert u0[12] == 1.0 and np.allclose(u0[6:8], u0[0:2]) and u0[4] == 1.0, u0
    print(f"[2] learn_cbba_utility id order: role {seq['role']} — previous RESCUE UAV 0 has κ 1 with no survivor yet (goal = its "
          f"position, role RESCUE) in UAV 1's graph; κ matches in {n} graphs {st}")
    sim = scene()
    n, _, _, st = check(sim, [set(), set(), {"2"}, set(), set()], "single")
    print(f"[3] single re-decision (UAV 2, event 2): κ = 1 for the non-deciding group UAVs, 0 for itself / memory node "
          f"({n} graphs {st})")
    sim = scene(components=LLFL)
    n, seq, _, st = check(sim, [{"periodic"}] * 4 + [set()], "fallback", fallback=(0,))
    assert seq["s1"] == [0, 1, 3], seq
    print(f"[4] learn_llf_learn, UAV 0 RESCUE without assignment (fallback EXPLORE): role {seq['role']}, stage 1 "
          f"{seq['s1']} — same κ definition ({n} graphs {st})")
    print("test_kappa: all ok")


if __name__ == "__main__":
    main()

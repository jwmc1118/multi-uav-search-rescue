"""S 노드 claim · F 노드 claim_frac (models/role/net.py build — 순차 디코딩 차례마다 계산) 점검 (CPU).

    python -m tests.role.test_claim

장면 (test_kappa scene, learn_learn_learn): UAV 0 – 3 한 그룹, 생존자 1 명, frontier 덩어리. UAV 0 은 미리 그 생존자를 목표로 둔다.
UAV 0 – 3 모두 재결정 (그룹 안 번호 순), 행동 = UAV 0 RESCUE (생존자), UAV 1 EXPLORE (덩어리 0), UAV 2 RETURN, UAV 3 EXPLORE (덩어리 0).
[1] 모든 결정 그래프에서 claim = OR_{u: κ_u = 1} (U–S is_target), claim_frac = Σ_{u: κ_u = 1} (U–F assigned) / |U|
[2] UAV 0 의 역할 그래프: 자신의 목표 생존자 (U–S is_target = 1) 는 claim 0 — 결정 UAV 자신은 세지 않는다
[3] 앞 차례 결정이 다음 차례 그래프에 반영: UAV 0 이 생존자를 고른 뒤 UAV 1 의 그래프에서 그 생존자 claim 1,
    UAV 1 이 덩어리 0 을 고른 뒤 UAV 2 · 3 의 그래프에서 덩어리 0 claim_frac = 1 / 4 (그 전 UAV 1 의 explore 그래프에서는 0)
"""
import numpy as np
import torch

from env.role.graph_obs import F_FEATURES, S_FEATURES, U_FEATURES
from tests.role.test_cbba import _model, as_torch
from tests.role.test_kappa import ROLES, scene

KAP = U_FEATURES.index("kappa")
SC, FC_ = S_FEATURES.index("claim"), F_FEATURES.index("claim_frac")


def main():
    from models.role.net import stack_role_obs
    sim = scene()
    vid = len(sim.targets) - 1                                       # scene 이 넣은 생존자
    sim._assign_rescue(0, vid)                                       # UAV 0 의 지금 목표 = 그 생존자
    sim.events = [{"periodic"}] * 4 + [set()]
    sim._set_decide_order()
    ob = sim.rl_observation()
    model = _model(sim)
    S = sim.s_max
    taken = {"role": torch.tensor([ROLES]), "task": torch.tensor([[S if r == 0 else 0 for r in ROLES]])}
    assert ROLES[:4] == [1, 0, 2, 0], ROLES                          # R, E, D, E (Mode 값: EXPLORE 0, RESCUE 1, RETURN 2)
    model.net.debug_trace = []
    with torch.no_grad():
        out = model.net(stack_role_obs(as_torch(ob)), taken=taken)
    tr = model.net.debug_trace
    assert int(out["actions"]["task"][0, 0]) == 0 and ob["agents"][0]["s_ids"][0] == vid    # UAV 0 이 고른 생존자 = vid

    # [1] 식 그대로
    for e in tr:
        g = e["graph"]
        x, ed, m = g["x"], g["edge"], g["mask"]
        kap = (x["U"][..., KAP] > 0.5) & m["U"]
        s_want = ((ed["US"][..., 2] > 0.5) & kap[:, :, None]).any(1).float()
        f_want = ((ed["UF"][..., 1] > 0.5) & kap[:, :, None]).sum(1).float() / m["U"].sum(1, keepdim=True).float()
        assert torch.equal(x["S"][..., SC], s_want) and torch.allclose(x["F"][..., FC_], f_want), e["stage"]

    def graph(stage, i):
        return next(e["graph"] for e in tr if e["stage"] == stage and e["graph"]["ii"].tolist() == [i])

    def s_claim(g, i):
        j = int(np.flatnonzero(ob["agents"][i]["s_ids"] == vid)[0])
        return float(g["x"]["S"][0, j, SC]), float(g["edge"]["US"][0, i, j, 2])

    # [2] 자신의 목표는 claim 에 없음
    c0, own_t = s_claim(graph("role", 0), 0)
    assert own_t == 1.0 and c0 == 0.0, (own_t, c0)
    # [3] 앞 차례 결정 반영
    c1, _ = s_claim(graph("role", 1), 1)
    assert c1 == 1.0, c1
    f1 = float(graph("s1", 1)["x"]["F"][0, 0, FC_])
    f2 = float(graph("role", 2)["x"]["F"][0, 0, FC_])
    f3 = float(graph("role", 3)["x"]["F"][0, 0, FC_])
    assert f1 == 0.0 and f2 == f3 == 0.25, (f1, f2, f3)
    c2, _ = s_claim(graph("role", 2), 2)
    assert c2 == 1.0, c2
    print(f"[1] claim / claim_frac == formula over κ teammates on {len(tr)} decision graphs")
    print(f"[2] UAV 0 role graph: own target (U–S is_target {own_t:.0f}) -> claim {c0:.0f}")
    print(f"[3] after UAV 0 picks the survivor: claim in UAV 1 / 2 graphs = {c1:.0f} / {c2:.0f}; blob 0 claim_frac: UAV 1 explore "
          f"graph {f1:.2f} -> UAV 2 / 3 role graphs {f2:.2f} / {f3:.2f}")
    print("test_claim: all ok")


if __name__ == "__main__":
    main()

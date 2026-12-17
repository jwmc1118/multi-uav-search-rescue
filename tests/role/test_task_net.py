"""rescue / explore 네트워크 · 그래프 특징 점검 (작은 맵 / 몇 step, ray 학습 불필요).

    python -m tests.role.test_task_net

[1] 특징: U 노드 10 차원 (이름 순서, κ 마지막), 그룹 context 5 차원 (ω 포함), U–U 간선 (Δx, Δy), S–F 간선 = 생존자마다 가까운 덩어리 kNN (동률 포함) · 차원 3
    (S–F 는 knn_edges true 설정, 기본 false 면 kNN 간선 없음)
[3] rescue / explore 네트워크: RESCUE 차례면 F logit 전부 마스크, EXPLORE 차례면 S 전부 마스크, 출력 확률 합 1 —
    GNN 구조 설정마다 (test_gnn STRUCTURES)
"""
import torch

from env.role.graph_obs import CONTEXT_FEATURES, EDGE_FEATURES, FC, FU, U_FEATURES
from models.role.net import MASK_VALUE
from tests.role.test_gnn import STRUCTURES, make, obs_t


def rollout_traces(steps=40, seed=1, gnn=None):
    """학습 모델 (무작위 가중치) 로 몇 step — 차례별 그래프 trace 와 관측. gnn = GNN 구조 설정 (test_gnn STRUCTURES)."""
    env, prep, m = make(gnn=gnn)
    env.seed(seed)
    obs = env.reset()
    out = []
    for _ in range(steps):
        trace = []
        m.net.debug_trace = trace
        with torch.no_grad():
            m({"obs": obs_t(prep, obs)}, [], None)
        out.append((trace, obs, m.net.knn_k, env.sim.s_max))
        obs, _, done, _ = env.step({k: [int(x) for x in m.last_out["actions"][k][0]] for k in ("role", "task")})
        if done:
            break
    m.net.debug_trace = None
    return out


def check_features(traces):
    from models.role.net import knn_adj
    base = ("x", "y", "cap", "role_explore", "role_rescue", "role_return", "goal_x", "goal_y", "depot_bfs")
    assert U_FEATURES == base + ("kappa",) and FU == 10
    assert CONTEXT_FEATURES == ("rho_undiscovered", "eta_unobserved", "nu_found_unrescued", "omega_group", "time_elapsed") and FC == 5
    assert EDGE_FEATURES["UU"] == ("dx", "dy")
    assert EDGE_FEATURES["SF"] == ("dx", "dy", "bfs")
    n_sf = 0
    for trace, ob, k, _ in traces:
        for e in trace:
            g = e["graph"]
            assert g["x"]["U"].shape[-1] == FU and g["ctx"].shape[-1] == FC and g["edge"]["SF"].shape[-1] == 3
            assert g["edge"]["UU"].shape[-1] == 2
            for r, i in enumerate(g["ii"].tolist()):
                d = torch.as_tensor(ob["agents"][i]["sf_dist"])[None]
                mS, mF = g["mask"]["S"][r:r + 1], g["mask"]["F"][r:r + 1]
                want = knn_adj(d, mS, k, mF)[0]
                assert torch.equal(g["adj"]["SF"][r], want)
                if mS.any() and mF.any():                              # 유효 생존자마다 min(k, 덩어리 수) 개 이상 (동률 포함)
                    deg = want.sum(-1)[mS[0]]
                    assert int(deg.min()) >= min(k, int(mF.sum()))
                    n_sf += int(want.sum())
    assert n_sf > 0
    print(f"[1] features: U {FU} ({', '.join(U_FEATURES)}), context {FC} ({', '.join(CONTEXT_FEATURES)}), "
          f"S–F edges {n_sf} (each survivor -> nearest {traces[0][2]} blobs incl. ties, dim 3)")


def check_task_masks(traces, gnn=None):
    seen = {"rescue": 0, "s1": 0}
    for trace, ob, _, T in traces:
        for e in trace:
            st, lg = e["stage"], e["logits"]
            if st not in seen:
                continue
            seen[st] += lg.shape[0]
            blocked = lg[:, T:] if st == "rescue" else lg[:, :T]
            assert (blocked <= MASK_VALUE / 2).all(), st
            p = torch.softmax(lg, -1)
            assert torch.allclose(p.sum(-1), torch.ones(lg.shape[0]), atol=1e-5)
            assert float(p[:, T:].sum() if st == "rescue" else p[:, :T].sum()) < 1e-6
    assert seen["rescue"] > 0 and seen["s1"] > 0, seen
    print(f"[3] task network {gnn}: RESCUE rows {seen['rescue']} -> all F logits masked; EXPLORE rows {seen['s1']} -> all S "
          f"masked; probabilities sum to 1")


if __name__ == "__main__":
    from training.catalog import register_all
    register_all()
    for gs in STRUCTURES:
        tr = rollout_traces(gnn=gs)
        if gs["knn_edges"]:
            check_features(tr)
        check_task_masks(tr, gs)
    print("test_task_net: all ok")

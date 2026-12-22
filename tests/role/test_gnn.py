"""세 네트워크 (역할 선택 / rescue / explore) 의 이종 그래프 GNN + 연결성 보상 점검 (CPU 로 충분).

    python -m tests.role.test_gnn

[1] 그래프 구성 (모델이 직접 env 를 굴리며 순차 디코딩 trace 를 매 step 검사):
    노드 · 간선 차원 (U 11, S 4, F 4, context 7 / UU 3, US 3, UF 2, SS 3, SF 3), U 노드 = 결정 UAV 의 현재 통신 그룹 (역할 무관,
    세 네트워크 같음), S 노드 = 그룹이 아는 생존자만, 값: 절대 위치, 에너지 e / B, d_kn depot BFS, 그룹 context [ρ, η, ν, c_bl, c_dem,
    ω^g_i, t / T_max] (ω = 결정 UAV 자신의 team_omega, c_bl = backlog, c_dem = N_T / (N_T + |U| q_max)), U–U 간선 = (Δx, Δy, BFS(a, b)), U–S BFS 와 ETA 기반 σ, 앞 차례
    RESCUE 결정이 뒤 그래프에 반영
[1b] σ: 용량 0 이면 depot 경유 ETA = BFS(l, depot) + BFS(depot, s), 용량 > 0 이면 ETA = BFS(l, s)
[2] attention 집계 순열 불변, 패딩 노드 무영향 (출력 0), U–S 간선 갱신도 순열 불변
[3] 2-hop: A–B–C 사슬에서 L = 1 이면 C 가 A 에 안 닿고 L = 2 면 닿음
[4] 그룹 연결도 ω^g_i = (|U_i| - 1) / (|U| - 1) (U_i = 통신 그룹): 그룹 {3, 2} -> 3 쪽 0.5, 2 쪽 0.25
[6] 삭제된 / 모르는 모델 옵션은 에러 없이 무시
[7] kNN 동률 (S–S / S–F): k 번째 이웃과 거리가 같은 이웃은 모두 포함, 노드 순서를 섞어도 인접 · GNN 출력이 같음
[8] 크기 특징 size_feat(n) = min(1, log(1 + n) / log(1 + C_ref)), C_ref = explore.size_ref (null = H + W): 40 x 60 맵이면 100 (이전 고정값과
    같음), critic largest_cluster_size (role_group) 도 같은 함수, size_ref 를 숫자로 주면 그 값, 잘못된 값은 에러
[9] 세 네트워크는 파라미터를 공유하지 않고, 각 네트워크 loss 는 자기 네트워크에만 gradient 를 준다
[10] GNN 구조 설정 조합 (STRUCTURES: gnn.knn_relations · edge_update · n_layers — 기본 ([S2S, S2F], false, 1)):
    관계 (U2U · U2S · U2F + 켠 kNN 관계, S2U · F2U 없음) · 간선 키 · 간선 갱신 모듈 · 층 수, env kNN 간선 거리 (끈 관계면 전부 1),
    추론 (no_grad) forward 와 학습 재생 (grad, taken 행동) forward 가 같은 logits, 손실 backward
[11] 역할 디코더 후보 multi-head attention 요약 (head 수 = gnn.attn_heads): 그래프의 cand_S / cand_F = 그 차례의 rescue_mask (앞 차례 고른 생존자 제외) / explore_mask,
    후보가 0 개면 요약 = 0 벡터 · logits 와 gradient 에 NaN 없음, 후보 밖 노드를 바꿔도 요약이 같음
"""
import copy

import numpy as np
import torch
from ray.rllib.models import ModelCatalog

from env.core.modes import Mode
from env.core.targets import deadline
from env.role.graph_obs import ESF, ESS, EUF, EUS, EUU, FC, FF, FS, FU
from env.role.gym_env import RoleEnv
from models.role.gnn import HeteroGNN
from models.role.net import BASE
from models.role.rllib_model import RoleModel
from training.catalog import register_all
from training.config_loader import load_config

U_CAP, U_ENERGY, U_ROLE, U_GOAL, U_DEPOT = 2, 3, slice(4, 7), slice(7, 9), 9
REL_US = (("S2U", "S", "U", "US"), ("U2S", "U", "S", "US"), ("U2U", "U", "U", "UU"), ("S2S", "S", "S", "SS"))   # GNN 단위 점검용


STRUCTURES = ({"knn_relations": ["S2S", "S2F"], "edge_update": False, "n_layers": 1},     # 기본 (관계 5 개)
              {"knn_relations": [], "edge_update": False, "n_layers": 1},                 # kNN 끔 (관계 3 개)
              {"knn_relations": ["S2S"], "edge_update": True, "n_layers": 1},
              {"knn_relations": ["S2F"], "edge_update": False, "n_layers": 2},
              {"knn_relations": ["S2S", "S2F"], "edge_update": True, "n_layers": 2})


def make(n_agents=None, seed=0, gnn=None):
    """env + 전처리기 + 모델 (무작위 가중치). gnn = model gnn 설정 덮어쓰기 (knn_relations 는 env_config 에도 — load_config 와 같은 규칙)."""
    cfg = load_config()
    cmc = copy.deepcopy(cfg["model"]["custom_model_config"])
    cmc["gnn"] = dict(cmc["gnn"], **(gnn or {}))
    ec = copy.deepcopy(cfg["env_config"])
    ec["knn_relations"] = list(cmc["gnn"]["knn_relations"])
    if n_agents:
        ec["agents"] = [dict(ec["agents"][0]) for _ in range(n_agents)]
    ec["components"] = {"role": "learn", "rescue": "learn", "explore": "learn"}
    env = RoleEnv(ec)
    prep = ModelCatalog.get_preprocessor_for_space(env.observation_space)
    torch.manual_seed(seed)
    m = RoleModel(prep.observation_space, env.action_space, 1, {"custom_model_config": cmc}, "m")
    return env, prep, m


def obs_t(prep, obs):
    return torch.as_tensor(prep.transform(obs))[None]


def check_graph(steps=200):
    env, prep, m = make()
    env.seed(1)
    obs = env.reset()
    sim = env.sim
    T = sim.s_max
    n_rows = n_seq = n_uu = 0
    kinds = set()
    for t in range(steps):
        trace = []
        m.net.debug_trace = trace
        with torch.no_grad():
            m({"obs": obs_t(prep, obs)}, [], None)
        ob = obs
        group = ob["group"] > 0.5
        bel = sim.uav_beliefs()
        rescued_before = {}                                          # 이번 forward 의 앞 role 차례가 RESCUE 로 고른 (UAV -> 생존자 위치)
        acts = m.last_out["actions"]
        first_role = True
        for e in trace:
            g, st = e["graph"], e["stage"]
            kinds.add(st)
            assert g["x"]["U"].shape[-1] == FU == 11 and g["edge"]["UU"].shape[-1] == EUU == 3 and g["ctx"].shape[-1] == FC == 7
            assert g["x"]["S"].shape[-1] == FS and g["x"]["F"].shape[-1] == FF
            assert set(g["edge"]) == set(g["adj"]) == {"UU", "US", "UF", "SS", "SF"}     # 기본 knn_relations [S2S, S2F]
            dims = {"US": EUS, "UF": EUF, "SS": ESS, "SF": ESF}
            assert all(g["edge"][k].shape[-1] == dims[k] for k in g["edge"] if k != "UU")
            for r, i in enumerate(g["ii"].tolist()):
                n_rows += 1
                mU = g["mask"]["U"][r].numpy()
                link = group[i]                                  # U 노드 = 현재 그룹
                assert (mU == link).all() and mU[i], (st, mU)
                xU = g["x"]["U"][r].numpy()
                role_now = xU[:, U_ROLE].argmax(-1)
                omega = sim.group_connectivity()
                assert np.allclose(g["ctx"][r].numpy(), [bel["team_rho"][i], bel["team_eta"][i], bel["team_nu"][i],
                                                         sim.backlog()[i], sim.demand_ratio(), omega[i],
                                                         bel["team_time"][i]], atol=1e-6)
                for l in np.flatnonzero(mU):
                    assert np.allclose(xU[l, 0:2], sim.frame.normalized(sim.agents[l].pos), atol=1e-6)
                    assert abs(xU[l, U_DEPOT] - sim._nd(sim.d_kn(l))) < 1e-6           # d_kn (관측된 free 셀만)
                    assert abs(xU[l, U_ENERGY] - sim.agents[l].energy / sim.agents[l].energy_max) < 1e-6
                sid = [int(x) for x in ob["agents"][i]["s_ids"] if x >= 0]
                assert set(sid) <= set(sim._group_known(sim.comp[i])), "그룹이 모르는 생존자"
                eUS = g["edge"]["US"][r].numpy()
                for s_, ti in enumerate(sid):
                    tg = sim.targets[ti]
                    tau = deadline(tg)
                    assert abs(g["x"]["S"][r, s_, 2] - min(1.0, sim.time / tau)) < 1e-6
                    d_ds = int(sim.group_depot_field[sim.comp[i]][tg.pos])
                    for l in np.flatnonzero(mU):
                        d = sim._dist(l, tg.pos)
                        eta = sim.eta(l, d, d_ds)
                        assert abs(eUS[l, s_, 0] - sim._nd(d)) < 1e-6, "U–S BFS"
                        sig = -1.0 if eta is None else float(np.clip((tau - sim.time - eta) / tau, -1, 1))
                        assert abs(eUS[l, s_, 1] - sig) < 1e-5, ("σ", eUS[l, s_, 1], sig)
                eUU, aUU = g["edge"]["UU"][r].numpy(), g["adj"]["UU"][r].numpy()   # U–U 간선 = [p_b - p_a (정규화 좌표), BFS(a, b)]
                for a in np.flatnonzero(mU):
                    for b in np.flatnonzero(mU):
                        assert aUU[a, b] == (a != b)
                        if a != b:
                            want = np.subtract(sim.frame.normalized(sim.agents[b].pos), sim.frame.normalized(sim.agents[a].pos))
                            want = np.append(want, sim._nd(sim._dist(a, sim.agents[b].pos)))
                            assert np.allclose(eUU[a, b], want, atol=1e-6), (a, b, eUU[a, b], want)
                            n_uu += 1
                if st == "role":                                     # 앞 차례 RESCUE 결정 반영 (역할 · 목표)
                    for j, gp in rescued_before.items():
                        if mU[j]:
                            n_seq += 1
                            assert int(role_now[j]) == Mode.RESCUE.value and np.allclose(xU[j, U_GOAL], gp, atol=1e-6)
            if st == "role":
                first_role = False
            if st == "rescue":
                for i in g["ii"].tolist():
                    s_ = int(acts["task"][0, i])
                    assert s_ < T
                    rescued_before[i] = ob["agents"][i]["s_pos"][s_]
        act = {k: [int(x) for x in m.last_out["actions"][k][0]] for k in ("role", "task")}
        obs, _, done, info = env.step(act)
        assert info["mask_violations"] == 0
        if done:
            obs = env.reset()
    m.net.debug_trace = None
    assert kinds == {"role", "rescue", "s1"} and n_seq > 0 and n_uu > 0, (kinds, n_seq, n_uu)
    print(f"[1] graph: {n_rows} decision graphs (role / rescue / frontier) checked — dims, U = current group "
          f"(U input {FU}, energy · d_kn depot BFS), context {FC} [ρ, η, ν, c_bl, c_dem, ω, t / T_max], "
          f"U–S BFS + ETA sigma, {n_uu} U–U (Δx, Δy, BFS) pairs, {n_seq} sequential RESCUE updates")


def check_sigma_depot():
    from tests.role.test_events_targeted import add_victim, fresh
    from tests.role.test_explore import place, tick
    sim = fresh(2)
    sim.time = 10
    tick(sim)
    dr, dc = sim.depot
    p0 = (5, 35) if dc < 20 else (5, 5)                               # depot 에서 먼 쪽에 UAV 0, 바로 옆에 생존자
    place(sim, [p0, (12, 20)])
    v = add_victim(sim, (p0[0] + 2, p0[1]), deadline=200)
    tick(sim)
    a0 = sim.agents[0]
    out = {}
    for cap in (a0.capacity_max, 0):
        a0.capacity = cap
        ob = sim.rl_observation()
        s_ = list(ob["agents"][0]["s_ids"]).index(v)
        d = sim._dist(0, sim.targets[v].pos)
        eta = d if cap > 0 else sim._dist(0, sim.depot) + int(sim.group_depot_field[sim.comp[0]][sim.targets[v].pos])
        want = float(np.clip((200 - 10 - eta) / 200, -1, 1))
        got = float(ob["agents"][0]["us_sigma"][0, s_])
        assert abs(got - want) < 1e-6, (cap, got, want)
        out[cap] = (eta, got)
    assert out[0][0] > out[a0.capacity_max][0]
    print(f"[1b] sigma: cap > 0 -> ETA = BFS {out[a0.capacity_max][0]} (sigma {out[a0.capacity_max][1]:.3f}); cap 0 -> via depot "
          f"ETA {out[0][0]} (sigma {out[0][1]:.3f})")


def us_gnn(D=32, L=2, edge_update=None):
    return HeteroGNN({"U": FU, "S": FS}, {"UU": EUU, "US": EUS, "SS": ESS}, BASE, REL_US, D, L, 4,
                     edge_update=edge_update).eval()


def rand_graph(G=2, N=5, S=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g)
    x = {"U": r(G, N, FU), "S": r(G, S, FS)}
    mask = {"U": torch.ones(G, N, dtype=torch.bool), "S": torch.ones(G, S, dtype=torch.bool)}
    sym = lambda n: (lambda a: a | a.transpose(1, 2))(r(G, n, n) < 0.5) & ~torch.eye(n, dtype=torch.bool)[None]
    edge = {"UU": r(G, N, N, EUU), "US": r(G, N, S, EUS), "SS": r(G, S, S, ESS)}
    adj = {"UU": sym(N), "US": r(G, N, S) < 0.7, "SS": r(G, S, S) < 0.5}
    return x, mask, edge, adj


def permute(x, mask, edge, adj, pu, ps):
    P = {"U": pu, "S": ps}
    return ({t: v[:, P[t]] for t, v in x.items()}, {t: v[:, P[t]] for t, v in mask.items()},
            {k: v[:, P[BASE[k][0]]][:, :, P[BASE[k][1]]] for k, v in edge.items()},
            {k: v[:, P[BASE[k][0]]][:, :, P[BASE[k][1]]] for k, v in adj.items()})


def pad(x, mask, edge, adj, extra=3):
    """종류마다 패딩 노드 extra 개 (무작위 특징, 마스크 0, 간선은 무작위 — adj 는 유효 노드끼리만)."""
    G = x["U"].shape[0]
    x2 = {t: torch.cat([v, torch.rand(G, extra, v.shape[-1]) * 9], 1) for t, v in x.items()}
    m2 = {t: torch.cat([v, torch.zeros(G, extra, dtype=torch.bool)], 1) for t, v in mask.items()}
    e2, a2 = {}, {}
    for k in edge:
        a, b = BASE[k]
        na, nb = x2[a].shape[1], x2[b].shape[1]
        e = torch.rand(G, na, nb, edge[k].shape[-1]) * 9
        e[:, :edge[k].shape[1], :edge[k].shape[2]] = edge[k]
        ad = torch.rand(G, na, nb) < 0.5
        ad[:, :adj[k].shape[1], :adj[k].shape[2]] = adj[k]
        e2[k], a2[k] = e, ad & m2[a][:, :, None] & m2[b][:, None, :]
    return x2, m2, e2, a2


def check_invariance():
    torch.manual_seed(0)
    x, mask, edge, adj = rand_graph()
    pu, ps = torch.randperm(5), torch.randperm(7)
    for eu in (None, "US"):
        gnn = us_gnn(edge_update=eu)
        h, _, e = gnn(x, mask, edge, adj)
        hp, _, ep = gnn(*permute(x, mask, edge, adj, pu, ps))
        for t, p in (("U", pu), ("S", ps)):
            assert torch.allclose(h[t][:, p], hp[t], atol=1e-5), f"순열 불변 실패 ({eu}, {t})"
        assert torch.allclose(e["US"][:, pu][:, :, ps], ep["US"], atol=1e-5), "간선 갱신 순열 불변 실패"
        hpad, _, _ = gnn(*pad(x, mask, edge, adj))
        for t in ("U", "S"):
            n = h[t].shape[1]
            assert torch.allclose(h[t], hpad[t][:, :n], atol=1e-5), f"패딩이 결과를 바꿈 ({eu}, {t})"
            assert (hpad[t][:, n:] == 0).all(), "패딩 노드 출력이 0 이 아님"
    print("[2] attention (and U–S edge update) permutation invariant over U / S; padding has no effect "
          "(padding outputs 0)")


def check_two_hop():
    G, N = 1, 3
    x = {"U": torch.rand(G, N, FU), "S": torch.zeros(G, 1, FS)}
    mask = {"U": torch.ones(G, N, dtype=torch.bool), "S": torch.zeros(G, 1, dtype=torch.bool)}
    uu = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=torch.bool)[None]
    edge = {"UU": torch.rand(G, N, N, EUU), "US": torch.zeros(G, N, 1, EUS), "SS": torch.zeros(G, 1, 1, ESS)}
    adj = {"UU": uu, "US": torch.zeros(G, N, 1, dtype=torch.bool), "SS": torch.zeros(G, 1, 1, dtype=torch.bool)}
    x2 = {k: v.clone() for k, v in x.items()}
    x2["U"][0, 2] += 1.0                                          # C 만 바꿈
    d = {}
    for L in (1, 2):
        torch.manual_seed(0)
        gnn = us_gnn(L=L)
        d[L] = float((gnn(x, mask, edge, adj)[0]["U"][0, 0] - gnn(x2, mask, edge, adj)[0]["U"][0, 0]).abs().max())
    assert d[1] < 1e-7 and d[2] > 1e-5, d
    print(f"[3] 2-hop A–B–C (attention): L=1 |dh_A| {d[1]:.1e}, L=2 |dh_A| {d[2]:.2e}")


def check_independent_nets():
    env, prep, m = make()
    net = m.net
    nets = net.head_networks()
    ids = {h: {id(p) for p in n.parameters()} for h, n in nets.items()}
    hs = list(ids)
    for a in range(len(hs)):
        for b in range(a + 1, len(hs)):
            assert not (ids[hs[a]] & ids[hs[b]]), f"{hs[a]} / {hs[b]} 가 파라미터를 공유"
    params = {h: list(n.parameters()) for h, n in nets.items()}
    got = {}
    for seed in range(5):
        env.seed(seed)
        obs = env.reset()
        for t in range(300):
            m({"obs": obs_t(prep, obs)}, [], None)
            out = m.last_out
            ob = obs
            needed = torch.as_tensor(np.array([a["role_needed"][0] for a in ob["agents"]]) > 0.5)[None]
            masks = {"role": needed, "rescue": out["stage"]["rescue"], "explore": out["stage"]["s1"]}
            for h, mk in masks.items():
                key = "role" if h == "role" else "task"                       # rescue / explore 는 task 행동 칸을 나눠 씀
                lg = out["logits"][key]
                mk = mk & ((lg > -1e8).sum(-1) >= 2)
                if h in got or not bool(mk.any()):
                    continue
                lp = torch.log_softmax(lg, -1).gather(-1, out["actions"][key].clamp(0, lg.shape[-1] - 1)[..., None])[..., 0]
                loss = -(lp * mk.float()).sum()
                norms = {}
                for h2, ps in params.items():
                    gr = torch.autograd.grad(loss, ps, retain_graph=True, allow_unused=True)
                    norms[h2] = float(sum((x ** 2).sum() for x in gr if x is not None) ** 0.5) if any(x is not None for x in gr) else 0.0
                got[h] = norms
            act = {k: [int(x) for x in out["actions"][k][0]] for k in ("role", "task")}
            obs, _, done, _ = env.step(act)
            if len(got) == 3 or done:
                break
        if len(got) == 3:
            break
    assert len(got) == 3, got
    for h, norms in got.items():
        assert norms[h] > 0 and all(v == 0.0 for h2, v in norms.items() if h2 != h), (h, norms)
    print("[9] three networks (role / rescue / explore) share no parameters; each loss reaches only its own network: "
          + ", ".join(f"{h} -> own {n[h]:.2e}, others {max(v for k, v in n.items() if k != h):.0e}" for h, n in got.items()))



def check_connectivity():
    """그룹 연결도 ω^g: 5 대가 통신 그룹 {3, 2} 로 나뉘면 3 쪽 0.5, 2 쪽 0.25."""
    env, _, _ = make()
    sim = env.sim
    env.seed(0)
    env.reset()
    sim.comp, sim.groups = [0, 0, 0, 1, 1], [[0, 1, 2], [3, 4]]
    c = sim.group_connectivity()
    assert c == [0.5, 0.5, 0.5, 0.25, 0.25], c
    print(f"[4] group connectivity: groups {{3, 2}} -> {c}")


def check_size_feat():
    from env.role.graph_obs import size_feat
    want = {2: 0.238, 5: 0.388, 26: 0.714, 74: 0.935, 100: 1.0, 150: 1.0, 1000: 1.0, 0: 0.0}
    got = {n: size_feat(n, 100) for n in want}
    assert all(abs(got[n] - w) < 1e-3 for n, w in want.items()), got
    env, _, _ = make()
    sim = env.sim
    assert sim.explore_cfg["size_ref"] is None and (sim.rows, sim.cols) == (40, 60) and sim.size_ref == 100.0
    assert abs(sim.size_feat(26) - 0.714) < 1e-3
    for _ in range(5):
        env.step({"role": [0] * sim.n_agents, "task": [0] * sim.n_agents})
    ob = sim.rl_observation()
    for i in range(sim.n_agents):                                   # critic role_group[10] = size_feat(가장 큰 덩어리 셀 수)
        want_c = sim.size_feat(sim.map_features(i)["largest_cluster_size"])
        assert abs(float(ob["agents"][i]["role_group"][10]) - want_c) < 1e-6, (i, ob["agents"][i]["role_group"][10], want_c)
    import copy as _copy
    from env.role.simulation import RoleSimulation
    ec = _copy.deepcopy(load_config()["env_config"])
    s50 = RoleSimulation(dict(ec, explore=dict(ec["explore"], size_ref=50)))
    s50.reset()
    assert s50.size_ref == 50.0 and abs(s50.size_feat(50) - 1.0) < 1e-12
    for bad in (0, -1, "100", True):
        try:
            RoleSimulation(dict(ec, explore=dict(ec["explore"], size_ref=bad)))
            raise AssertionError(f"size_ref={bad!r} 가 통과함")
        except ValueError:
            pass
    print("[8] size_feat: " + ", ".join(f"{n} -> {v:.3f}" for n, v in got.items())
          + f"; size_ref null -> C_ref = H + W = {sim.size_ref:g} (40 x 60), critic largest_cluster_size same function, "
            f"size_ref 50 -> 50, invalid -> ValueError")


def check_removed_options():
    """삭제된 / 모르는 모델 옵션 (예전 config 에 남은 키) 은 에러 없이 무시."""
    from models.role.net import resolve_model_options as rmo
    out = rmo({"rescue": {"n_heads": 8}, "explore": {"clip": 5.0}, "gnn": {"aggr": "mean_max"}, "share_context": False,
               "task": {"embed_dim": 128, "entropy_coeff_rescue": 0.5}})
    assert "n_heads" not in out["rescue"] and "clip" not in out["explore"] and "aggr" not in out["gnn"] and "task" not in out
    print("[6] removed / unknown model options (old unified task keys, rescue.n_heads, explore.clip, gnn.aggr, ...) -> ignored")


def check_knn_ties():
    from models.role.net import knn_adj
    # 격자 위 점 (맨해튼 거리 -> 동률 많음) 7 개 + 패딩 1 개, k = 2
    pts = torch.tensor([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [2, 2], [3, 3], [9, 9]], dtype=torch.float32)
    d = (pts[:, None] - pts[None]).abs().sum(-1)[None] / 10.0
    mask = torch.tensor([[True] * 7 + [False]])
    adj = knn_adj(d, mask, 2)
    assert adj[0, 0].tolist() == [False, True, True, True, True, False, False, False], adj[0, 0]   # 4 개 동률 모두
    assert int(adj[0].sum(-1).max()) > 2 and not adj[0, :, 7].any() and not adj[0, 7].any()
    torch.manual_seed(1)
    perm = torch.cat([torch.randperm(7), torch.tensor([7])])
    adj_p = knn_adj(d[:, perm][:, :, perm], mask[:, perm], 2)
    assert torch.equal(adj[:, perm][:, :, perm], adj_p), "kNN 동률이 노드 순서에 따라 달라짐"
    # GNN 출력도 순서와 무관 (S–S 간선 = 이 인접, 간선 특징 [Δx, Δy, BFS])
    gnn = us_gnn()
    x, m, edge, a = rand_graph(G=1, N=3, S=8, seed=3)
    m["S"] = mask.clone()
    rel = (pts[None, :, :] - pts[:, None, :])[None] / 10.0
    edge["SS"] = torch.cat([rel, d[..., None]], -1)
    a["SS"] = adj
    a["US"] = a["US"] & m["S"][:, None, :]
    h, _, _ = gnn(x, m, edge, a)
    pu = torch.arange(3)
    x2, m2, e2, a2 = permute(x, m, edge, a, pu, perm)
    a2["SS"] = knn_adj(e2["SS"][..., 2], m2["S"], 2)                    # 섞은 순서에서 kNN 을 다시 계산
    h2, _, _ = gnn(x2, m2, e2, a2)
    assert torch.allclose(h["S"][:, perm], h2["S"], atol=1e-5) and torch.allclose(h["U"], h2["U"], atol=1e-5)
    print(f"[7] kNN ties: node 0 (k = 2) gets all {int(adj[0, 0].sum())} equidistant neighbours; adjacency and GNN output "
          f"unchanged under node shuffling")


def check_structures(steps=30):
    """STRUCTURES 의 설정마다: 관계 · 간선 키, env kNN 간선 거리, 추론 = 학습 재생 logits, backward."""
    from models.role.net import KNN_KEY, KNN_RELATIONS, UAV_RELATIONS
    rows = []
    for gs in STRUCTURES:
        env, prep, m = make(gnn=gs)
        on = set(gs["knn_relations"])
        knn = bool(on)
        assert set(env.sim.knn_relations) == on and set(m.net.knn) == on
        for net in m.net.head_networks().values():
            rel = tuple(r[0] for r in net.gnn.rel)
            assert rel == tuple(r[0] for r in UAV_RELATIONS + tuple(r for r in KNN_RELATIONS if r[0] in on)), rel
            assert not {"S2U", "F2U", "F2F", "F2S"} & set(rel), rel
            assert set(net.gnn.enc_e) == {"UU", "US", "UF"} | {KNN_KEY[r] for r in on}
            assert net.gnn.edge_update == (("US", "UF") if gs["edge_update"] else ()) and hasattr(net.gnn, "e_upd") == gs["edge_update"]
            assert net.gnn.L == len(net.gnn.agg) == len(net.gnn.upd) == gs["n_layers"]
        env.seed(2)
        obs = env.reset()
        n_dec = n_knn = n_ptr = 0
        for _ in range(steps):
            for ob in obs["agents"]:                                   # 끈 kNN 관계: 그 간선 거리는 계산하지 않음 (1)
                for r, k in (("S2S", "ss_dist"), ("S2F", "sf_dist")):
                    n_knn += int((ob[k] < 1).sum())
                    assert r in on or (ob[k] == 1).all(), (r, k)
            x = obs_t(prep, obs)
            trace = []
            m.net.debug_trace = trace
            with torch.no_grad():
                m({"obs": x}, [], None)
            m.net.debug_trace = None
            for e in trace:                                            # pointer key 의 간선: edge_update false = encoder 임베딩
                if e["stage"] not in ("rescue", "s1"):
                    continue
                net, key = (m.net.rescue_net, "US") if e["stage"] == "rescue" else (m.net.explore_net, "UF")
                g = e["graph"]
                with torch.no_grad():
                    _, _, eo = net.gnn(g["x"], g["mask"], g["edge"], g["adj"], need=net.need)
                    e0 = net.gnn.enc_e[key](g["edge"][key]) * g["adj"][key].unsqueeze(-1).float()
                assert torch.allclose(eo[key], e0, atol=1e-6) != gs["edge_update"] or not bool(g["adj"][key].any())
                n_ptr += 1
            out = m.last_out
            act = {k: out["actions"][k] for k in ("role", "task")}
            taken = torch.cat([act["role"], act["task"]], 1)
            lg, _ = m({"obs": x, "actions": taken}, [], None)             # 학습 재생 (grad) = 같은 logits
            assert torch.allclose(lg, torch.cat([out["logits"]["role"].reshape(1, -1), out["logits"]["task"].reshape(1, -1),
                                                 act["role"].float(), act["task"].float()], 1), atol=1e-5)
            dec = lg[:, :-2 * env.sim.n_agents].clamp(min=-30)
            if bool(out["stage"]["rank"]["role"].any()):
                dec.sum().backward()
                n_dec += 1
            obs, _, done, _ = env.step({k: [int(v) for v in act[k][0]] for k in act})
            if done:
                break
        assert n_dec > 0 and n_ptr > 0 and (n_knn > 0) == knn, (gs, n_dec, n_knn, n_ptr)
        n_par = {k: sum(p.numel() for p in net.parameters()) for k, net in m.net.head_networks().items()}
        rows.append(f"{gs} -> relations {len(m.net.role_net.gnn.rel)}, actor params {n_par}")
    print("[10] GNN structures: forward (no_grad) == replay (grad), backward ok; " + "; ".join(rows))


def check_role_summary(steps=40):
    """[11] 역할 후보 요약: 마스크 출처, 후보 0 개 -> 0 벡터 (NaN 없음), 후보 밖 노드 무영향."""
    env, prep, m = make()
    rn = m.net.role_net
    env.seed(4)
    obs = env.reset()
    n_role = n_part = 0
    for _ in range(steps):
        trace = []
        m.net.debug_trace = trace
        with torch.no_grad():
            m({"obs": obs_t(prep, obs)}, [], None)
        m.net.debug_trace = None
        exp0 = torch.as_tensor(np.stack([a["explore_mask"] for a in obs["agents"]])) > 0.5
        res0 = torch.as_tensor(np.stack([a["rescue_mask"] for a in obs["agents"]])) > 0.5
        for e in trace:
            if e["stage"] != "role":
                continue
            g = e["graph"]
            ii = g["ii"]
            assert torch.equal(g["cand_F"], exp0[ii]) and bool((g["cand_S"] <= res0[ii]).all())
            assert bool((g["cand_S"] <= g["mask"]["S"]).all()) and bool((g["cand_F"] <= g["mask"]["F"]).all())
            g0 = dict(g, cand_S=torch.zeros_like(g["cand_S"]), cand_F=torch.zeros_like(g["cand_F"]))
            rn.zero_grad()
            _, sums = rn.summaries(*rn.encode(g0), g0)
            for kind, sm in zip("SF", sums):
                assert torch.equal(sm, torch.zeros_like(sm)), kind
            lg, _ = rn(g0)
            assert bool(torch.isfinite(lg).all())
            lg.sum().backward()
            assert all(bool(torch.isfinite(p.grad).all()) for p in rn.parameters() if p.grad is not None)
            n_role += 1
            mS = g["cand_S"]
            if bool(mS.any()) and bool((~mS & g["mask"]["S"]).any()):      # 후보 밖 S 노드 임베딩을 바꿔도 요약 같음
                with torch.no_grad():
                    h, ed, r, c = rn.encode(g)
                    _, (a1, _) = rn.summaries(h, ed, r, c, g)
                    h2 = dict(h, S=h["S"] + 100.0 * (~mS).unsqueeze(-1).float())
                    _, (a2, _) = rn.summaries(h2, ed, r, c, g)
                assert torch.allclose(a1, a2, atol=1e-5)
                n_part += 1
        act = {k: [int(v) for v in m.last_out["actions"][k][0]] for k in ("role", "task")}
        obs, _, done, _ = env.step(act)
        if done:
            break
    assert n_role > 0, n_role
    print(f"[11] role candidate summary: cand masks ok, zero candidates -> 0 vector / finite logits · grads ({n_role} role "
          f"graphs), non-candidates ignored ({n_part})")


if __name__ == "__main__":
    register_all()
    check_structures()
    check_role_summary()
    check_invariance()
    check_two_hop()
    check_knn_ties()
    check_size_feat()
    check_removed_options()
    check_connectivity()
    check_sigma_depot()
    check_independent_nets()
    check_graph()
    print("test_gnn: all ok")

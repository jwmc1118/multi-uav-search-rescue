"""결정 시간 최적화가 값을 바꾸지 않는지 점검 (ray trainer 불필요).

    python -m tests.role.test_fast_paths

[1] BFS 장 캐시 (env/role/explore.py bfs_from · _field_store, env/role/simulation.py _memory_field): 무작위 지도 여러 개에서
    출발 셀별 거리 = 캐시 없는 scipy dijkstra = bfs_field 거리 (도달 불가 inf / -1), 메모리 노드 장 = bfs_field 거리 (int32,
    막힌 출발 셀 포함). parent 는 bfs_field (바꾸지 않음) 만 만든다.
[2] 캐시 무효화: 지도 (알려진 장애물) 가 바뀌면 다른 키라 새 지도의 거리로 다시 계산 (옛 값을 돌려주지 않음), 같은 내용으로
    돌아오면 그 표를 다시 씀, 바이트가 같은 다른 shape 지도는 다른 키, 지도 수 상한 (FIELD_STORE_MAPS) 을 넘으면 오래된 것부터 버림.
[3] GNN 추론 경로 (models/role/gnn.py _forward_fast: 패딩 자르기 · 마지막 층 need · 합친 투영) = 원래 계산 (_forward) — 무작위
    그래프 (G 1-4, S / F 유효 수 0 ~ 전부) 에서 쓰는 출력이 비트 단위로 같음. gradient 를 쓰는 호출은 원래 계산 그대로.
[4] 모델: env 관측으로 추론 (no_grad — 빠른 경로, critic 생략) 과 gradient 경로 (원래 계산, 학습 재생과 같음) 의 logits · 행동이
    비트 단위로 같고, critic 생략 (values=False) 은 logits · 행동을 바꾸지 않는다.
[5] LightPolicy 관측 텐서 (_obs_tensors) = RLlib 전처리 (평탄화) + ModelV2 복원 (비트 단위).
"""
import copy
from types import SimpleNamespace

import numpy as np
import torch

import env.role.explore as ex
from env.core.pathfinding import bfs_field
from env.role.simulation import RoleSimulation


from env.role.stage_timer import StageTimer  # noqa: E402


class _Map:
    """bfs_from / _memory_field 만 쓰는 최소 객체 (그룹 0 = UAV 0, 지도 = known_obstacle[0])."""
    bfs_from = ex.ExploreMixin.bfs_from
    _field_store = ex.ExploreMixin._field_store
    _grid_graph = ex.ExploreMixin._grid_graph
    _memory_field = RoleSimulation._memory_field

    def __init__(self, bl):
        self.rows, self.cols = bl.shape
        self.knowledge = SimpleNamespace(known_obstacle=[bl])
        self.groups = [[0]]
        self.tm = StageTimer()                               # 결정 시간 단계 (창 밖이라 측정 안 함)
        self.new_step()

    def new_step(self):                                      # _explore_after_update 가 step 마다 비우는 캐시
        self._graph_cache, self._pair_cache = {}, {}


def _reference(bl, cells):
    """캐시 없는 계산: scipy dijkstra (예전 bfs_from) 와 bfs_field 거리."""
    from scipy.sparse.csgraph import dijkstra
    m = _Map(bl)
    m.__dict__["_fields_by_map"] = {}
    d = dijkstra(ex.ExploreMixin._grid_graph(m, 0), indices=[r * m.cols + c for r, c in cells], unweighted=True)
    return d.reshape(len(cells), m.rows, m.cols)


def check_bfs_store():
    rng = np.random.RandomState(0)
    n_maps = n_cells = 0
    for shape, dens in (((12, 17), 0.1), ((25, 25), 0.3), ((40, 60), 0.2), ((9, 31), 0.45), ((30, 30), 0.0)):
        for _ in range(3):
            bl = rng.rand(*shape) < dens
            m = _Map(bl)
            free = list(zip(*np.nonzero(~bl)))
            cells = [tuple(free[k]) for k in rng.choice(len(free), min(12, len(free)), replace=False)]
            cells += cells[:3]                                              # 같은 셀 중복
            D = m.bfs_from(0, cells)
            ref = _reference(bl, cells)
            assert np.array_equal(D, ref), "bfs_from (캐시) != dijkstra"
            for k, c in enumerate(cells):
                f = bfs_field(c, bl, *shape)[0]
                assert np.array_equal(np.where(np.isfinite(D[k]), D[k], -1).astype(np.int32), f), "dijkstra != bfs_field"
                assert np.array_equal(m._memory_field(0, c), f), "_memory_field != bfs_field"
            blocked = list(zip(*np.nonzero(bl)))
            for c in blocked[:3]:                                           # 막힌 출발 셀: bfs_field 그대로
                c = tuple(c)
                assert np.array_equal(m._memory_field(0, c), bfs_field(c, bl, *shape)[0])
            D2 = m.bfs_from(0, cells[::-1])                                 # 캐시 적중 (같은 step) — 순서대로
            assert np.array_equal(D2, ref[::-1])
            n_maps += 1
            n_cells += len(cells)
    print(f"[1] BFS field cache: {n_maps} random maps, {n_cells} sources — cached bfs_from == uncached dijkstra == "
          f"bfs_field distances, memory-node field == bfs_field (int32, blocked start too)")


def check_invalidation():
    bl = np.zeros((20, 20), bool)
    bl[5, 2:18] = True
    m = _Map(bl)
    src, far = (2, 15), (10, 15)                                            # 오른쪽 틈 (열 18-19) 가까이
    d_a = m.bfs_from(0, [src])[0]
    mem_a = m._memory_field(0, src)
    bl2 = bl.copy()
    bl2[5, 18:20] = True                                                    # 지도 변경: 오른쪽 틈을 막음 -> 왼쪽으로 돌아감
    m.knowledge.known_obstacle[0] = bl2
    m.new_step()
    d_b = m.bfs_from(0, [src])[0]
    assert np.array_equal(d_b, _reference(bl2, [src])[0]) and not np.array_equal(d_a, d_b), "지도 변경 뒤 옛 값"
    assert np.array_equal(m._memory_field(0, src), bfs_field(src, bl2, 20, 20)[0])
    assert d_b[far] != d_a[far]
    st = m._fields_by_map
    assert len(st) == 2
    m.knowledge.known_obstacle[0] = bl.copy()                               # 같은 내용으로 돌아옴 -> 옛 표 재사용
    m.new_step()
    table = m._field_store(0)
    assert src[0] * 20 + src[1] in table and ex.GRAPH_KEY in table
    assert np.array_equal(m.bfs_from(0, [src])[0], d_a) and np.array_equal(m._memory_field(0, src), mem_a)
    a, b = _Map(np.zeros((4, 6), bool)), _Map(np.zeros((6, 4), bool))     # 같은 바이트, 다른 shape
    a._field_store(0)
    b._field_store(0)
    assert a._graph_cache[("map", 0)] != b._graph_cache[("map", 0)]
    m2 = _Map(np.zeros((8, 8), bool))
    for k in range(ex.FIELD_STORE_MAPS + 3):                                # 상한: 오래된 지도부터 버림
        g = np.zeros((8, 8), bool)
        g.flat[k] = True
        m2.knowledge.known_obstacle[0] = g
        m2.new_step()
        m2.bfs_from(0, [(7, 7)])
    assert len(m2._fields_by_map) == ex.FIELD_STORE_MAPS
    print(f"[2] cache invalidation: map change -> new key, distances of the new map (not stale); same content again -> "
          f"reuses that table (fields + grid graph); same bytes / other shape -> other key; keeps {ex.FIELD_STORE_MAPS} maps")


def _gnn():
    from models.role.net import BASE, EDGE_DIMS, EDGE_UPDATE, RELATIONS, node_dims
    from models.role.gnn import HeteroGNN
    torch.manual_seed(0)
    return HeteroGNN(node_dims(True), EDGE_DIMS, BASE, RELATIONS, 128, 2, 4, edge_update=EDGE_UPDATE)


def _graph(G, nU, nS, nF, vS, vF, rng):
    """노드 수 nU / nS / nF (패딩 포함), 그래프별 유효 S / F 수 vS / vF (앞쪽), 무작위 특징 (패딩에도 값)."""
    from models.role.net import BASE, EDGE_DIMS, node_dims
    n = {"U": nU, "S": nS, "F": nF}
    x = {t: torch.as_tensor(rng.rand(G, n[t], f).astype(np.float32) * 3) for t, f in node_dims(True).items()}
    mask = {"U": torch.as_tensor(rng.rand(G, nU) < 0.9), "S": torch.zeros(G, nS, dtype=torch.bool),
            "F": torch.zeros(G, nF, dtype=torch.bool)}
    for g in range(G):
        mask["S"][g, :vS[g]] = True
        mask["F"][g, :vF[g]] = True
        mask["U"][g, 0] = True
    edge, adj = {}, {}
    for k, (a, b) in BASE.items():
        edge[k] = torch.as_tensor(rng.rand(G, n[a], n[b], EDGE_DIMS[k]).astype(np.float32) * 2 - 1)
        ad = torch.as_tensor(rng.rand(G, n[a], n[b]) < 0.6) & mask[a][:, :, None] & mask[b][:, None, :]
        if a == b:
            ad &= ~torch.eye(n[a], dtype=torch.bool)[None]
        adj[k] = ad
    return x, mask, edge, adj


def check_gnn_fast():
    gnn = _gnn()
    rng = np.random.RandomState(1)
    needs = (None, (("U",), ()), (("U", "S"), ("US",)), (("U", "F"), ("UF",)))
    n_cases = n_cut = 0
    for case in range(60):
        G = 1 + case % 4
        nU = (3, 5, 7)[case % 3]
        vS = [int(v) for v in rng.randint(0, 17, G)]
        vF = [int(v) for v in rng.randint(0, 11, G)]
        if case % 7 == 0:
            vS[0] = 16
        gr = _graph(G, nU, 16, 10, vS, vF, rng)
        with torch.no_grad():
            ref = gnn._forward(*gr)
            for need in needs:
                h, h0, e = gnn(*gr, need=need)
                types = need[0] if need else ("U", "S", "F")
                keys = need[1] if need else tuple(ref[2])
                for t in types:
                    assert torch.equal(h[t], ref[0][t]), (case, need, t, float((h[t] - ref[0][t]).abs().max()))
                for t in ("U", "S", "F"):
                    assert torch.equal(h0[t], ref[1][t]), (case, need, "h0", t)
                for k in keys:
                    assert torch.equal(e[k], ref[2][k]), (case, need, k, float((e[k] - ref[2][k]).abs().max()))
                n_cases += 1
        n_cut += int(max(vS) <= 12 or max(vF) <= 8)
    h, _, e = gnn(*gr)                                                       # gradient 경로 = 원래 계산
    assert all(torch.equal(h[t], ref[0][t]) for t in h) and all(torch.equal(e[k], ref[2][k]) for k in e)
    print(f"[3] GNN inference path == original computation bit for bit: {n_cases} (graph, need) cases, G 1-4, U 3/5/7, "
          f"{n_cut} graphs with trimmed S / F padding; grad-enabled call = original")


def _model_env():
    from ray.rllib.models import ModelCatalog
    from env.role.gym_env import RoleEnv
    from models.role.rllib_model import RoleModel
    from training.config_loader import load_config
    cfg = load_config()
    ec = copy.deepcopy(cfg["env_config"])
    ec["components"] = {"role": "learn", "rescue": "learn", "explore": "learn"}
    ec["memory"] = dict(ec.get("memory") or {}, enabled=True)
    env = RoleEnv(ec)
    prep = ModelCatalog.get_preprocessor_for_space(env.observation_space)
    torch.manual_seed(0)
    cmc = copy.deepcopy(cfg["model"]["custom_model_config"])
    cmc["components"] = ec["components"]
    m = RoleModel(prep.observation_space, env.action_space, 1, {"custom_model_config": cmc}, "m")
    m.greedy = True
    return env, prep, m


def check_model_paths():
    env, prep, m = _model_env()
    env.seed(3)
    obs = env.reset()
    n_ev = 0
    for step in range(160):
        flat = torch.as_tensor(prep.transform(obs))[None]
        sim = env.sim
        event = any(k is not None for k in sim.kind)
        with torch.no_grad():
            m.need_values = False
            m({"obs": flat}, [], None)
            fast = m.last_out
            m.need_values = True
            m({"obs": flat}, [], None)
            full = m.last_out
        m({"obs": flat}, [], None)                                                  # gradient 경로 (원래 계산)
        slow = m.last_out
        for k in ("role", "task"):
            assert torch.equal(fast["logits"][k], slow["logits"][k].detach()), (step, k)
            assert torch.equal(fast["actions"][k], slow["actions"][k]) and torch.equal(full["logits"][k], fast["logits"][k])
        assert all(torch.equal(full["values"][h], slow["values"][h].detach()) for h in full["values"])
        n_ev += int(event)
        a = {"role": tuple(int(v) for v in fast["actions"]["role"][0]), "task": tuple(int(v) for v in fast["actions"]["task"][0])}
        obs, _, done, _ = env.step(a)
        if done:
            obs = env.reset()
    print(f"[4] model: no-grad inference (fast GNN path, critic skipped) == grad path (original computation, as in PPO "
          f"replay) — logits and actions bit-identical over 160 steps ({n_ev} decision events); values with critic equal")


def check_obs_tensors():
    from ray.rllib.models.modelv2 import restore_original_dimensions
    from eval_common.light_policy import _obs_tensors
    env, prep, m = _model_env()
    env.seed(5)
    obs = env.reset()
    space = prep.observation_space.original_space
    for step in range(30):
        flat = torch.as_tensor(np.asarray(prep.transform(obs), np.float32)[None])
        ref = restore_original_dimensions(flat, prep.observation_space, "torch")
        got = _obs_tensors(env.sim.rl_observation(), space)
        for k, v in ref.items():
            if k == "agents":
                for i, ag in enumerate(v):
                    for kk, vv in ag.items():
                        assert torch.equal(vv, got[k][i][kk]), (k, i, kk)
            else:
                assert torch.equal(v, got[k]), k
        a = {"role": tuple(0 for _ in env.sim.agents), "task": tuple(0 for _ in env.sim.agents)}
        obs, _, done, _ = env.step(a)
    print("[5] LightPolicy observation tensors == RLlib flatten + ModelV2 restore (bit-identical, 30 steps)")


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_bfs_store()
    check_invalidation()
    check_gnn_fast()
    check_model_paths()
    check_obs_tensors()
    print("test_fast_paths: all ok")

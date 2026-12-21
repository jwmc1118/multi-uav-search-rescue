"""대표 셀 (측지 medoid) 점검 — r(S) = argmin_{p∈S} Σ_{p'∈S} d_S(p, p') (d_S = S 의 셀만 지나는 8-연결 BFS, 동률이면 셀 인덱스가
작은 쪽, env/role/clusters.py geodesic_medoid). ray 학습 불필요.

    python -m tests.role.test_medoid

[1] geodesic_medoid == 정의 (작은 무작위 연결 집합에서 전수 계산), 긴 가로 팔 + 짧은 세로 팔 L 자에서는 셀 좌표 평균에 가장 가까운
    셀 (예전 medoid) 과 다른 답, 동률이면 셀 인덱스가 작은 쪽, D 재사용 결과 같음
[2] 규칙 에피소드 (llf_minpos, sim.step) 의 매 step: EXPLORE UAV 의 cluster_medoid == geodesic_medoid(그 세그먼트) — 덩어리를 나눈
    경우 (담당 2 대 이상) / 안 나눈 경우 (1 대) 모두
[3] 순차 디코딩 중 1 단계 덩어리만 고른 UAV (세그먼트 배정 전) 의 그래프 목표 좌표 == 그 UAV 관측의 k_pos (자기 기준 가장 가까운
    셀), F 노드 위치 == 그 덩어리의 r(C_k) (관측 k_rep = blob_rep)
[5] 매 step 재분할 (rebalance): 담당 2 대인 덩어리의 추정 담당 셀을 뺀 셀이 1 개뿐이어도 에러 없이 한 대만 그 셀 (r = 그 셀),
    다른 한 대는 구간 없음 (측지 행렬 1 x 1)
[4] 도달 가능한 셀이 없는 F 노드 위치 == r(C_k), F 노드 크기 · r(C_k) 는 추정 담당 셀 (ghost) 을 뺀 셀 기준
"""
import itertools

import numpy as np
import torch

from env.core.modes import Mode
from env.role.clusters import geodesic_matrix, geodesic_medoid
from env.role.graph_obs import size_feat

E, R, D_ = Mode.EXPLORE.value, Mode.RESCUE.value, Mode.RETURN.value


def brute(cells):
    """정의 그대로: S 안 BFS (8-연결) 로 거리 합 최소, 동률은 셀 인덱스."""
    S = set(cells)

    def bfs(src):
        dist, frontier = {src: 0}, [src]
        while frontier:
            nxt = []
            for r, c in frontier:
                for dr, dc in itertools.product((-1, 0, 1), repeat=2):
                    q = (r + dr, c + dc)
                    if q in S and q not in dist:
                        dist[q] = dist[(r, c)] + 1
                        nxt.append(q)
            frontier = nxt
        return dist
    return min(cells, key=lambda p: (sum(bfs(p).values()), p))


def connected_sample(rng, n):
    cells = {(5, 5)}
    while len(cells) < n:
        r, c = sorted(cells)[rng.randint(len(cells))]
        dr, dc = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1)][rng.randint(5)]
        cells.add((r + dr, c + dc))
    return sorted(cells)


def mean_nearest(cells):
    pts = np.asarray(cells, float)
    return tuple(cells[int(np.argmin(((pts - pts.mean(0)) ** 2).sum(1)))])


def check_definition():
    rng = np.random.RandomState(0)
    for _ in range(200):
        cells = connected_sample(rng, rng.randint(2, 25))
        assert geodesic_medoid(cells) == brute(cells), cells
        assert geodesic_medoid(cells, geodesic_matrix(cells)) == geodesic_medoid(cells)
    L = sorted([(0, c) for c in range(10)] + [(r, 0) for r in range(1, 5)])   # 가로 10 + 세로 4
    g, m = geodesic_medoid(L), mean_nearest(L)
    assert g == brute(L) and g != m, (g, m)
    tie = [(0, 0), (0, 1)]                                                   # 거리 합 같음 -> 작은 셀 인덱스
    assert geodesic_medoid(tie) == (0, 0) and geodesic_medoid([(3, 4)]) == (3, 4) and geodesic_medoid([]) is None
    print(f"[1] geodesic_medoid == definition on 200 random connected sets; L (row arm 10, column arm 4): geodesic {g} vs "
          f"coordinate-mean nearest {m}; tie -> smaller cell index")


def check_episode(seeds=(0, 1), steps=200):
    from env.role.simulation import RoleSimulation
    from eval_common.model_loader import combo_of_name, env_with_components
    from training.config_loader import MC_FILES, load_config
    env = load_config(MC_FILES)["env_config"]
    env = env_with_components(dict(env, events=dict(env.get("events") or {}, log_dir=None)), combo_of_name("llf_minpos"))
    n = {"split": 0, "whole": 0}
    for seed in seeds:
        sim = RoleSimulation(env)
        sim.random_state = np.random.RandomState(seed)
        sim.reset()
        for _ in range(steps):
            done, _ = sim.step()
            for g, members in enumerate(sim.groups):
                by = {}
                for i in members:
                    a = sim.agents[i]
                    if a.mode is Mode.EXPLORE and a.cluster:
                        by.setdefault(a.blob, []).append(i)
                for bid, P in by.items():
                    for i in P:
                        a = sim.agents[i]
                        assert a.cluster_medoid == geodesic_medoid(sorted(a.cluster)), (seed, sim.time, i)
                        n["split" if len(P) > 1 else "whole"] += 1
            if done:
                break
    assert n["split"] > 0 and n["whole"] > 0, n
    print(f"[2] llf_minpos episodes: cluster_medoid == geodesic_medoid(segment) for {n['split']} UAV-steps on split blobs and "
          f"{n['whole']} on whole blobs")


def check_decoding():
    from models.role.net import stack_role_obs
    from tests.role.test_cbba import _model, as_torch
    from tests.role.test_kappa import ROLES, scene
    sim = scene()
    sim.events = [{"periodic"}] * 4 + [set()]
    sim._set_decide_order()
    ob = sim.rl_observation()
    model = _model(sim)
    S = sim.s_max
    taken = {"role": torch.tensor([ROLES]), "task": torch.tensor([[S if r == E else 0 for r in ROLES]])}   # UAV 1 · 3 = 덩어리 0
    model.net.debug_trace = []
    with torch.no_grad():
        model.net(stack_role_obs(as_torch(ob)), taken=taken)
    g = sim.comp[1]
    want = np.asarray(sim.frame.normalized(sim.blob_rep(g, sim.clusters_of(1)[0])), np.float32)
    assert np.allclose(ob["agents"][1]["k_rep"][0], want), (ob["agents"][1]["k_rep"][0], want)
    g2 = next(e["graph"] for e in model.net.debug_trace if e["stage"] == "role" and e["graph"]["ii"].tolist() == [2])
    from env.role.graph_obs import U_FEATURES
    gx = U_FEATURES.index("goal_x")
    got = g2["x"]["U"][0, 1, gx:gx + 2].numpy()                            # UAV 2 의 역할 그래프에서 UAV 1 의 목표 좌표
    near = ob["agents"][1]["k_pos"][0]
    assert np.allclose(got, near, atol=1e-6), (got, near)
    fpos = g2["x"]["F"][0, 0, 0:2].numpy()                                 # UAV 2 그래프의 F 노드 0 위치 = r(C_0)
    want2 = np.asarray(sim.frame.normalized(sim.blob_rep(sim.comp[2], sim.clusters_of(2)[0])), np.float32)
    assert np.allclose(fpos, want2, atol=1e-6), (fpos, want2)
    print(f"[3] decoding: UAV 1 picked blob 0 (segment not yet assigned) -> its goal in UAV 2's graph = UAV 1's nearest cell "
          f"k_pos {tuple(near)} (r(C_0) {tuple(want)}); F node position in UAV 2's graph = r(C_0) {tuple(fpos)}")


def check_unreachable_and_ghost():
    from tests.role.test_events_targeted import fresh
    from tests.role.test_explore import connect, line, place, set_front, tick
    sim = fresh(2)
    place(sim, [(10, 5), (25, 35)])
    connect(sim, [[0], [1]])
    set_front(sim, line(2, 2, 20))
    tick(sim)
    b = sim.clusters_of(0)[0]
    full = sorted(b.cell_set())
    ghost = frozenset(c for c in full if c[1] <= 7)                         # 왼쪽 6 칸을 추정 담당으로
    sim._ghost_cells = lambda g, blob: ghost & blob.cell_set()
    sim._geo_cache = {}
    split = sim._blob_cells_for_split(sim.comp[0], b)
    assert len(split) == len(full) - len(ghost)
    rep = sim.blob_rep(sim.comp[0], b)
    assert rep == geodesic_medoid(split) and rep != geodesic_medoid(full), (rep, geodesic_medoid(full))
    for c in full:                                                         # UAV 0 은 덩어리의 어떤 셀에도 못 닿음
        sim.fields[0][c] = -1
    sim.events = [{"periodic"}, set()]
    sim._set_decide_order()
    ob = sim.rl_observation()["agents"][0]
    want = np.asarray(sim.frame.normalized(rep), np.float32)
    assert np.allclose(ob["k_pos"][0], want) and np.allclose(ob["k_rep"][0], want), (ob["k_pos"][0], want)
    assert abs(ob["k_size"][0] - size_feat(len(split), sim.size_ref)) < 1e-6 and len(split) < len(full)
    print(f"[4] unreachable F node -> position r(C_k) {rep} (ghost-excluded {len(split)} of {len(full)} cells; full-blob r "
          f"{geodesic_medoid(full)}), size feature from {len(split)} cells")


def check_rebalance_single_cell():
    from tests.role.test_events_targeted import fresh
    from tests.role.test_explore import connect, line, place, set_front, tick
    sim = fresh(2)
    place(sim, [(10, 5), (10, 15)])
    connect(sim, [[0, 1]])
    set_front(sim, line(2, 2, 6))
    tick(sim)
    b = sim.clusters_of(0)[0]
    full = sorted(b.cell_set())
    keep = full[len(full) // 2]
    sim._ghost_cells = lambda g, blob: frozenset(blob.cell_set()) - {keep}     # 추정 담당 셀을 빼면 1 칸
    for i in (0, 1):
        a = sim.agents[i]
        a.mode, a.blob = Mode.EXPLORE, b.id
    sim._geo_cache = {}
    sim._rebalance_segments([None, None], [None, None])
    segs = [sim.agents[i].cluster for i in (0, 1)]
    got = [s_ for s_ in segs if s_]
    assert len(got) == 1 and got[0] == frozenset({keep}), segs
    owner = next(i for i in (0, 1) if sim.agents[i].cluster)
    assert sim.agents[owner].cluster_medoid == keep and sim._geo_cache[(sim.comp[0], b.id)].shape == (1, 1)
    print(f"[5] rebalance with 2 assignees and a 1-cell ghost-excluded blob: UAV {owner} gets {keep} (r = that cell), the "
          f"other has no segment; geodesic matrix 1 x 1")


def main():
    check_definition()
    check_episode()
    check_decoding()
    check_unreachable_and_ghost()
    check_rebalance_single_cell()
    print("test_medoid: all ok")


if __name__ == "__main__":
    main()

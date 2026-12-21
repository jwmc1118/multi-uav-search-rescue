"""실종자 (조난자) 배치 점검 — env/core/map_gen.py sample_targets, 학습 설정 env (random 맵, B = 150), ray 불필요.

    python -m tests.role.test_target_layout

[1] uniform / cluster (cluster_uniform_prob 0 — 매 에피소드 군집) 각 20 에피소드: 모든 실종자가 왕복 가능 셀 (실제 지도 depot BFS
    2 d* <= B) 에 있고 한 셀에 하나, 실종자 수 = num_targets 범위, 배치 정보 (layout, K, σ, ρ_bg) 가 설정 범위 안.
[2] 최근접 실종자 간 평균 BFS 거리 (실제 지도): cluster < uniform.
[2b] 군집 지표 (같은 맵 · 같은 seed 로 sample_targets 를 직접 불러 detail = 중심 · 소속): cluster 에서 배경이 아닌 실종자 중 자기
    군집 중심과 BFS 거리 <= 2σ 인 비율, 실종자 전체 중 가장 가까운 중심과 BFS <= 2σ 인 비율 — uniform 은 같은 분포의 K · σ 로
    C_ok 에서 가상 중심을 뽑아 같은 계산 (cluster 가 uniform 보다 커야 함).
[3] 고정 배치 (target_mode file · 맵 파일 조난자) 는 그대로 동작 (layout 'file').
"""
import copy

import numpy as np

from env.core.map_gen import depot_distance, roundtrip_cells, sample_count, sample_targets
from env.core.pathfinding import bfs_field
from env.role.simulation import RoleSimulation
from training.config_loader import load_config


def cluster_stats(sim, layout, seed):
    """같은 맵에서 sample_targets 를 직접 불러 (layout, cluster_uniform_prob 0) 군집 지표: (배경 아닌 실종자 중 자기 중심 BFS <= 2σ
    비율 (uniform 은 None), 전체 중 가장 가까운 중심 BFS <= 2σ 비율). uniform 은 cluster 와 같은 분포의 K · σ 로 가상 중심."""
    c = sim.cfg
    grid = np.asarray(sim.obstacles, bool)
    rng = np.random.RandomState(1000 + seed)
    n = sample_count(c["num_targets"], rng)
    det = {}
    cells, info = sample_targets(grid, sim.depot, rng, n, battery=c["battery_capacity"], layout=layout,
                                 cluster_k=c["cluster_k"], cluster_sigma=c["cluster_sigma"], cluster_bg=c["cluster_bg"],
                                 cluster_uniform_prob=0.0, detail=det)
    if layout == "cluster":
        centers, member, sigma = det["centers"], det["member"], info["sigma"]
    else:
        ok = roundtrip_cells(grid, sim.depot, c["battery_capacity"])
        K = sample_count(c["cluster_k"], rng)
        sigma = float(rng.uniform(*c["cluster_sigma"]))
        centers = [tuple(int(v) for v in ok[k]) for k in rng.choice(len(ok), size=min(K, len(ok)), replace=False)]
        member = None
    F = [bfs_field(ct, grid, sim.rows, sim.cols)[0] for ct in centers]
    own = None
    if member is not None:
        mem = [(x, m) for x, m in zip(cells, member) if m >= 0]
        own = float(np.mean([0 <= F[m][x] <= 2 * sigma for x, m in mem])) if mem else float("nan")
    near = float(np.mean([any(0 <= f[x] <= 2 * sigma for f in F) for x in cells]))
    return own, near


def episodes(layout, n=20):
    ec = copy.deepcopy(load_config()["env_config"])
    ec.update(target_layout=layout, cluster_uniform_prob=0.0, components={"role": "llf", "rescue": "llf", "explore": "minpos"})
    sim = RoleSimulation(ec)
    out = []
    for seed in range(n):
        sim.random_state = np.random.RandomState(100 + seed)
        sim.reset()
        grid = np.asarray(sim.obstacles, bool)
        d = depot_distance(grid, sim.depot)
        cells = [tuple(t.pos) for t in sim.targets]
        assert len(set(cells)) == len(cells), "한 셀에 실종자 둘 이상"
        assert all(d[c] >= 0 and 2 * d[c] <= sim.cfg["battery_capacity"] for c in cells), "왕복 불가 셀"
        lo, hi = sim.cfg["num_targets"]
        assert lo <= len(cells) <= hi, len(cells)
        li = sim.layout_info
        assert li["layout"] == layout, li
        if layout == "cluster":
            k0, k1 = sim.cfg["cluster_k"]
            assert k0 <= li["K"] <= k1 and sim.cfg["cluster_sigma"][0] <= li["sigma"] <= sim.cfg["cluster_sigma"][1]
            assert sim.cfg["cluster_bg"][0] <= li["rho_bg"] <= sim.cfg["cluster_bg"][1], li
        nn = []
        for c in cells:
            f = bfs_field(c, grid, sim.rows, sim.cols)[0]
            ds = [int(f[o]) for o in cells if o != c and f[o] >= 0]
            if ds:
                nn.append(min(ds))
        out.append((float(np.mean(nn)), *cluster_stats(sim, layout, seed)))
    return out


def main():
    U, C = episodes("uniform"), episodes("cluster")
    cfg = load_config()["env_config"]
    print(f"[1] uniform / cluster 20 episodes each: all survivors on round-trip cells (2 d* <= B), no duplicates, counts and "
          f"layout parameters inside the config ranges (σ {cfg['cluster_sigma']}, ρ_bg {cfg['cluster_bg']}, K {cfg['cluster_k']})")
    u, c = np.mean([r[0] for r in U]), np.mean([r[0] for r in C])
    assert c < u, (c, u)
    print(f"[2] mean nearest-survivor BFS distance: cluster {c:.2f} < uniform {u:.2f}")
    own = np.nanmean([r[1] for r in C])
    nu, nc = np.mean([r[2] for r in U]), np.mean([r[2] for r in C])
    assert nc > nu, (nc, nu)
    print(f"[2b] cluster: non-background survivors within 2σ (BFS) of their own center {own:.3f}; all survivors within 2σ of "
          f"the nearest center: cluster {nc:.3f} vs uniform {nu:.3f} (virtual centers, same K / σ distribution)")
    ec = copy.deepcopy(load_config()["env_config"])
    ec.update(map_mode="file", target_mode="file", map_path="maps/map_target/map1.json", depot=None)
    sim = RoleSimulation(ec)
    sim.reset()
    assert sim.layout_info["layout"] == "file" and len(sim.targets) > 0
    print(f"[3] fixed layout (target_mode file, maps/map_target/map1.json): {len(sim.targets)} survivors, layout 'file'")
    print("test_target_layout: all ok")


if __name__ == "__main__":
    main()

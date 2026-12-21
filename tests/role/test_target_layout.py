"""실종자 (조난자) 배치 점검 — env/core/map_gen.py sample_targets, 학습 설정 env (random 맵, B = 150), ray 불필요.

    python -m tests.role.test_target_layout

[1] uniform / cluster (cluster_uniform_prob 0 — 매 에피소드 군집) 각 20 에피소드: 모든 실종자가 왕복 가능 셀 (실제 지도 depot BFS
    2 d* <= B) 에 있고 한 셀에 하나, 실종자 수 = num_targets 범위, 배치 정보 (layout, K, σ, ρ_bg) 가 설정 범위 안.
[2] 최근접 실종자 간 평균 BFS 거리 (실제 지도): cluster < uniform.
[3] 고정 배치 (target_mode file · 맵 파일 조난자) 는 그대로 동작 (layout 'file').
"""
import copy

import numpy as np

from env.core.map_gen import depot_distance
from env.core.pathfinding import bfs_field
from env.role.simulation import RoleSimulation
from training.config_loader import load_config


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
        out.append(float(np.mean(nn)))
    return out


def main():
    u, c = episodes("uniform"), episodes("cluster")
    print(f"[1] uniform / cluster 20 episodes each: all survivors on round-trip cells (2 d* <= B), no duplicates, counts and "
          f"layout parameters inside the config ranges")
    assert np.mean(c) < np.mean(u), (np.mean(c), np.mean(u))
    print(f"[2] mean nearest-survivor BFS distance: cluster {np.mean(c):.2f} < uniform {np.mean(u):.2f}")
    ec = copy.deepcopy(load_config()["env_config"])
    ec.update(map_mode="file", target_mode="file", map_path="maps/map_target/map1.json", depot=None)
    sim = RoleSimulation(ec)
    sim.reset()
    assert sim.layout_info["layout"] == "file" and len(sim.targets) > 0
    print(f"[3] fixed layout (target_mode file, maps/map_target/map1.json): {len(sim.targets)} survivors, layout 'file'")
    print("test_target_layout: all ok")


if __name__ == "__main__":
    main()

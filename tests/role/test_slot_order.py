"""S 노드 앞부분 (할당 가능 후보 victim_slots) 정렬 점검 — 여유 시간 τ - t - d (급한 순) -> BFS 거리 d -> 생존자 번호.

    python -m tests.role.test_slot_order

UAV 0 의 BFS 장 (fields[0]) 과 생존자 마감을 직접 정해 다섯 생존자 (s_max = 3):
    A  d 50  τ 60   여유 10   (멀지만 가장 급함)
    B  d  5  τ 100  여유 95   (가장 가까움 — 여유가 커서 잘림)
    C  d 10  τ 30   여유 20
    D  d  8  τ 28   여유 20   (C 와 여유 동률 -> 가까운 D 먼저)
    E  d  8  τ 28   여유 20   (D 와 여유 · 거리 동률 -> 번호 작은 D 먼저)
기대: victim_slots[0] = [A, D, E] (n_assignable 5), S 노드 = 같은 순서 (s_max 를 채워 뒷부분 없음), 평가 slot_snapshot 재현 일치,
s_max = 5 면 [A, D, E, C, B].
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402


def _sim(s_max):
    from env.core.modes import Mode
    from env.role.simulation import RoleSimulation
    from training.config_loader import MC_FILES, load_config
    env = dict(load_config(MC_FILES)["env_config"], s_max=s_max, num_targets=[8, 8], max_targets=8)
    sim = RoleSimulation(env)
    sim.random_state = np.random.RandomState(0)
    sim.reset()
    for a in sim.agents:
        a.mode, a.assigned_target = Mode.EXPLORE, None
    sim.time = 0
    spec = {"A": (50, 60), "B": (5, 100), "C": (10, 30), "D": (8, 28), "E": (8, 28)}
    names = sorted(spec)                                        # 번호 순 = A, B, C, D, E (D < E)
    sim.knowledge.known_free[0][:] = ~np.asarray(sim.obstacles, bool)   # 지도 전체 관측 — 귀환 거리 d_kn 이 닿게 (ε 의 귀환 구간)
    sim._prepare_role()
    field = np.full((sim.rows, sim.cols), -1, np.int32)
    ids = {}
    for ti, t in enumerate(sim.targets):
        t.rescued_at = t.expired_at = None
        t.discovered_at = 0 if ti < len(names) else None
        if ti < len(names):
            d, tau = spec[names[ti]]
            t.end_time = tau
            field[t.pos] = d
            sim.knowledge.known_free[0][t.pos] = True
            ids[names[ti]] = ti
    sim.fields[0] = field
    sim.beliefs.rescued[0] = set()
    sim._pair_cache = {}
    sim._build_victim_slots()
    return sim, ids


def main():
    from eval_common.episode import slot_snapshot
    sim, ids = _sim(3)
    got = sim.victim_slots[0]
    want = [ids[k] for k in "ADE"]
    assert got == want and sim.n_assignable[0] == 5, (got, want, sim.n_assignable[0])
    assert sim.s_nodes(0) == want, sim.s_nodes(0)
    slot_snapshot(sim)                                          # 평가 재현 (같은 키) — 다르면 assert
    print(f"[1] s_max 3: victim_slots = A, D, E (far but urgent A first, nearest B cut; slack tie C/D -> nearer D; "
          f"slack + distance tie D/E -> lower id D)")
    sim, ids = _sim(5)
    assert sim.victim_slots[0] == [ids[k] for k in "ADECB"], sim.victim_slots[0]
    print("[2] s_max 5: victim_slots = A, D, E, C, B")
    print("test_slot_order: all ok")


if __name__ == "__main__":
    main()

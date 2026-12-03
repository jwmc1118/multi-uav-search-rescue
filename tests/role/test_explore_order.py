"""탐색 1 단계 규칙 (utility 점수 (N_m / (n_m + 1)) / (d_im + 1)^α · MinPos) · 2 단계 거리 Hungarian 점검 — ray 불필요.

    python -m tests.role.test_explore_order

 [1] MinPos (policies/role_rules.py rule_minpos, Bautin et al. 2012): UAV A, B / 덩어리 X, Y — A 는 X 에, B 는 Y 에 가장 가까움 ->
     A -> X, B -> Y (env 1 단계, 번호 순). 순위 동률 (둘 다 0) 이면 거리로 (가까운 덩어리). 다른 EXPLORE UAV 가 X 에 더 가까우면
     X 의 순위 1 -> 더 먼 Y (순위 0). 앞 차례의 선택은 순위에 영향 없음 (n_m 은 2 단계용으로만 갱신)
 [2] utility 단위: 번호 순으로 고르고, 앞 UAV 가 고른 덩어리의 n_m 이 다음 UAV 점수에 반영 — 큰 덩어리 A (12 칸) 를 UAV 0 이 고르면
     UAV 1 에게 A 점수가 반으로 줄어 작은 덩어리 B 로 (갱신이 없으면 둘 다 A)
 [3] env 장면 (utility): UAV 옆 8 칸 덩어리 vs 먼 30 칸 덩어리 -> α 0 이면 큰 덩어리, α 1 이면 가까운 덩어리
 [4] rule_explore: 점수 최대 덩어리 (α 1 -> 먼 큰 덩어리, α 2 -> 가까운 작은 덩어리)
 [5] 2 단계: 비용 행렬 = 구간까지 BFS 최소 거리, 배정 = 총 거리 합 최소 (전수 비교), 기존 goal 이 든 구간 우대 없음
"""
import itertools
import os

import numpy as np

from env.core.modes import Mode
from policies.role_rules import RuleDecider, rule_explore, rule_minpos
from tests.role.test_events_targeted import fresh
from tests.role.test_explore import line, place, set_front, tick

E = Mode.EXPLORE.value
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def stage1(sim, uavs, explore_fn):
    """uavs 를 EXPLORE 로 재결정 (주기) — 1 단계는 explore_fn. 반환 {UAV: 고른 덩어리 id}, 1 단계 차례."""
    g = RuleDecider()
    sim.events = [{"periodic"} if i in uavs else set() for i in range(sim.n_agents)]
    sim._set_decide_order()
    sim.mask_violation_step = 0
    sim._decide(lambda i, m: E, lambda i, m: g.rescue(sim, i, m), explore_fn, lambda i, m: g.explore_sub(sim, i, m))
    return {i: sim.agents[i].blob for i in uavs}, [j for st, j in sim.decision_seq if st == "s1"]


def blob_id(sim, cell):
    return next(b.id for b in sim.clusters_of(0) if cell in b.cell_set())


def minpos_sim(pos, components=None):
    sim = fresh(len(pos), components=components or {"role": "learn", "rescue": "llf", "explore": "minpos"})
    sim.time = 0
    place(sim, pos)
    set_front(sim, line(10, 8, 12) | line(10, 28, 32))                  # X = 열 8-12, Y = 열 28-32 (같은 크기)
    tick(sim)
    return sim


def check_minpos_unit():
    mp = lambda sim: (lambda i, m: rule_minpos(sim, i, m))
    sim = minpos_sim([(10, 2), (10, 38)])                               # A 는 X 쪽, B 는 Y 쪽
    X, Y = blob_id(sim, (10, 8)), blob_id(sim, (10, 28))
    got, order = stage1(sim, [0, 1], mp(sim))
    assert got == {0: X, 1: Y} and order == [0, 1], (got, order)
    sim = minpos_sim([(10, 18), (25, 5)])                               # A: X d 6 / Y d 10, B (RESCUE 중, EXPLORE 아님) 무관
    sim.agents[1].mode = Mode.RETURN
    got1, _ = stage1(sim, [0], mp(sim))
    assert got1[0] == blob_id(sim, (10, 8)), got1                       # 순위 둘 다 0 -> 거리 (X)
    sim = minpos_sim([(10, 18), (10, 9)])                               # B 는 X 위 (EXPLORE, 재결정 안 함): A 에게 X 순위 1
    sim.agents[1].mode, sim.agents[1].blob = Mode.EXPLORE, blob_id(sim, (10, 8))
    tick(sim)
    got2, _ = stage1(sim, [0], mp(sim))
    assert got2[0] == blob_id(sim, (10, 28)), got2                     # X 는 더 가깝지만 순위 1 -> Y (순위 0)
    sim = minpos_sim([(10, 3), (10, 4)])                                # 둘 다 X 쪽 (B 가 X 에 1 칸 더 가까움)
    got3, _ = stage1(sim, [0, 1], mp(sim))
    X3 = blob_id(sim, (10, 8))
    assert got3 == {0: X3, 1: X3}, got3                                 # A: X · Y 순위 1 · 1 -> 거리로 X, B: X 순위 0 — A 가 X 를
                                                                        #   먼저 골랐어도 B 의 순위는 위치로만 (utility 와 달리 나눠 갖지 않음)
    print(f"[1] MinPos: A nearest X / B nearest Y -> A->X, B->Y (order {order}); rank tie (0, 0) -> nearer blob X; another "
          f"EXPLORE UAV closer to X -> A takes Y (rank 0) though X is nearer; both near X -> both X (ranks from positions only, "
          f"not earlier picks)")


def check_utility_unit():
    sim = fresh(2, components={"role": "learn", "rescue": "cbba", "explore": "utility"}, explore={"order_dist_alpha": 1.0})
    sim.time = 0
    place(sim, [(10, 20), (10, 21)])
    set_front(sim, line(5, 15, 26) | line(15, 17, 24))                  # A 12 칸 · B 8 칸, 두 UAV 모두 거리 5
    tick(sim)
    A, B = blob_id(sim, (5, 15)), blob_id(sim, (15, 17))
    got, order = stage1(sim, [0, 1], lambda i, m: rule_explore(sim, i, m))
    a, b = (next(x for x in sim.clusters_of(0) if x.id == k) for k in (A, B))
    sc = lambda i, blob, n: (len(blob.cell_set()) / (n + 1)) / (sim.blob_dist(i, blob) + 1)
    assert order == [0, 1] and got == {0: A, 1: B}, (order, got)
    assert sc(1, a, 0) > sc(1, b, 0) and sc(1, a, 1) < sc(1, b, 0)       # 갱신이 없었다면 UAV 1 도 A
    print(f"[2] utility: id order {order}; UAV 0 takes A (score {sc(0, a, 0):.2f}), n_A -> 1 so UAV 1's A score "
          f"{sc(1, a, 0):.2f} -> {sc(1, a, 1):.2f} < B {sc(1, b, 0):.2f} -> UAV 1 takes B")


def two_blob_sim(alpha, near=8):
    sim = fresh(1, components={"role": "learn", "rescue": "cbba", "explore": "utility"}, explore={"order_dist_alpha": alpha})
    sim.time = 0
    place(sim, [(10, 3)])
    front_mask = line(10, 5, 4 + near) | line(27, 5, 34)              # 가까운 작은 덩어리 (near 칸) / 먼 큰 덩어리 (30 칸)
    set_front(sim, front_mask)
    tick(sim)
    return sim


def blob_of(sim, i):
    b = sim.blob_index[sim.comp[i]][sim.agents[i].blob]
    return "near" if len(b.cell_set()) < 30 else "far"


def check_env_scene():
    from tests.role.test_decide_order import run_decide
    out = {}
    for a in (0.0, 1.0):
        sim = two_blob_sim(a)
        _, s1 = run_decide(sim, role={0: E}, ev="periodic")
        out[a] = (blob_of(sim, 0), s1)
    assert out[0.0][0] == "far" and out[1.0][0] == "near", out
    print(f"[3] env utility scene (UAV next to an 8-cell blob, 30-cell blob far away): α 0 -> {out[0.0][0]} (large) blob, "
          f"α 1 -> {out[1.0][0]} blob")


def check_rule_explore():
    res, scores = {}, {}
    for a in (1.0, 2.0):
        sim = two_blob_sim(a, near=3)                                 # 가까운 3 칸 (d 2) / 먼 30 칸 (d 17)
        sim.agents[0].mode = Mode.EXPLORE
        slots = sim.clusters_of(0)
        k = rule_explore(sim, 0, sim.explore_mask(0))
        res[a] = "near" if len(slots[k].cell_set()) == 3 else "far"
        sc = {("near" if len(b.cell_set()) == 3 else "far"): len(b.cell_set()) / (sim.blob_dist(0, b) + 1) ** a for b in slots}
        scores[a] = {k_: round(v, 3) for k_, v in sc.items()}
        assert res[a] == max(sc, key=sc.get), (a, res, sc)
    assert res == {1.0: "far", 2.0: "near"}, res
    print(f"[4] rule_explore: best score blob -> α 1 {res[1.0]} {scores[1.0]}, α 2 {res[2.0]} {scores[2.0]}")


def check_stage2_distance():
    from policies.role_rules import distance_hungarian, seg_distance
    sim = fresh(3)
    sim.time = 0
    place(sim, [(14, 4), (14, 20), (14, 34)])
    set_front(sim, line(15, 5, 34))
    tick(sim)
    cells = sorted(sim.clusters_of(0)[0].cell_set(), key=lambda c: c[1])
    segs = [(frozenset(cells[0:10]), None), (frozenset(cells[10:20]), None), (frozenset(cells[20:30]), None)]
    members = [0, 1, 2]
    D = np.array([[seg_distance(sim, i, segs[s][0]) for s in range(3)] for i in members], float)
    for i in members:                                                  # BFS 최소 거리와 같은지
        for s in range(3):
            assert D[i, s] == min(int(sim.fields[i][c]) for c in segs[s][0])
    best = min(itertools.permutations(range(3)), key=lambda p: sum(D[i, p[i]] for i in members))
    got = distance_hungarian(sim, members, segs)
    assert sum(D[i, got[i]] for i in members) == sum(D[i, best[i]] for i in members), (got, best)
    # goal 우대 없음: R0 (14, 15) · R1 (14, 16), 구간 왼쪽 (열 5-19) / 오른쪽 (20-34) -> 거리로 R0 왼쪽 · R1 오른쪽 (1 + 4).
    # R0 의 goal 을 오른쪽 구간에 두어도 배정이 그대로 (goal 구간 우대 없음)
    sim2 = fresh(2)
    sim2.time = 0
    place(sim2, [(14, 15), (14, 16)])
    set_front(sim2, line(15, 5, 34))
    tick(sim2)
    c2 = sorted(sim2.clusters_of(0)[0].cell_set(), key=lambda c: c[1])
    segs2 = [(frozenset(c2[:15]), None), (frozenset(c2[15:]), None)]
    base = distance_hungarian(sim2, [0, 1], segs2)
    sim2.agents[0].goal = (15, 30)
    got2 = distance_hungarian(sim2, [0, 1], segs2)
    assert base == got2 == {0: 0, 1: 1}, (base, got2)
    print(f"[5] stage 2: cost = BFS min distance {D.astype(int).tolist()}, assignment {got} = min total "
          f"{int(sum(D[i, got[i]] for i in members))}; own goal in the other segment -> assignment unchanged {got2} (no goal bonus)")


if __name__ == "__main__":
    check_minpos_unit()
    check_utility_unit()
    check_env_scene()
    check_rule_explore()
    check_stage2_distance()
    print("test_explore_order: all ok")

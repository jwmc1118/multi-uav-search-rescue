"""귀환 거리 d_known 통일 점검 (ray 불필요) — "어떤 지점 -> depot" 구간은 모두 d_kn (관측된 free 셀만 지나는 BFS), 목표까지
d(p_i, p) 와 σ 의 depot -> 생존자 구간은 미지 통과 BFS 그대로.

    python -m tests.role.test_known_return

장면: 30 × 40 빈 맵, depot (15, 20). 열 25 의 3 – 29 행을 미관측 (known_free False — 장애물 아님) 으로 만들어 미지 통과 BFS 는
벽을 그냥 지나가지만 d_kn 은 0 – 2 행 틈으로 돌아간다. UAV 0 (15, 28) · UAV 1 (15, 18), 생존자 v (15, 30).
 [1] feasible 은 d_kn 기준: d(0, v) 2 + depot_dist(v) 10 = 12 <= e 20 이라 예전 기준은 True, d_kn(v) 26 이라 2 + 26 > 20 -> False
     (e 를 28 로 올리면 True). 구조 후보 (victim_slots) 에서도 빠짐
 [2] d_kn 도달 불가 셀 (관측된 free 이지만 8 이웃이 모두 미관측) 은 에너지가 충분해도 feasible False (미지 통과 BFS 로는 닿음)
 [3] σ 의 depot 경유 ETA = d_kn(p_l, dep) + d(dep, p_s) (용량 0 · 용량 있으나 ε = 0 두 경우), 관측 us_sigma 와 일치
 [4] CBBA: 번들 끝 -> depot 구간 ddep = d_kn (그룹 지도), 할당 입력 asg_dep 도 d_kn — 그래서 e = 20 인 UAV 0 은 v 에 입찰 못 함
 [5] E5 진단: RESCUE 중 강제 귀환 -> e5_rescue_enroute 1 · 해제된 구조 목표 1 / 새 할당 1 -> rescue_wasted_rate 1,
     e5_fallback_depot_dist 0
"""
import numpy as np

from env.core.modes import Mode
from tests.role.test_events_targeted import add_victim, fresh
from tests.role.test_explore import place, tick

WALL_C = 25


def scene(energy=20):
    sim = fresh(2)
    assert sim.depot == (15, 20), sim.depot
    for k in range(sim.n_agents):
        sim.knowledge.known_free[k][3:, WALL_C] = False             # 미관측 벽 (0 – 2 행만 틈)
    place(sim, [(15, 28), (15, 18)])
    v = add_victim(sim, (15, 30), deadline=200)
    sim.agents[0].energy = energy
    tick(sim)
    return sim, v


def check_feasible():
    sim, v = scene(energy=20)
    p = sim.targets[v].pos
    d, dd, dk = sim._dist(0, p), sim.depot_dist(0, p), sim.d_kn(0, p)
    assert (d, dd, dk) == (2, 10, 26), (d, dd, dk)
    old = sim.agents[0].energy >= sim.drain * (d + dd)
    assert old and not sim.feasible(0, p), "feasible 이 d_kn 기준이 아님"
    assert v not in sim.victim_slots[0], sim.victim_slots[0]
    sim.agents[0].energy = d + dk
    tick(sim)
    assert sim.feasible(0, p) and v in sim.victim_slots[0]
    print(f"[1] feasible: d {d} + depot_dist {dd} = {d + dd} <= e 20 (old True) but d + d_kn {d + dk} > 20 -> False, "
          f"not a rescue candidate; e = {d + dk} -> True")


def check_unreachable():
    sim, _ = scene(energy=10 ** 6)
    cell = (25, 35)
    for k in range(sim.n_agents):
        K = sim.knowledge.known_free[k]
        K[cell[0] - 1:cell[0] + 2, cell[1] - 1:cell[1] + 2] = False
        K[cell] = True
    tick(sim)
    assert sim.d_kn(0, cell) is None and sim.depot_dist(0, cell) is not None and sim._dist(0, cell) < 10 ** 9
    assert not sim.feasible(0, cell)
    print(f"[2] d_kn unreachable cell {cell} (8 neighbours unobserved): depot_dist {sim.depot_dist(0, cell)}, "
          f"e = 1e6 -> feasible False")


def check_sigma():
    out = []
    for case in ("cap0", "eps0"):
        sim, v = scene(energy=150 if case == "cap0" else 20)
        a0 = sim.agents[0]
        if case == "cap0":
            a0.capacity = 0
        tick(sim)
        p = sim.targets[v].pos
        d_ds = int(sim.group_depot_field[sim.comp[0]][p])
        want_eta = sim.d_kn(0) + d_ds
        assert sim.d_kn(0) != sim._dist(0, sim.depot)                   # 예전 첫 구간 (미지 통과) 과 구분되는 장면
        assert sim.eta(0, p, sim._dist(0, p), d_ds) == want_eta
        ob = sim.rl_observation()
        s_ = list(ob["agents"][0]["s_ids"]).index(v)
        want = float(np.clip((200 - sim.time - want_eta) / 200, -1, 1))
        got = float(ob["agents"][0]["us_sigma"][0, s_])
        assert abs(got - want) < 1e-6, (case, got, want)
        out.append((case, sim.d_kn(0), sim._dist(0, sim.depot), d_ds, got))
    print("[3] sigma via depot: " + "; ".join(f"{c}: ETA = d_kn(l) {k} + d(dep, s) {ds} (old first leg {o}), sigma {g:.3f}"
                                             for c, k, o, ds, g in out))


def check_cbba():
    import policies.cbba as cb
    sim, v = scene(energy=20)
    v0 = add_victim(sim, (15, 22), deadline=200)                        # 두 UAV 의 지금 목표 (depot 근처)
    tick(sim)
    for i in (0, 1):
        sim._assign_rescue(i, v0)
    sim.events = [set(), set()]
    sim._set_decide_order()
    seen = {}
    orig = cb.cbba

    def spy(*a, **k):
        seen["ddep"] = k["ddep"]
        return orig(*a, **k)
    cb.cbba = spy
    try:
        paths = sim._run_cbba(0, [0, 1])
    finally:
        cb.cbba = orig
    p = sim.targets[v].pos
    assert seen["ddep"](v) == sim.d_kn(0, p) == 26 and sim.depot_dist(0, p) == 10
    assert seen["ddep"](v0) == sim.d_kn(0, sim.targets[v0].pos)
    assert v not in paths[0], paths                                     # 2 + 26 > 20 — 예전 (2 + 10 <= 20) 이면 입찰 가능
    s_ids, _, _, _, asg_dep = sim._assign_inputs(0, sim.s_nodes(0))
    for s_, ti in enumerate(s_ids):
        if ti >= 0:
            assert asg_dep[s_] == sim.d_kn(0, sim.targets[int(ti)].pos), (ti, asg_dep[s_])
    print(f"[4] CBBA: ddep(v) = d_kn {seen['ddep'](v):.0f} (depot_dist 10), UAV 0 (e 20) bundle {paths[0]} without v; "
          f"asg_dep = d_kn for all S nodes")


def check_e5_diag():
    sim = fresh(2, events={"period": 5})
    dr, dc = sim.depot
    place(sim, [(dr, dc + 8), (dr + 3, dc)])
    v = add_victim(sim, (dr, dc + 15), deadline=300)
    tick(sim)
    sim.events = [set(), set()]
    sim._set_decide_order()
    sim._set_rescue(0, v, None, {}, {}, {"rescue": [False, False]})
    a = sim.agents[0]
    a.energy = sim.d_kn(0)
    sim.events = [set(), set()]
    sim._set_decide_order()
    sim.step()
    assert a.mode is Mode.RETURN and a.forced_return
    es = sim.event_summary()
    got = {k: es[k] for k in ("e5_rescue_enroute", "e5_search", "e5_other", "rescue_wasted", "rescue_assigned",
                              "rescue_wasted_rate", "e5_fallback_depot_dist", "forced_return")}
    assert got == {"e5_rescue_enroute": 1, "e5_search": 0, "e5_other": 0, "rescue_wasted": 1, "rescue_assigned": 1,
                   "rescue_wasted_rate": 1.0, "e5_fallback_depot_dist": 0, "forced_return": 1}, got
    print(f"[5] E5 diag: {got}")


if __name__ == "__main__":
    check_feasible()
    check_unreachable()
    check_sigma()
    check_cbba()
    check_e5_diag()
    print("test_known_return: all ok")

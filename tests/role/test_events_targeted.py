"""이벤트 체계 (Role 재결정 원인 periodic / "1"~"5", 대상 UAV 만 재결정) 시나리오 점검 (ray 불필요) — 빈 맵에 frontier /
생존자 / 통신 연결을 직접 놓고 env 결정 경로를 호출. (다른 테스트가 쓰는 공용 도우미 Recorder / add_victim / fresh 도 여기)
시나리오 sim (fresh) 은 주기가 사실상 없고 (tests/role/test_explore.py SCENARIO_PERIOD) t = 1 에서 시작 — 원인을 직접 준다.
주기 · 새 이벤트 "1" 은 tests/role/test_triggers.py.

    python -m tests.role.test_events_targeted

 [1] 새 생존자 (이벤트 "1") -> 그룹 전원 (역할 무관) 재결정, 이미 맡은 생존자는 후보에서 빠짐
 [2] 구조 완료 ("2") / 귀환 완료 ("3") / 목표 무효 ("4") -> 해당 UAV 만 재결정
 [3] 이미 알던 생존자가 통신 병합으로 다른 멤버에게 들어옴 -> 그룹 전원 "1" (ev1_merge) / 그룹 구성이 바뀌어도 재결정 없음
 [4] goal latch: 구간 경계가 1 step 바뀌어도 목표 유지, 목표 셀이 관측되면 변경, 구간 밖 3 step 연속이면 변경
 [5] 구간 없는 상태 (|C| < m) 가 3 step 연속이면 이벤트 "4" (그 전에는 없음)
 [6] 통신 hysteresis: 거리가 R_c 와 R_c + 1 사이를 오가도 링크가 깜빡이지 않음 (R_c + h 넘으면 해제)
 [7] 같은 step 에 이벤트가 겹쳐도 재결정 1 번, 원인은 모두 기록
 [8] 강제 귀환 (E5, "5"): e - drain < d_kn(다음 셀) 이면 RETURN · d_kn 경로, 다음 원인 {"5"} (마스크 RETURN 만), depot 도착까지 다른
     원인 없음, 도착 "3" · 충전, 고갈 없음
"""
import numpy as np

from env.core.modes import Mode
from env.core.targets import Target
from tests.role.test_explore import blank_sim, connect, line, place, set_front, tick


class Recorder:
    """_decide 에 넘기는 결정 함수들. 호출 기록 + 기본값 (지정 없으면 지금 역할 / 마스크 첫 노드)."""

    def __init__(self, sim, role=None, rescue=None, explore=None):
        self.sim, self.role_v, self.rescue_v, self.explore_v = sim, role or {}, rescue or {}, explore or {}
        self.calls = {"role": [], "rescue": [], "explore": [], "sub": []}

    def role(self, i, m):
        self.calls["role"].append(i)
        r = self.role_v.get(i, self.sim.agents[i].mode.value)
        return r if m[r] else int(np.flatnonzero(m)[0])

    def rescue(self, i, m):
        self.calls["rescue"].append(i)
        s = self.rescue_v.get(i)
        return s if s is not None and m[s] else int(np.flatnonzero(m)[0])

    def explore(self, i, m):
        self.calls["explore"].append(i)
        k = self.explore_v.get(i)
        return k if k is not None and m[k] else int(np.flatnonzero(m)[0])

    def sub(self, i, m):
        self.calls["sub"].append(i)
        return int(np.flatnonzero(m)[0])

    def run(self):
        sim = self.sim
        sim.mask_violation_step = 0
        rv, sv, _, viol = sim._decide(self.role, self.rescue, self.explore, self.sub)
        assert viol == 0 and sim.mask_violation_step == 0
        return sv


def add_victim(sim, pos, deadline=300, discovered=True):
    t = Target(pos=tuple(pos), golden_time=deadline)
    t.end_time = deadline
    if discovered:
        t.discovered_at = sim.time
        for k in range(sim.n_agents):
            sim.knowledge.known_free[k][t.pos] = True
    sim.targets.append(t)
    return len(sim.targets) - 1


def fresh(n=3, complete=False, **over):
    """빈 맵 시나리오 sim. 시나리오 생존자는 모두 발견 · 그룹이 앎으로 놓이므로, complete=False (기본) 면 exploration complete
    판정을 끈다 (EXPLORE 마스크 · 이벤트 "4" 가 시나리오를 바꾸지 않게). 그 기능 자체는 complete=True 로 점검
    (tests/role/test_rewards.py check_explore_mask)."""
    sim = blank_sim(n, **over)
    sim.time = 1                                                  # t = 0 은 주기 재결정 시각 — 시나리오는 그 뒤에서 시작
    sim.targets = []
    sim._known = [set() for _ in range(n)]
    if not complete:
        sim.exploration_complete = lambda g: False
    return sim


def three_roles():
    """UAV 0 EXPLORE, 1 RESCUE (생존자 T0), 2 RETURN — 한 그룹."""
    sim = fresh(3)
    place(sim, [(14, 3), (14, 20), (20, 30)])
    set_front(sim, line(15, 5, 34))
    t0 = add_victim(sim, (5, 5))
    tick(sim)
    sim._assign_rescue(1, t0)
    sim._assign_return(2)
    sim.agents[2].capacity = 1
    sim._known = [sim._known_victims(i) for i in range(3)]
    return sim, t0


def check_new_survivor():
    sim, t0 = three_roles()
    a = sim.agents
    add_victim(sim, (25, 35))                                    # 새 생존자 (그룹 belief 에 처음)
    tick(sim)
    ev = sim._collect_events([x.pos for x in a], set(), {})
    assert ev == [{"1"}] * 3 and sim.ev_stats["ev1_explore"] == 1, ev                   # 그룹 전원 (역할 무관)
    sim.events = ev
    sim._set_decide_order()
    assert sim.kind == ["role"] * 3
    rec = Recorder(sim, role={0: Mode.RESCUE.value, 1: Mode.RESCUE.value, 2: Mode.RETURN.value})
    rec.run()
    assert a[0].mode is Mode.RESCUE and a[1].mode is Mode.RESCUE and a[0].assigned_target != a[1].assigned_target, \
        "같은 이벤트에서 앞 차례가 고른 생존자는 후보에서 빠짐 (1:1)"
    print("[1] new survivor (event 1): all three re-decide (role-agnostic); R0 / R1 take different victims (1:1)")


def check_own_events():
    sim, t0 = three_roles()
    a = sim.agents
    prev = [x.pos for x in a]
    prev[2] = (sim.depot[0], sim.depot[1] + 1)
    a[2].pos = sim.depot                                         # RETURN 도착
    ev = sim._collect_events(prev, {1}, {0: "exhausted"})        # R1 구조, R0 구간 소진
    assert ev == [{"4"}, {"2"}, {"3"}], ev
    sim.events = ev
    sim._set_decide_order()
    assert sim.kind == ["role", "role", "role"]
    sim, t0 = three_roles()
    sim.targets[t0].expired_at = sim.time                        # R1 목표 만료 -> R1 만
    ev = sim._collect_events([x.pos for x in sim.agents], set(), {})
    assert ev == [set(), {"4"}, set()], ev
    sim.events = ev
    sim._set_decide_order()
    assert sim.kind == [None, "role", None]
    print("[2] rescued (2) / returned (3) / goal invalid (4) -> only that UAV re-decides "
          "(expired target -> R1 only, others untouched)")


def merge_scene():
    sim = fresh(2)
    place(sim, [(14, 3), (14, 36)])
    connect(sim, [[0], [1]])
    set_front(sim, line(15, 5, 34))
    v = add_victim(sim, (5, 5))
    tick(sim)
    sim._known = [{v}, set()]                                    # R0 만 알던 생존자
    connect(sim)                                                 # 통신 병합 -> R1 도 알게 됨
    tick(sim)
    return sim


def check_known_merge_and_group_change():
    sim = merge_scene()
    ev = sim._collect_events([x.pos for x in sim.agents], set(), {})
    assert ev == [{"1"}, {"1"}] and sim.ev_stats["ev1_merge"] == 1 and sim.ev_stats["ev1_explore"] == 0, ev
    connect(sim, [[0], [1]])                                     # 그룹 구성 변경만
    tick(sim)
    ev = sim._collect_events([x.pos for x in sim.agents], set(), {})
    sim.events = ev
    sim._set_decide_order()
    assert ev == [set(), set()] and sim.kind == [None, None]
    print("[3] victim known by R0 enters R1 by comm merge -> event 1 for both (ev1_merge); "
          "group split / merge alone -> no re-decision")


def check_goal_latch():
    sim = fresh(1)
    place(sim, [(14, 10)])
    set_front(sim, line(15, 5, 34))
    tick(sim)
    a = sim.agents[0]
    a.mode, a.blob = Mode.EXPLORE, sim.clusters_of(0)[0].id
    cur = (15, 12)
    a.goal, a.goal_out = cur, 0
    seg = frozenset((15, c) for c in range(20, 35))              # 경계가 옮겨져 목표 셀이 구간 밖
    hold0 = sim.ev_stats["latch_hold"]
    assert sim._latch_goal(0, seg) == cur and sim._latch_goal(0, seg) == cur, "1~2 step 은 유지"
    assert sim.ev_stats["latch_hold"] == hold0 + 2
    new = sim._latch_goal(0, seg)                                # 3 step 연속 밖 -> 구간 안 가장 가까운 셀
    assert new in seg and new != cur, new
    a.goal, a.goal_out = cur, 0
    inside = frozenset((15, c) for c in range(5, 20))
    assert sim._latch_goal(0, inside) == cur
    sim.knowledge.frontier[0][cur] = False                       # 관측됨 -> 바로 변경
    g2 = sim._latch_goal(0, inside)
    assert g2 != cur and g2 in inside
    print(f"[4] goal latch: target outside segment kept for 2 steps (latch holds +2), changed on 3rd -> {new}; "
          f"observed target -> changed immediately -> {g2}")


def check_no_segment():
    sim = fresh(3)
    place(sim, [(14, 3), (14, 20), (14, 36)])
    set_front(sim, line(15, 5, 34))
    tick(sim)
    sim.events = [{"periodic"}] * 3
    sim._set_decide_order()
    Recorder(sim, role={i: Mode.EXPLORE.value for i in range(3)}).run()
    assert len({x.blob for x in sim.agents}) == 1
    set_front(sim, line(15, 5, 6))                               # 셀 2 개 < 담당자 3 -> 한 대는 구간 없음
    got = []
    for k in range(3):
        sim.time += 1
        ex = tick(sim)
        got.append(sorted(i for i, why in ex.items() if why == "no segment"))
    assert got[0] == [] and got[1] == [] and len(got[2]) == 1, got
    ev = sim._collect_events([x.pos for x in sim.agents], set(), ex)
    assert "4" in ev[got[2][0]]
    print(f"[5] |C| < m: no segment for R{got[2][0]} -> event 4 only after 3 consecutive steps ({got})")


def check_hysteresis():
    sim = fresh(2)
    kn = sim.knowledge
    R = sim.agents[0].comm_range
    h = kn.hysteresis
    assert h == 2
    seq = [R, R + 1, R, R + 1, R + 2, R + 1, R + 3, R]
    links, links0 = [], []
    prev = np.zeros((2, 2), bool)
    prev0 = np.zeros((2, 2), bool)
    for d in seq:
        place(sim, [(10, 5), (10, 5 + d)])
        adj = kn.compute_adjacency(prev)
        links.append(bool(adj[0, 1]))
        prev = adj
        kn.hysteresis = 0
        adj0 = kn.compute_adjacency(prev0)
        links0.append(bool(adj0[0, 1]))
        prev0 = adj0
        kn.hysteresis = h
    assert links == [True, True, True, True, True, True, False, True], links
    assert links0 == [True, False, True, False, False, False, False, True], links0
    print(f"[6] hysteresis (R_c {R}, h {h}): distance {seq} -> link {[int(x) for x in links]} (no flicker); "
          f"without hysteresis {[int(x) for x in links0]}")


def check_overlap_once():
    sim, t0 = three_roles()
    sim.events = [{"1", "4"}, {"2", "4"}, set()]
    n_log = len(sim.ev_log)
    sim._set_decide_order()
    assert sim.decide_order == [0, 1]
    causes = sorted(e["event"] for e in sim.ev_log[n_log:] if e["trigger"] == 1)
    rec = Recorder(sim)
    rec.run()
    assert sorted(rec.calls["role"]) == [0, 1] and causes == ["2", "4"], (rec.calls, causes)
    print(f"[7] overlapping events -> one re-decision per UAV (role calls {sorted(rec.calls['role'])}), causes logged {causes}")


def check_forced_return():
    """강제 귀환 (E5): RESCUE UAV 의 에너지가 다음 셀 (생존자 쪽, depot 에서 멀어짐) 의 귀환 거리 d_kn 를 못 덮으면
    (e - drain < d_kn(p')) 그 step 에 RETURN 으로 바꿔 d_kn 경로로 한 칸 (맡던 생존자 해제 · 다른 UAV 가 다시 맡을 수 있음).
    다음 step 재결정 원인 = {"5"} 만 (역할 마스크 RETURN 만), depot 도착까지 주기 재결정 등 다른 원인 없음, 도착하면 "3" ·
    재보급 + 충전, 그동안 e >= d_kn(p) (고갈 없음)."""
    sim = fresh(2, events={"period": 5})
    dr, dc = sim.depot
    p0 = (dr, dc + 8)                                             # depot 에서 8 칸
    place(sim, [p0, (dr + 3, dc)])
    v = add_victim(sim, (dr, dc + 15), deadline=300)              # depot 에서 더 먼 쪽
    tick(sim)
    sim._assign_rescue(0, v)
    a = sim.agents[0]
    a.energy = sim.d_kn(0)                                        # 딱 돌아갈 만큼 (다음 셀 d_kn = 9 > e - 1 = 7)
    sim.events = [set(), set()]
    sim._set_decide_order()
    done, info = sim.step()
    assert a.mode is Mode.RETURN and a.forced_return and a.assigned_target is None, (a.mode, a.assigned_target)
    assert info["forced_return"] == [1.0, 0.0] and info["return_cause"][0] == "return_energy"
    assert a.pos == (dr, dc + 7) and sim.events[0] == {"5"}, (a.pos, sim.events[0])
    assert v not in sim.held_by_others(1) and sim.ev_stats["return_causes"]["return_energy"] == 1
    m = sim.role_mask(0)
    assert m.tolist() == [False, False, True], m
    seen, steps = [], 0
    while a.pos != sim.depot:
        assert a.energy >= sim.d_kn(0), (a.energy, sim.d_kn(0))
        done, info = sim.step()
        seen.append(set(sim.events[0]))
        steps += 1
        assert steps < 20
    assert all(e <= {"3"} for e in seen[:-1]) and "3" in seen[-1], seen
    assert not a.forced_return and a.energy == a.energy_max and sim.energy_depleted == 0
    print(f"[8] forced return E5: e = d_kn(p) = 8, next cell d_kn 9 > e - 1 -> RETURN (target T{v} released, cause energy), "
          f"next causes {{'5'}} (mask RETURN only); periodic (period 5) excluded on the way, '3' on arrival after {steps} steps, "
          f"charged to B, no depletion")


if __name__ == "__main__":
    check_forced_return()
    check_new_survivor()
    check_own_events()
    check_known_merge_and_group_change()
    check_goal_latch()
    check_no_segment()
    check_hysteresis()
    check_overlap_once()
    print("test_events_targeted: all ok")

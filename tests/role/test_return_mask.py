"""부분 귀환 (용량이 남아도 RETURN) 점검 (ray 불필요).

    python -m tests.role.test_return_mask

 [1] 역할 마스크 = 표: cap 0 -> RETURN, EXPLORE / 0 < cap < cap_max 이고 부족분 >= return_min_deficit
     -> RESCUE, EXPLORE, RETURN / 부족분 < return_min_deficit -> RESCUE, EXPLORE / cap_max -> RESCUE, EXPLORE
 [2] depot 에서 충전 직후 RETURN 막힘 (반복 귀환 없음) + 이벤트 "3" (재보급 + 충전 완료)
 [3] 에너지 귀환: e / B <= return_energy_frac 면 RETURN 허용 (물품이 가득 차도), 재결정 원인 "5" (강제 귀환 E5) 면 RETURN 만
"""
import numpy as np

from env.core.modes import Mode
from tests.role.test_events_targeted import add_victim, fresh
from tests.role.test_explore import line, place, set_front, tick

E, R, D = Mode.EXPLORE.value, Mode.RESCUE.value, Mode.RETURN.value


def roles(m):
    return {name for name, k in (("EXPLORE", E), ("RESCUE", R), ("RETURN", D)) if m[k]}


def setup(**over):
    # 역할 마스크 표 자체 (rescue learn — rescue llf / cbba 의 추가 조건 |A_g| > n^res_<i 는 tests/role/test_rescue_assign.py)
    sim = fresh(2, components={"role": "learn", "rescue": "learn", "explore": "learn"}, **over)
    place(sim, [(14, 3), (25, 30)])
    set_front(sim, line(15, 5, 34))
    add_victim(sim, (5, 5))
    tick(sim)
    return sim


def check_table():
    sim = setup(role={"return_min_deficit": 1})
    a = sim.agents[0]
    rows = []
    full = a.capacity_max                                           # q_max = 5
    for cap, want in ((0, {"RETURN", "EXPLORE"}), (1, {"RESCUE", "EXPLORE", "RETURN"}), (full - 1, {"RESCUE", "EXPLORE", "RETURN"}),
                      (full, {"RESCUE", "EXPLORE"})):
        a.capacity = cap
        got = roles(sim.role_mask(0))
        assert got == want, (cap, got, want)
        rows.append(f"cap {cap}: {sorted(got)}")
    sim = setup(role={"return_min_deficit": 2})
    sim.agents[0].capacity = full - 1                              # 부족분 1 < 2
    assert roles(sim.role_mask(0)) == {"RESCUE", "EXPLORE"}
    sim.agents[0].capacity = full - 2                              # 부족분 2 >= 2
    assert roles(sim.role_mask(0)) == {"RESCUE", "EXPLORE", "RETURN"}
    # 할당 가능 생존자 / 덩어리가 없으면 그 역할 막힘, 전부 막히면 RETURN
    sim = setup()
    sim.targets = []
    set_front(sim, np.zeros_like(sim.knowledge.frontier[0]))
    tick(sim)
    sim.agents[0].capacity = 3
    assert roles(sim.role_mask(0)) == {"RETURN"}, "전부 막히면 RETURN fallback"
    print(f"[1] role mask table (cap_max {full}, min_deficit 1): " + " / ".join(rows) +
          "; min_deficit 2: cap 2 -> no RETURN, cap 1 -> RETURN; nothing available -> RETURN fallback")


def check_refill():
    sim = setup()
    a = sim.agents[0]
    a.capacity = 1
    sim._assign_return(0)
    prev = [(sim.depot[0], sim.depot[1] + 1), sim.agents[1].pos]
    a.pos = sim.depot
    sim._process_refill(None)
    sim._prepare_role()
    assert a.capacity == a.capacity_max
    ev = sim._collect_events(prev, set(), {})
    assert "3" in ev[0], ev
    m = sim.role_mask(0)
    assert not m[D], "충전 직후 RETURN 이 열려 있음 (반복 귀환)"
    print(f"[2] RETURN arrival at depot -> refill to cap_max {a.capacity}, event 3; right after refill mask {sorted(roles(m))} "
          f"(RETURN blocked)")


def check_energy_return():
    """에너지 귀환 조건: 가득 찬 물품 (부분 귀환 불가) 이어도 e / B <= return_energy_frac (0.5) 면 RETURN 허용, 그보다 크면
    불가. 재결정 원인 "5" (강제 귀환 E5) 면 RETURN 만. null 이면 에너지 조건 없음."""
    sim = setup()
    a = sim.agents[0]
    a.capacity = a.capacity_max
    B = a.energy_max
    a.energy = int(0.6 * B)
    assert roles(sim.role_mask(0)) == {"RESCUE", "EXPLORE"}, roles(sim.role_mask(0))
    a.energy = int(0.5 * B)
    assert roles(sim.role_mask(0)) == {"RESCUE", "EXPLORE", "RETURN"}, roles(sim.role_mask(0))
    sim.events[0] = {"5"}
    assert roles(sim.role_mask(0)) == {"RETURN"}
    sim.events[0] = {"periodic"}
    sim.cfg["return_energy_frac"] = None
    assert roles(sim.role_mask(0)) == {"RESCUE", "EXPLORE"}
    print(f"[3] energy return: full supply, e/B 0.6 -> no RETURN; e/B 0.5 (<= return_energy_frac) -> RETURN allowed; "
          f"cause '5' (E5) -> RETURN only; return_energy_frac null -> no energy condition")


if __name__ == "__main__":
    check_table()
    check_refill()
    check_energy_return()
    print("test_return_mask: all ok")

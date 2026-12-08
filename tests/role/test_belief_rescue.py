"""결정의 구조 상태 = belief 점검 (env/core/beliefs.py) — 결정은 전역 rescued_at 을 보지 않는다.

    python -m tests.role.test_belief_rescue

빈 맵, UAV 0 (그룹 A) 과 UAV 1 (그룹 B) 은 끊겨 있고 둘 다 생존자 V 를 안다 (지도에 있음). UAV 0 이 V 를 구조:
[1] 구조한 그룹 A (UAV 0) 는 V 를 할당 후보 · 아는 생존자에서 뺀다 (자기 구조 belief)
[2] 모르는 그룹 B (UAV 1) 는 V 를 여전히 할당 후보 (victim_slots · _assignable) · 아는 생존자 (_known_victims) 로 보고, V 를 쫓던
    UAV 1 의 목표도 무효가 아니다 (이벤트 "4" 없음)
[3] UAV 1 이 V 칸을 센서로 보면 -> belief 갱신 -> 목표 무효 이벤트 "4" (rescue_invalid) 로 재결정
[4] UAV 1 이 그룹 A 와 연결되면 (n-hop 병합) -> 같은 "4"
[5] 모르는 UAV 1 이 이미 구조된 칸에 도착: 구조 · 용량 소모 없음 (물리 판정 Target.active), 그 step 의 센싱으로 알게 되어 "4"
[6] 전체 에피소드 (llf_minpos, 통신 반경을 줄여 그룹이 자주 끊김, sim.step): 이미 구조된 생존자를 목표로 그 칸에 멈춰 있는 UAV 가
    한 step 넘게 남지 않음 (도착한 step 에 알게 되어 다음 결정에서 풀림), 구조 이벤트 수 = 구조된 생존자 수
그룹 발견 수 D_i = {m : known_free[i][m.pos]} ∪ beliefs.rescued[i] (전역 Target.discovered 를 보지 않음) — 그룹 A = UAV 0 · 1, 끊긴
그룹 B = UAV 2, 생존자 X 는 미발견 상태로 만료:
[7] A 가 X 칸을 보기 전엔 발견 2 / 3 (exploration complete 아님, EXPLORE 허용) -> X 칸을 관측하면 3 / 3 -> exploration complete,
    EXPLORE 마스크, A 의 EXPLORE UAV 이벤트 "4" (전역 발견은 그대로 미발견 — 보상 · 평가 기준 불변)
[8] B 가 X 를 τ 전에 봤는지 (전역 discovered_at · B 의 지도) 는 A 의 ρ 에 영향 없음 (A 가 X 칸을 보기 전 / 후 모두)
"""
import numpy as np

from env.core.modes import Mode
from tests.role.test_events_targeted import add_victim, fresh
from tests.role.test_explore import connect, place, tick

V_POS = (5, 7)


def scene():
    """UAV 0 · 1 이 V 를 쫓다가 UAV 0 이 구조 (UAV 1 은 모름)."""
    sim = fresh(2)
    place(sim, [(5, 6), (25, 35)])
    connect(sim, [[0], [1]])
    v = add_victim(sim, V_POS, deadline=300)
    add_victim(sim, (28, 2), deadline=300, discovered=False)     # 에피소드가 끝나지 않게
    tick(sim)
    assert sim.comp[0] != sim.comp[1]
    assert v in sim.victim_slots[0] and v in sim.victim_slots[1]
    sim._assign_rescue(0, v)
    sim._assign_rescue(1, v)
    sim.agents[0].pos = V_POS
    cap0 = sim.agents[0].capacity
    rescued = sim._process_rescues()                              # 물리 구조 (UAV 0 의 belief 에 기록)
    assert [e.target for e in rescued] == [v] and sim.agents[0].capacity == cap0 - 1
    sim.beliefs.update(sim, [{V_POS}, set()])                     # UAV 1 은 V 칸을 못 봄, 끊김 -> 병합 없음
    tick(sim)
    return sim, v


def events(sim):
    return sim._collect_events([a.pos for a in sim.agents], set(), {})


def check_unknown_group():
    sim, v = scene()
    assert sim.targets[v].rescued_at is not None
    assert v not in sim._known_victims(0) and not sim._assignable(0, v) and v not in sim.victim_slots[0]
    print("[1] group A (UAV 0, rescuer) drops V from candidates / known survivors")
    assert v in sim._known_victims(1) and sim._assignable(1, v) and v in sim.victim_slots[1] and sim.rescue_mask(1).any()
    assert not sim._target_invalid(1, v) and "4" not in events(sim)[1]
    print(f"[2] group B (UAV 1, disconnected) still sees V as assignable (victim_slots {sim.victim_slots[1]}), "
          f"its chase of V stays valid (no event 4)")


def check_sensed():
    sim, v = scene()
    sim.beliefs.update(sim, [set(), {V_POS}])                     # UAV 1 센서가 V 칸을 봄
    tick(sim)
    ev = events(sim)
    assert v in sim.beliefs.rescued[1] and sim._target_invalid(1, v) and "4" in ev[1] and v not in sim.victim_slots[1]
    print("[3] UAV 1 senses V's cell -> belief updated -> event 4 (rescue_invalid), V leaves its candidates")


def check_merged():
    sim, v = scene()
    connect(sim, [[0, 1]])                                        # 그룹 A 와 연결 (n-hop 병합)
    sim.beliefs.update(sim, [set(), set()])
    tick(sim)
    assert sim.comp[0] == sim.comp[1] and v in sim.beliefs.rescued[1]
    assert "4" in events(sim)[1] and v not in sim.victim_slots[1]
    print("[4] UAV 1 links with group A -> rescued set merged -> event 4")


def check_arrive_rescued():
    sim, v = scene()
    a = sim.agents[1]
    a.pos = V_POS                                                 # 모르고 도착
    cap = a.capacity
    rescued = sim._process_rescues()
    assert rescued == [] and a.capacity == cap and sim.targets[v].rescued_by == 0 and a.assigned_target == v
    vis = [sim.knowledge._sense(b, i) for i, b in enumerate(sim.agents)]    # 도착한 step 의 센싱 (자기 칸 포함)
    assert V_POS in vis[1]
    sim.beliefs.update(sim, vis)
    tick(sim)
    assert "4" in events(sim)[1]
    print(f"[5] unaware UAV 1 arrives at the rescued cell: no rescue, capacity {cap} kept; it senses the cell -> event 4")


def check_episodes(seeds=(0, 1, 2), comm_range=4):
    from env.role.simulation import RoleSimulation
    from eval_common.model_loader import combo_of_name, env_with_components
    from training.config_loader import MC_FILES, load_config
    env = load_config(MC_FILES)["env_config"]
    env = env_with_components(dict(env, events=dict(env.get("events") or {}, log_dir=None),
                                   agents=[dict(a, comm_range=comm_range) for a in env["agents"]]),
                              combo_of_name("llf_minpos"), None)
    stale = parked_max = n_ev = 0
    for seed in seeds:
        sim = RoleSimulation(env)
        sim.random_state = np.random.RandomState(seed)
        sim.reset()
        parked = [0] * sim.n_agents
        done, n_seed = False, 0
        while not done:
            done, info = sim.step()
            n_seed += info["rescued_now"]
            for i, a in enumerate(sim.agents):
                ti = a.assigned_target if a.mode is Mode.RESCUE else None
                gone = ti is not None and sim.targets[ti].rescued_at is not None and sim.targets[ti].rescued_by != i
                stale += int(gone)                                # 다른 UAV 가 구조한 생존자를 모르고 쫓는 step
                parked[i] = parked[i] + 1 if gone and a.pos == sim.targets[ti].pos else 0
                parked_max = max(parked_max, parked[i])
        assert n_seed == sum(t.rescued_at is not None for t in sim.targets), n_seed   # 한 생존자는 한 번만 구조
        n_ev += n_seed
    assert parked_max <= 1, parked_max
    print(f"[6] llf_minpos, comm_range {comm_range}, seeds {list(seeds)}: {stale} UAV-steps chasing a survivor rescued by "
          f"another (unknown yet), max consecutive steps parked on such a cell {parked_max} (<= 1), rescues {n_ev}")
    return stale


def expired_scene(b_saw_before=False):
    """A = [0, 1], B = [2] (끊김), 아는 생존자 2 + 미발견 상태로 만료된 X (아무 지도에도 없음). b_saw_before: B 가 X 를 마감 전에
    봤던 세계 (전역 discovered_at 이 찍히고 X 칸이 B 의 지도에 있음)."""
    from tests.role.test_explore import line, set_front
    sim = fresh(3, complete=True)
    place(sim, [(10, 5), (10, 20), (25, 35)])
    connect(sim, [[0, 1], [2]])
    set_front(sim, line(2, 2, 30))
    add_victim(sim, (20, 5))
    add_victim(sim, (20, 10))
    x = add_victim(sim, (20, 30), deadline=5, discovered=False)
    t = sim.targets[x]
    for i in range(3):
        sim.knowledge.known_free[i][t.pos] = False
    if b_saw_before:
        t.discovered_at = 3
        sim.knowledge.known_free[2][t.pos] = True
    t.expired_at = 5
    sim.time = 10
    tick(sim)
    return sim, x


def check_expired_undiscovered():
    sim, x = expired_scene()
    gA = sim.comp[0]
    assert not sim.targets[x].discovered and sim.group_discovered(gA) == 2 and not sim.exploration_complete(gA)
    assert sim.role_mask(0)[Mode.EXPLORE.value]
    sim.knowledge.known_free[0][sim.targets[x].pos] = True           # A 가 만료된 X 칸을 관측
    tick(sim)
    assert sim.group_discovered(gA) == 3 and sim.exploration_complete(gA) and not sim.role_mask(0)[Mode.EXPLORE.value]
    n4 = sim.ev_stats["ev4_causes"]["exploration_complete"]
    ev = events(sim)
    assert "4" in ev[0] and "4" in ev[1] and "4" not in ev[2], ev   # A 의 EXPLORE UAV 0 · 1 만 (B 는 X 를 모름)
    assert sim.ev_stats["ev4_causes"]["exploration_complete"] == n4 + 2
    assert not sim.targets[x].discovered                              # 전역 발견 (보상 · 평가) 은 그대로
    print("[7] survivor X expired undiscovered: group A 2/3 (EXPLORE allowed) -> observes X's cell -> 3/3 exploration "
          "complete, EXPLORE masked, event 4 for A's EXPLORE UAVs 0 / 1, not B (global discovered_at unchanged)")


def check_rho_local():
    out = {}
    for saw in (False, True):
        sim, x = expired_scene(b_saw_before=saw)
        before = float(sim.uav_beliefs()["team_rho"][0])
        sim.knowledge.known_free[0][sim.targets[x].pos] = True
        tick(sim)
        out[saw] = (before, float(sim.uav_beliefs()["team_rho"][0]), float(sim.uav_beliefs()["team_rho"][2]))
    assert out[False][:2] == out[True][:2], out                        # A 의 ρ: B 의 과거 관측과 무관
    assert out[False][0] > out[False][1]                              # A 가 칸을 보면 ρ 감소
    assert out[True][2] < out[False][2]                               # B 자신의 ρ 는 자기 지도대로
    print(f"[8] A's ρ independent of whether disconnected B saw X before its deadline: before / after observing "
          f"{out[False][0]:.3f} / {out[False][1]:.3f} (both worlds); B's own ρ {out[False][2]:.3f} vs {out[True][2]:.3f}")


def main():
    check_unknown_group()
    check_sensed()
    check_merged()
    check_arrive_rescued()
    check_episodes()
    check_expired_undiscovered()
    check_rho_local()
    print("test_belief_rescue: all ok")


if __name__ == "__main__":
    main()

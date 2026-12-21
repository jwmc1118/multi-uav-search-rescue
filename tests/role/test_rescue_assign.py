"""구조 할당 (rescue llf LLF 매칭 · cbba 재계획 규칙) 과 fallback 점검 — policies/rescue_assign.py, env _assign_pending, ray 불필요.

    python -m tests.role.test_rescue_assign

[1] LLF 순서: 생존자 3 명 · RESCUE UAV 3 대 — 여유 시간 σ_k = max_i (τ_k - t - d_ik) 가 가장 작은 생존자부터, 마감 안에 닿는 남은 UAV 중
    가장 가까운 UAV (동률: 용량 큰 쪽 -> 번호) 에게. 한 대 (단일 모드) 면 (여유 시간, 생존자 번호) 최소 = rule_rescue 와 같은 선택
[2] RESCUE 마스크 (rescue llf): RESCUE UAV 후보 3 대 · 생존자 2 명 -> 앞 두 대가 RESCUE 를 고르면 세 번째는 RESCUE 마스크
    (|A_g| 2 > n^res_<i 2 아님) — env role_mask 와 모델 r_mask 가 같음
[3] fallback: 마스크는 통과했지만 도달 범위가 엇갈려 (두 대 모두 u1 만 닿음) 한 대가 배정을 못 받음 -> 탐색 가능하면 EXPLORE (탐색
    1 단계 참여), 탐색 불가면 RETURN. rescue_fallback · _explore / _return, PPO 역할 표본은 RESCUE 그대로 (role_train 1, step_explicit
    — rescue llf 면 행동 task 는 쓰지 않음)
[4] CBBA 이벤트 "2": 번들 [v1, v2] 인 UAV 0 이 v1 을 구조하고 다시 RESCUE -> 번들을 전부 내려놓고 다시 입찰, 다른 RESCUE UAV
    (재결정 안 함, keeper) 도 합의에 참여해 실행 중인 첫 항목 v3 만 유지하고 나머지 (v4) 는 다시 입찰 -> UAV 0 에게 더 가까운 v4 를
    UAV 0 이 가져감
[6] LLF 에너지 조건: 가까운 UAV 의 에너지가 d + d(생존자, depot) 보다 작으면 그 UAV 는 후보가 아니고 (σ · 배정에서 빠짐) 다른 UAV 에게
[5] CBBA 번들 해제: 같은 장면에서 UAV 0 이 EXPLORE 를 고르면 풀린 v2 가 같은 step 에 다른 RESCUE UAV 의 번들 뒤에 붙음 (첫 항목 유지,
    cbba_release 1)
"""
import numpy as np

from env.core.modes import Mode
from policies import rescue_assign as ra
from policies.role_rules import RuleDecider, rule_rescue
from tests.role.test_events_targeted import add_victim, fresh
from tests.role.test_explore import connect, line, place, set_front, tick

E, R, D = Mode.EXPLORE.value, Mode.RESCUE.value, Mode.RETURN.value
LLFM = {"role": "learn", "rescue": "llf", "explore": "minpos"}
CBBAU = {"role": "learn", "rescue": "cbba", "explore": "utility"}


def decide(sim, roles, events):
    """events = {UAV: 원인}, roles = {UAV: 역할} (마스크가 막으면 EXPLORE -> RETURN). 반환 (role_valid, 결정 시 역할 마스크)."""
    g = RuleDecider()
    sim.events = [{events[i]} if i in events else set() for i in range(sim.n_agents)]
    sim._set_decide_order()
    sim.mask_violation_step = 0
    masks = {}

    def role_fn(i, m):
        masks[i] = m.copy()
        for r in (roles.get(i, E), E, D):
            if m[r]:
                return r
    rv, sv, _, viol = sim._decide(role_fn, lambda i, m: g.rescue(sim, i, m), lambda i, m: g.explore(sim, i, m),
                                  lambda i, m: g.explore_sub(sim, i, m))
    assert viol == 0
    return rv, masks


def check_llf_order():
    sim = fresh(3, components=LLFM)
    place(sim, [(10, 10), (10, 20), (10, 30)])
    connect(sim, [[0, 1, 2]])
    set_front(sim, line(28, 5, 30))
    u = add_victim(sim, (10, 14), deadline=40)          # d 4 / 6 / 16 -> σ 40 - 1 - 4 = 35
    w = add_victim(sim, (10, 22), deadline=20)          # d 12 / 2 / 8 -> σ 20 - 1 - 2 = 17 (가장 급함)
    x = add_victim(sim, (10, 33), deadline=200)         # d 23 / 13 / 3 -> σ 196
    tick(sim)
    decide(sim, {0: R, 1: R, 2: R}, {0: "periodic", 1: "periodic", 2: "periodic"})
    got = [a.assigned_target for a in sim.agents]
    assert got == [u, w, x], got                         # w (급함) -> 가장 가까운 UAV 1, 그다음 u -> UAV 0, x -> UAV 2
    # 단일 모드 (한 대) = (여유 시간, 생존자 번호) 최소 = rule_rescue
    sim1 = fresh(1, components=LLFM)
    place(sim1, [(10, 10)])
    set_front(sim1, line(28, 5, 30))
    vs = [add_victim(sim1, p, deadline=dl) for p, dl in (((10, 14), 30), ((10, 6), 26), ((14, 10), 40))]   # slack 25, 21, 35
    tick(sim1)
    sim1.events = [{"3"}]
    sim1._set_decide_order()
    V = ra.view(sim1.rl_observation())
    slot = ra.llf(V, [0])[0]
    assert sim1.victim_slots[0][slot] == sim1.victim_slots[0][rule_rescue(sim1, 0, sim1.rescue_mask(0))] == vs[1]
    print(f"[1] LLF: least-slack w -> nearest UAV 1, then u -> UAV 0, x -> UAV 2 ({got}); single UAV -> least slack T{vs[1]} "
          f"(= rule_rescue)")


def two_victim_scene(front=True):
    sim = fresh(3, components=LLFM)
    place(sim, [(10, 10), (10, 12), (10, 30)])
    connect(sim, [[0, 1, 2]])
    set_front(sim, line(28, 5, 30) if front else np.zeros_like(sim.knowledge.frontier[0]))
    u1 = add_victim(sim, (10, 15), deadline=40)          # UAV 0 d 5 · 1 d 3 · 2 d 15 — 모두 닿음
    u2 = add_victim(sim, (10, 33), deadline=8)           # UAV 2 만 닿음 (d 3, UAV 0 / 1 은 d 23 / 21 > 7)
    tick(sim)
    return sim, u1, u2


def check_mask():
    sim, u1, u2 = two_victim_scene()
    _, masks = decide(sim, {0: R, 1: R, 2: R}, {0: "periodic", 1: "periodic", 2: "periodic"})
    assert sim.avail_g[0] == 2 and masks[0][R] and masks[1][R] and not masks[2][R], (sim.avail_g, masks)
    assert sim.agents[2].mode is not Mode.RESCUE
    # 모델 마스크도 같음 (UAV 0, 1 RESCUE 재생 -> UAV 2 RESCUE logit 막힘)
    import torch
    from models.role.net import MASK_VALUE, stack_role_obs
    from tests.role.test_cbba import _model, as_torch
    sim2, _, _ = two_victim_scene()
    sim2.events = [{"periodic"}] * 3
    sim2._set_decide_order()
    ob = sim2.rl_observation()
    with torch.no_grad():
        out = _model(sim2).net(stack_role_obs(as_torch(ob)), taken={"role": torch.tensor([[R, R, R]]),
                                                                    "task": torch.zeros(1, 3, dtype=torch.long)})
    lg = out["logits"]["role"][0]
    assert float(lg[2, R]) == MASK_VALUE and float(lg[1, R]) > MASK_VALUE
    print(f"[2] RESCUE mask (rescue llf): |A_g| 2 -> UAV 0, 1 RESCUE, UAV 2 RESCUE masked (env role_mask = model logit "
          f"{MASK_VALUE:.0e})")


def check_fallback():
    out = {}
    for front in (True, False):
        sim, u1, u2 = two_victim_scene(front)
        rv, masks = decide(sim, {0: R, 1: R, 2: E}, {0: "periodic", 1: "periodic", 2: "periodic"})
        assert masks[0][R] and masks[1][R]                                  # 마스크 통과 (|A_g| 2 > 0, 1)
        assert sim.agents[1].assigned_target == u1, [a.assigned_target for a in sim.agents]   # u1 은 더 가까운 UAV 1
        st = sim.ev_stats
        a0 = sim.agents[0]
        if front:
            assert a0.mode is Mode.EXPLORE and a0.blob is not None and ("s1", 0) in sim.decision_seq
            assert (st["rescue_fallback"], st["rescue_fallback_explore"], st["rescue_fallback_return"]) == (1, 1, 0)
        else:
            assert a0.mode is Mode.RETURN and (st["rescue_fallback"], st["rescue_fallback_return"]) == (1, 1)
        out[front] = a0.mode.name
    # PPO 역할 표본 = 네트워크가 고른 RESCUE (step_explicit, 모델 행동 그대로 — 구조 할당은 env, task 는 쓰지 않음)
    sim, u1, u2 = two_victim_scene()
    sim.events = [{"periodic"}] * 3
    sim._set_decide_order()
    done, info = sim.step_explicit({"role": np.array([R, R, E]), "task": np.zeros(3, int)})
    assert sim.last_ctx.chosen_target[1] == u1
    assert info["role_train"][0] == 1.0 and sim.last_ctx.chosen_mode[0] is Mode.EXPLORE
    print(f"[3] fallback: both UAV 0 / 1 reach only u1 -> u1 to nearer UAV 1, UAV 0 unassigned -> {out[True]} (frontier "
          f"left, joins stage 1) / {out[False]} (no frontier); role sample stays RESCUE (role_train 1, step_explicit)")


def cbba_scene():
    sim = fresh(2, components=CBBAU)
    place(sim, [(10, 10), (20, 28)])
    connect(sim, [[0, 1]])
    set_front(sim, line(28, 5, 30))
    v1 = add_victim(sim, (10, 10), deadline=300)          # UAV 0 이 지금 구조 (이벤트 "2")
    v2 = add_victim(sim, (10, 20), deadline=300)          # UAV 0 번들 둘째 (d 10)
    v3 = add_victim(sim, (20, 30), deadline=300)          # UAV 1 실행 중
    v4 = add_victim(sim, (10, 13), deadline=300)          # UAV 1 번들 둘째 — UAV 0 에게 더 가까움 (d 3)
    tick(sim)
    sim._assign_rescue(0, v1)
    sim._assign_rescue(1, v3)
    sim.bundle[0], sim.bundle[1] = [v1, v2], [v3, v4]
    sim.targets[v1].rescued_at = sim.time                 # v1 구조 완료 — UAV 0 이 구조, 같은 그룹 UAV 1 도 병합으로 앎 (belief)
    for j in (0, 1):
        sim.beliefs.rescued[j].add(v1)
    sim.agents[0].assigned_target = None
    sim.agents[0].capacity = 2
    tick(sim)
    return sim, v1, v2, v3, v4


def check_cbba_e2():
    sim, v1, v2, v3, v4 = cbba_scene()
    decide(sim, {0: R}, {0: "2"})
    assert sim.agents[0].mode is Mode.RESCUE and v4 in sim.bundle[0] and v2 in sim.bundle[0], (sim.agents[0].mode, sim.bundle)
    assert sim.agents[1].assigned_target == v3 and sim.bundle[1] == [v3], sim.bundle
    assert sim.ev_stats["cbba_release"] == 0
    print(f"[4] CBBA event 2: UAV 0 bundle [T{v1}, T{v2}] rescued T{v1} -> drops the bundle and re-bids, keeper UAV 1 joins "
          f"(keeps executing T{v3}, re-bids T{v4}) -> UAV 0 {sim.bundle[0]} takes the nearer T{v4}; UAV 1 {sim.bundle[1]}")


def check_cbba_release():
    sim, v1, v2, v3, v4 = cbba_scene()
    decide(sim, {0: E}, {0: "2"})
    assert sim.agents[0].mode is Mode.EXPLORE and sim.bundle[0] == []
    assert sim.bundle[1][0] == v3 and v2 in sim.bundle[1] and sim.ev_stats["cbba_release"] == 1, sim.bundle
    print(f"[5] CBBA release: UAV 0 picks EXPLORE -> freed T{v2} joins UAV 1's bundle in the same step {sim.bundle[1]} "
          f"(first item T{v3} kept, cbba_release 1)")


def check_llf_energy():
    """LLF 에너지 조건: 생존자 u 에 UAV 0 이 더 가깝지만 에너지가 d(p_0, u) + d(u, depot) 보다 작다 -> ε^0(u) = 0 이라 0 의
    후보 (victim_slots) 에 없고 σ_u 의 min 과 배정은 UAV 1 만 본다 -> u 는 UAV 1, UAV 0 은 배정 없음 (EXPLORE / RETURN)."""
    sim = fresh(2, components=LLFM)
    dr, dc = sim.depot
    place(sim, [(dr, dc + 10), (dr, dc + 3)])
    connect(sim, [[0, 1]])
    set_front(sim, line(dr + 8, dc - 5, dc + 5))
    u = add_victim(sim, (dr, dc + 14), deadline=200)              # d 4 (UAV 0) / 11 (UAV 1), depot 거리 14
    sim.agents[0].energy = 4 + 14 - 1                              # e < d + d_dep
    tick(sim)
    assert u not in sim.victim_slots[0] and u in sim.victim_slots[1], sim.victim_slots
    decide(sim, {0: R, 1: R}, {0: "periodic", 1: "periodic"})
    assert sim.agents[1].assigned_target == u and sim.agents[0].assigned_target is None, \
        [a.assigned_target for a in sim.agents]
    sim2 = fresh(2, components=LLFM)                                # 에너지가 충분하면 가까운 UAV 0
    place(sim2, [(dr, dc + 10), (dr, dc + 3)])
    connect(sim2, [[0, 1]])
    set_front(sim2, line(dr + 8, dc - 5, dc + 5))
    u2 = add_victim(sim2, (dr, dc + 14), deadline=200)
    tick(sim2)
    decide(sim2, {0: R, 1: R}, {0: "periodic", 1: "periodic"})
    assert sim2.agents[0].assigned_target == u2
    print(f"[6] LLF energy: UAV 0 nearer (d 4) but e 17 < d + d_dep 18 -> not a candidate, T{u} to UAV 1 (d 11); "
          f"with enough energy -> UAV 0")


if __name__ == "__main__":
    check_llf_energy()
    check_llf_order()
    check_mask()
    check_fallback()
    check_cbba_e2()
    check_cbba_release()
    print("test_rescue_assign: all ok")

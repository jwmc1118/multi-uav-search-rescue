"""규칙 role (role llf / cbba — 할당기가 역할까지 정하는 조합) 점검.

    python -m tests.role.test_rule_role

[1] 이름: cbba_utility · llf_minpos · cbba_learn 통과, cbba_cbba_utility · cbba_learn_utility · cbba_utility_nomem 은 조합이 아님
    (None), check_modes 는 role llf / cbba 인데 rescue 가 다르면 ValueError
[2] cbba_utility · llf_minpos 를 seed 몇 개 끝까지 (모델 없이, sim.step()) — 재결정 이벤트마다:
      용량 0 인 재결정 UAV = RETURN, 용량 > 0 인 재결정 UAV 는 전부 구조 할당에 참여 (_res_pending — 역할 네트워크 · 마스크 없음),
      배정받은 UAV 만 RESCUE (목표 = 배정 생존자), 나머지는 EXPLORE (탐색 가능) / RETURN (탐색 불가), 용량 > 0 인데 RETURN 은
      탐색 불가일 때만. role 표본 (role_valid) 0, rescue_fallback 0 · rule_unassigned (_explore + _return) 집계
[3] CBBA 재할당 규칙이 role cbba 에서도 learn_cbba 와 같음: 같은 장면에서 cbba_assign 입력의 고정 앞부분 (fixed) —
      주기 · "1" · "3" · "4" = 직전 번들의 첫 항목 유지, "2" (구조 완료) = 번들 전부 내려놓기 (고정 없음), 재결정하지 않는 RESCUE
      UAV (keeper) 는 실행 중인 첫 항목 고정 · 다른 UAV 번들 유지. env 의 실제 합의 입력을 가로채 learn_cbba_utility 와 비교
"""
import numpy as np

from env.core.modes import Mode


def _env(combo, seed):
    from env.role.simulation import RoleSimulation
    from eval_common.model_loader import combo_of_name, env_with_components
    from training.config_loader import MC_FILES, load_config
    env = load_config(MC_FILES)["env_config"]
    env = env_with_components(dict(env, events=dict(env.get("events") or {}, log_dir=None)), combo_of_name(combo), None)
    sim = RoleSimulation(env)
    sim.random_state = np.random.RandomState(seed)
    sim.reset()
    return sim


def check_names():
    from eval_common.model_loader import check_modes, combo_name, combo_of_name, needs_model
    for n in ("cbba_utility", "llf_minpos", "cbba_learn", "llf_learn_nomem"):
        m = combo_of_name(n)
        assert m is not None and m["rescue"] == m["role"] and combo_name(m, "_nomem" not in n) == n, (n, m)
    for n in ("cbba_cbba_utility", "cbba_learn_utility", "llf_llf_minpos", "cbba_utility_nomem", "alloc_utility"):
        assert combo_of_name(n) is None, n
    assert not needs_model(combo_of_name("cbba_minpos")) and needs_model(combo_of_name("cbba_learn"))
    try:
        check_modes({"role": "cbba", "rescue": "llf", "explore": "utility"})
        raise AssertionError("role cbba + rescue llf 가 통과함")
    except ValueError:
        pass
    print("[1] names: cbba_utility / llf_minpos / cbba_learn ok; cbba_cbba_utility, cbba_learn_utility -> not a combo")


def check_flow(combo, seeds=(0, 1, 2)):
    tot = {"events": 0, "cap0_return": 0, "pending": 0, "rescue": 0, "explore": 0, "return": 0}
    for seed in seeds:
        sim = _env(combo, seed)
        orig = sim._assign_pending
        seen = {}

        def spy(*a, **k):                                    # [2] 직전: 역할 단계가 넣은 RESCUE 후보
            seen["pending"] = sorted(i for P in sim._res_pending.values() for i in P)
            return orig(*a, **k)
        sim._assign_pending = spy
        decide = sim._decide

        def after(*a, **k):                                  # 결정 직후 (이동 · 구조 전) 상태
            out = decide(*a, **k)
            seen["after"] = [(b.mode, b.assigned_target, sim._explore_allowed(i)) for i, b in enumerate(sim.agents)]
            return out
        sim._decide = after
        done = False
        while not done:
            deciding = [i for i in range(sim.n_agents) if sim.kind[i] is not None and sim.agents[i].alive]
            cap = {i: sim.agents[i].capacity for i in deciding}
            seen.clear()
            done, info = sim.step()
            assert sum(info["role_valid"]) == 0, "규칙 role 인데 role 표본이 있음"
            if not deciding:
                continue
            tot["events"] += 1
            pend = seen.get("pending", [])
            want = sorted(i for i in deciding if cap[i] > 0)
            assert pend == want, (combo, seed, sim.time, pend, want)        # 용량 > 0 은 전부 할당 참여
            tot["pending"] += len(pend)
            for i in deciding:
                mode, tgt, can_explore = seen["after"][i]
                if cap[i] == 0:
                    assert mode is Mode.RETURN, (combo, seed, i)
                    tot["cap0_return"] += 1
                    continue
                if mode is Mode.RESCUE:
                    assert tgt is not None, (combo, seed, i)                 # 배정받은 UAV 만 RESCUE
                    tot["rescue"] += 1
                elif mode is Mode.EXPLORE:
                    tot["explore"] += 1
                else:
                    assert mode is Mode.RETURN and not can_explore, (combo, seed, i)   # 탐색 불가일 때만
                    tot["return"] += 1
        st = sim.ev_stats
        assert st["rescue_fallback"] == 0 and st["rule_unassigned"] == st["rule_unassigned_explore"] + st["rule_unassigned_return"]
    assert tot["rescue"] > 0 and tot["explore"] > 0, tot
    assert tot["pending"] == tot["rescue"] + tot["explore"] + tot["return"], tot
    print(f"[2] {combo}: {tot['events']} decision steps, cap>0 deciders {tot['pending']} all in assignment -> rescue "
          f"{tot['rescue']} / explore {tot['explore']} / return {tot['return']} (no explore left), cap 0 -> return "
          f"{tot['cap0_return']}")


def check_cbba_rules(seeds=range(6), steps=250):
    """learn_cbba_utility (모델 없이 — 역할 = rule_role) 와 cbba_utility 각각에서 env 가 cbba 에 넘긴 fixed (고정 앞부분) 가 같은
    규칙인지: 재결정 UAV — 이벤트 "2" 면 [], 아니면 직전 번들 (자기 슬롯 · 마감 가능) 의 첫 항목까지, keeper — 실행 중인 목표."""
    import policies.cbba as cb
    from policies import rescue_assign as ra
    counts = {}
    for combo in ("learn_cbba_utility", "cbba_utility"):
        n = {"e2_drop": 0, "keep_first": 0, "keeper": 0}
        for seed in seeds:
            sim = _env(combo, seed)
            ctx = {}
            orig = cb.cbba

            def spy(agents, fixed, cap, cand, d0, dpair, deadline, t, lam, max_rounds):
                ctx.setdefault("calls", []).append((list(agents), {i: list(f) for i, f in fixed.items()}))
                return orig(agents, fixed, cap, cand, d0, dpair, deadline, t, lam, max_rounds)
            cb.cbba = spy
            try:
                for _ in range(steps):
                    deciding = {i for i in range(sim.n_agents) if sim.kind[i] is not None and sim.agents[i].alive}
                    ev2 = {i for i in deciding if "2" in sim.events[i]}
                    bundle = [list(b) for b in sim.bundle]
                    target = [a.assigned_target if a.mode is Mode.RESCUE else None for a in sim.agents]
                    capn = [a.capacity for a in sim.agents]
                    V = ra.view(sim.rl_observation()) if deciding else None
                    ctx["calls"] = []
                    done, _ = sim.step()
                    for agents, fixed in ctx["calls"][:1]:            # 첫 합의 = 이번 이벤트의 cbba_assign
                        if not (set(agents) & deciding):
                            continue
                        for i in agents:
                            if i not in deciding:                       # keeper: 실행 중인 첫 항목 고정
                                assert fixed[i] == [target[i]][:capn[i]], (combo, seed, i, fixed[i], target[i])
                                n["keeper"] += 1
                            elif i in ev2:                              # 이벤트 "2": 번들 전부 내려놓기
                                assert fixed[i] == [], (combo, seed, i, fixed[i])
                                n["e2_drop"] += 1
                            else:                                       # 주기 · 1 · 3 · 4: 직전 번들의 첫 항목 (가능하면)
                                slots = ra.slots_of(V, i)
                                assert len(fixed[i]) <= 1 and (not fixed[i] or fixed[i][0] in bundle[i] and fixed[i][0] in slots), \
                                    (combo, seed, i, fixed[i], bundle[i])
                                if bundle[i] and bundle[i][0] in slots and fixed[i]:
                                    assert fixed[i] == [bundle[i][0]] or fixed[i][0] in bundle[i], (combo, seed, i)
                                    n["keep_first"] += 1
                    if done:
                        break
            finally:
                cb.cbba = orig
        counts[combo] = n
        assert n["e2_drop"] > 0 and n["keep_first"] > 0, (combo, n)
    print(f"[3] CBBA reassignment rules (event 2 drops whole bundle, others keep the first item, keepers fixed): {counts}")


def main():
    check_names()
    check_flow("cbba_utility")
    check_flow("llf_minpos")
    check_cbba_rules()
    print("test_rule_role: all ok")


if __name__ == "__main__":
    main()

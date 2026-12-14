"""결정 시간 단계 측정 (env/role/stage_timer.py) · 모델 없는 조합의 경량 경로 점검. CPU 만, ray 불필요.

    python -m tests.role.test_stage_timer

[1] StageTimer: 배타 시간 (안쪽 구간은 바깥에서 뺌), skip 은 어느 단계에도 안 들어감, 창 밖 구간은 아무것도 안 함
[2] 모델 없는 조합 (cbba_utility · llf_minpos): rl_observation 을 한 번도 부르지 않고 t_obs_gnn = t_infer = 0, 결정 시점 할당 입력
    (assign_view) = 관측의 같은 값 (policies/rescue_assign.py view(rl_observation())) — 매 이벤트
[3] 이벤트마다 단계 합 (decision_ms) = 창 시간 - skip (1 % 이내), 창 시간 = 따로 잰 act + _decide 시간 (에피소드 합 1 % 이내)
[4] learn 조합 (learn_cbba_utility, best_model 에 있으면): 관측을 만들고 t_obs_gnn · t_infer > 0, [3] 같은 점검
"""
import glob
import os
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _timer_unit():
    from env.role.stage_timer import StageTimer
    tm = StageTimer()
    with tm.section("dist"):                                  # 창 밖: 무시
        time.sleep(0.002)
    assert tm.window == 0 and sum(tm.acc.values()) == 0
    with tm.window_("belief"):
        time.sleep(0.002)
        with tm.section("dist"):
            time.sleep(0.003)
            with tm.section("skip"):
                time.sleep(0.002)
        with tm.section("explore"):
            time.sleep(0.001)
    c = tm.cut()
    assert abs(sum(c[k] for k in ("belief", "dist", "explore")) - (c["_window"] - c["_skip"])) < 1e-9, c
    assert c["dist"] < 0.0045 and c["_skip"] >= 0.002 and c["belief"] >= 0.002, c
    assert tm.cut()["_window"] == 0.0
    print("[1] StageTimer: exclusive sections, skip excluded, no-op outside windows")


def _run(sim, policy, seed, check_view=False):
    """한 에피소드 — act / _decide 를 따로 재고 (인스턴스 래퍼) 이벤트 행과 비교."""
    from env.role.stage_timer import STAGES
    from eval_common.episode import run_episode_detailed
    from policies import rescue_assign as ra
    calls = {"obs": 0, "act": 0.0, "decide": 0.0, "view_checked": 0}
    obs_fn = sim.rl_observation

    def obs(*a, **k):
        calls["obs"] += 1
        return obs_fn(*a, **k)
    sim.rl_observation = obs
    dec_fn = sim._decide

    def decide(*a, **k):
        if check_view and any(x is not None for x in sim.kind):     # 결정 시점 할당 입력 = 관측의 값 (관측은 세지 않음)
            V, W = sim.assign_view(), ra.view(obs_fn())
            for key in V:
                assert np.array_equal(np.asarray(V[key], float), np.asarray(W[key], float)), key
            calls["view_checked"] += 1
        t0 = time.perf_counter()
        try:
            return dec_fn(*a, **k)
        finally:
            calls["decide"] += time.perf_counter() - t0
    sim._decide = decide
    act_fn = getattr(policy, "act", None)
    if act_fn is not None:
        def act(s):
            t0 = time.perf_counter()
            try:
                return act_fn(s)
            finally:
                calls["act"] += time.perf_counter() - t0
        policy.act = act
    ev = []
    try:
        m, _, _ = run_episode_detailed(sim, policy, seed, timeseries=False, event_log=ev)
    finally:
        del sim.rl_observation, sim._decide
        if act_fn is not None:
            del policy.act
    for r in ev:
        tot = sum(r[f"t_{k}_ms"] for k in STAGES)
        assert abs(tot - r["decision_ms"]) < 1e-9 and abs(tot - r["wall_ms"]) <= 0.01 * r["wall_ms"] + 1e-6, r
    assert abs(sum(r["decision_ms"] for r in ev) / len(ev) - m["decision_ms"]) < 1e-6
    return m, ev, calls


def _windows(sim, policy, seed):
    """창 (act + _decide) 합 vs 따로 잰 act + _decide 합 — tm_dec 를 step 마다 모은다 (이벤트 아닌 step 포함)."""
    sim.random_state = np.random.RandomState(seed)
    sim.reset()
    policy.seed(seed)
    win = ind = 0.0
    dec_fn = sim._decide
    act_fn = getattr(policy, "act", None)
    acc = [0.0]

    def decide(*a, **k):
        t0 = time.perf_counter()
        try:
            return dec_fn(*a, **k)
        finally:
            acc[0] += time.perf_counter() - t0
    sim._decide = decide
    if act_fn is not None:
        def act(s):
            t0 = time.perf_counter()
            try:
                return act_fn(s)
            finally:
                acc[0] += time.perf_counter() - t0
        policy.act = act
    done = False
    try:
        while not done:
            acc[0] = 0.0
            done, _ = policy.step(sim)
            win += sim.tm_dec["_window"]
            ind += acc[0]
    finally:
        del sim._decide
        if act_fn is not None:
            del policy.act
    assert abs(win - ind) <= 0.01 * ind, (win, ind)
    return win, ind


def main():
    import torch
    torch.set_num_threads(1)
    from env.role.simulation import RoleSimulation
    from eval_common.light_policy import LightPolicy, RulePolicy
    from training.config_loader import MC_FILES, load_config
    _timer_unit()
    base = load_config(MC_FILES)["env_config"]
    free = ("rows", "cols", "max_targets", "max_episode_len", "s_max")
    for combo in ("cbba_utility", "llf_minpos"):
        pol = RulePolicy(combo)
        sim = RoleSimulation(pol.prepare(base, free))
        sim.set_components(pol.components)
        m, ev, calls = _run(sim, pol, 0, check_view=True)
        assert calls["obs"] == 0, f"{combo}: rl_observation {calls['obs']} 회"
        assert all(r["t_obs_gnn_ms"] == 0 and r["t_infer_ms"] == 0 for r in ev), combo
        assert calls["view_checked"] == len(ev) and all(r["t_assign_ms"] > 0 for r in ev), combo
        w, i = _windows(sim, pol, 1)
        print(f"[2][3] {combo}: no rl_observation, assign_view == view(rl_observation()) on {calls['view_checked']} events; "
              f"decision {m['decision_ms']:.2f} ms/event; windows {1000 * w:.1f} ms vs measured act + _decide {1000 * i:.1f} ms")
    from eval_common.model_loader import IncompatibleModel
    pol = None
    for p in sorted(glob.glob(os.path.join(ROOT, "marl_models", "best_model", "learn_cbba_utility", "model_v*"))):
        try:
            pol = LightPolicy(p)
            break
        except IncompatibleModel:                         # 메모리 노드 모델 · 예전 구조 — 지금 코드로 로드 불가
            continue
    if pol is None:
        print("[4] skipped (no loadable learn_cbba_utility model)")
    else:
        sim = RoleSimulation(pol.prepare(base, free))
        sim.set_components(pol.components)
        m, ev, calls = _run(sim, pol, 0)
        assert calls["obs"] >= len(ev) and m["t_obs_gnn_ms"] > 0 and m["t_infer_ms"] > 0, (calls, m)
        w, i = _windows(sim, pol, 1)
        print(f"[4] learn_cbba_utility: obs {calls['obs']} calls, decision {m['decision_ms']:.2f} ms/event "
              f"(obs_gnn {m['t_obs_gnn_ms']:.2f}, infer {m['t_infer_ms']:.2f}); windows {1000 * w:.1f} ms vs measured "
              f"{1000 * i:.1f} ms")
    print("test_stage_timer: all ok")


if __name__ == "__main__":
    main()

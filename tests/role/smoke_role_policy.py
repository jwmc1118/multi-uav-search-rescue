"""계층 구조 학습 경로 점검 (ray 클러스터 없이 RolePPOTorchPolicy 를 직접 만든다).

    python -m tests.role.smoke_role_policy

1) 9 조합 learn_<rescue>_<explore> (rescue learn | llf | cbba, explore learn | utility | minpos — env_config.components, learn
   구성요소는 무작위 초기화) + 규칙 role 의 학습 조합 llf_learn · cbba_learn (explore 네트워크만) x (rollout -> 네트워크별 SMDP GAE ->
   learn_on_batch 2 회): NaN 없음, 네트워크별 stats 키, learn 이 아닌 네트워크는 마스크 0 이고 파라미터 (actor · critic) 가 그대로,
   learn 네트워크의 파라미터는 바뀜
2) 학습 재생: SampleBatch.ACTIONS 로 순차 디코딩을 재생한 logits = rollout logits (결정한 head / 에이전트에서) — 순서 (id) 는 관측만으로,
   rescue llf / cbba 의 할당 · fallback 은 행동 task 로 재현된다
   + explore learn 조합: 모델이 계산한 explore 1 단계 참여 (s1, fallback 포함) = env 의 1 단계 (explore_valid_s1), rescue learn 조합:
   모델의 RESCUE 할당 = env 의 RESCUE 결정, 마스크 위반 0
3) 모델 파라미터가 N 과 무관 (N=4 / N=5 state_dict shape 동일), N=4 가중치를 N=5 모델에 실어 한 에피소드 실행
4) 네트워크별 파라미터 수
"""
import copy

import numpy as np
import torch
from ray.rllib.agents.ppo.ppo import DEFAULT_CONFIG
from ray.rllib.models import ModelCatalog
from ray.rllib.policy.sample_batch import SampleBatch

from env.core.modes import Mode
from env.role.gym_env import RoleEnv
from training.catalog import register_all
from training.role.ppo import RolePPOTorchPolicy
from training.config_loader import load_config
from eval_common.model_loader import PREFIXES, combo_name

STEPS = 120
COMBOS = [("learn", r, e) for r in ("learn", "llf", "cbba") for e in ("learn", "utility", "minpos")] + \
    [("llf", "llf", "learn"), ("cbba", "cbba", "learn")]                         # (role, rescue, explore) — 학습할 네트워크가 있는 조합
KINDS = ("role", "rescue", "explore")                                             # 네트워크 (stats · 결정 수)
HEAD_KEYS = [f"{s}_{k}" for k in KINDS
             for s in ("entropy", "n_decisions", "vf_explained_var", "vf_loss", "value_target_mean", "value_target_std",
                       "value_norm_mean", "policy_loss", "kl", "approx_kl", "clip_frac")]
ACT_ORDER = ("role", "task")


def base_config(n_agents=None, mode=None):
    """mode = (role, rescue, explore) — env_config.components 와 모델 custom_model_config 에 같이 넣는다."""
    y = load_config()
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    for k, v in y.items():
        if k == "model":
            cfg["model"].update(copy.deepcopy(v))
        elif k != "env":
            cfg[k] = copy.deepcopy(v)
    cfg.update(num_workers=0, num_gpus=0, train_batch_size=STEPS, sgd_minibatch_size=60, num_sgd_iter=1)
    if n_agents:
        cfg["env_config"]["agents"] = [dict(cfg["env_config"]["agents"][0]) for _ in range(n_agents)]
    if mode:
        comp = dict(zip(("role", "rescue", "explore"), mode))
        cfg["env_config"]["components"] = comp
        cmc = cfg["model"].setdefault("custom_model_config", {})
        cmc["components"] = comp
    return cfg


def make(cfg):
    env = RoleEnv(cfg["env_config"])
    prep = ModelCatalog.get_preprocessor_for_space(env.observation_space)
    return env, prep, RolePPOTorchPolicy(prep.observation_space, env.action_space, cfg)


def collect(env, prep, policy, seed=0):
    env.seed(seed)
    obs = env.reset()
    rows = {k: [] for k in ("obs", "new_obs", "actions", "rewards", "dones", "infos", "logits")}
    extras = []
    mism = {"s1": 0, "steps": 0, "s1_n": 0, "res": 0, "res_n": 0}
    for t in range(STEPS):
        ob = prep.transform(obs)
        actions, _, extra = policy.compute_actions(ob[None], explore=True)
        act = {k: [int(np.asarray(a)[0]) for a in v] for k, v in actions.items()}
        st = policy.model.last_out["stage"]
        s1_m = st["s1"][0].cpu().numpy()
        res_m = st["rescue"][0].cpu().numpy()
        nobs, r, done, info = env.step(act)
        mode = env.sim.head_mode
        assert info["mask_violations"] == 0, (t, info["mask_violations"])
        mism["steps"] += 1
        if mode["explore"] == "learn":                               # 1 단계 참여 (fallback 포함) = env
            mism["s1"] += int(np.any(s1_m != (np.asarray(info["explore_valid_s1"]) > 0)))
            mism["s1_n"] += int(np.sum(info["explore_valid_s1"]))
        if mode["rescue"] == "learn":                                # RESCUE 할당 (rescue 네트워크) = env 의 RESCUE 결정
            ctx = env.sim.last_ctx
            env_res = (np.asarray(info["role_valid"]) > 0) & np.array([m is Mode.RESCUE for m in ctx.chosen_mode])
            mism["res"] += int(np.any(res_m != env_res))
            mism["res_n"] += int(np.sum(env_res))
        rows["obs"].append(ob); rows["new_obs"].append(prep.transform(nobs))
        rows["actions"].append(np.concatenate([np.asarray(act[k], np.float32) for k in ACT_ORDER]))
        rows["rewards"].append(r); rows["dones"].append(done); rows["infos"].append(info)
        extras.append({k: np.asarray(v)[0] for k, v in extra.items()})
        obs = env.reset() if done else nobs
    rows["dones"][-1] = False
    batch = SampleBatch({
        SampleBatch.OBS: np.array(rows["obs"], np.float32), SampleBatch.NEXT_OBS: np.array(rows["new_obs"], np.float32),
        SampleBatch.ACTIONS: np.array(rows["actions"], np.float32), SampleBatch.REWARDS: np.array(rows["rewards"], np.float32),
        SampleBatch.DONES: np.array(rows["dones"]), SampleBatch.INFOS: np.array(rows["infos"], dtype=object),
        SampleBatch.EPS_ID: np.zeros(STEPS, np.int64), SampleBatch.AGENT_INDEX: np.zeros(STEPS, np.int64),
        **{k: np.stack([e[k] for e in extras]) for k in extras[0]},
    })
    collect.mismatch = mism
    return policy.postprocess_trajectory(batch)


def check_replay(policy, batch):
    """학습 forward (ACTIONS 로 재생) 의 logits 가 rollout 때 저장된 logits 와 같은지 (결정한 헤드 · 에이전트에서)."""
    m = policy.model
    N, T, K = m.n_agents, m.max_targets, m.k_max
    t = policy._lazy_tensor_dict(batch.copy())
    with torch.no_grad():
        lg, _ = m.from_batch(t, is_training=True)
    lg = lg.cpu().numpy()
    prev = np.asarray(batch[SampleBatch.ACTION_DIST_INPUTS])
    o = [0, N * 3, N * 3 + N * (T + K)]
    seg = {"role": (o[0], o[1], 3), "task": (o[1], o[2], T + K)}
    worst = 0.0
    for h, (a, b, w) in seg.items():
        mask = (np.asarray(batch["role_train_mask"]) > 0) if h == "role" else \
            (np.asarray(batch["rescue_train_mask"]) > 0) | (np.asarray(batch["explore_train_mask"]) > 0)
        x, y = lg[:, a:b].reshape(-1, N, w), prev[:, a:b].reshape(-1, N, w)
        if mask.any():
            worst = max(worst, float(np.abs(x[mask] - y[mask]).max()))
    assert worst < 1e-3, f"재생 logits 불일치 {worst}"
    return worst


def check_combos():
    for mode in COMBOS:
        torch.manual_seed(0)
        env, prep, policy = make(base_config(mode=mode))
        batch = collect(env, prep, policy)
        for h in KINDS:
            for k in (f"advantages_{h}" if h != "role" else "advantages", f"{h}_train_mask"):
                assert np.isfinite(batch[k]).all(), (mode, k)
        dec = {h: int(np.sum(batch[f"{h}_train_mask"])) for h in KINDS}
        pm = dict(zip(KINDS, mode))
        before = {k: v.detach().clone() for k, v in policy.model.state_dict().items()}
        name = combo_name(pm)
        for h in KINDS:
            if pm[h] != "learn":
                assert dec[h] == 0 and np.sum(batch[f"{h}_value_mask"]) == 0, (mode, h)
        err = check_replay(policy, batch)
        st = env.sim.ev_stats
        extra = (f"  cbba calls {st['cbba_calls']}" if pm["rescue"] == "cbba" else "") + \
            (f"  fallback {st['rescue_fallback']} (explore {st['rescue_fallback_explore']} / return "
             f"{st['rescue_fallback_return']})" if pm["rescue"] != "learn" and pm["role"] == "learn" else "") + \
            (f"  rule_unassigned {st['rule_unassigned']} (explore {st['rule_unassigned_explore']} / return "
             f"{st['rule_unassigned_return']})" if pm["role"] != "learn" else "")
        for _ in range(2):
            st = policy.learn_on_batch(batch)
        after = policy.model.state_dict()
        changed = {h: any(not torch.equal(before[k], after[k]) for k in before if k.startswith(PREFIXES[h]))
                   for h in KINDS}
        assert all(changed[h] == (pm[h] == "learn") for h in KINDS), (mode, changed)   # learn 네트워크만 갱신
        ls = st.get("learner_stats", st)
        missing = [k for k in HEAD_KEYS if k not in ls]
        assert not missing, missing
        bad = [k for k, v in ls.items() if np.size(v) == 1 and not np.isfinite(float(v))]
        assert not bad, (mode, bad)
        mm = collect.mismatch
        assert mm["s1"] == 0 and mm["res"] == 0, f"모델 / env 결정 불일치 {mm}"
        print(f"    model vs env decisions: steps {mm['steps']}, explore s1 {mm['s1_n']} / RESCUE {mm['res_n']} decisions, "
              f"mismatched steps s1 {mm['s1']} / rescue {mm['res']}")
        print(f"    updated networks (actor + critic): {[h for h in KINDS if changed[h]]}")
        print(f"[1] {name}: decisions {dec}  total_loss {float(ls['total_loss']):.4f}{extra}  "
              f"ev role/rescue/explore " + "/".join(f"{float(ls[f'vf_explained_var_{k}']):+.2f}" for k in KINDS) + "  "
              f"replay max|Δlogit| {err:.1e}")


def check_n_invariance():
    _, _, p4 = make(base_config(n_agents=4))
    env5, prep5, p5 = make(base_config(n_agents=5))
    s4, s5 = p4.model.state_dict(), p5.model.state_dict()
    assert s4.keys() == s5.keys() and all(s4[k].shape == s5[k].shape for k in s4), "N 의존 파라미터"
    p5.model.load_state_dict(s4, strict=True)
    p5.model.greedy = True
    env5.seed(3)
    obs = env5.reset()
    done, steps = False, 0
    while not done:
        actions, _, _ = p5.compute_actions(prep5.transform(obs)[None], explore=False)
        obs, _, done, info = env5.step({k: [int(np.asarray(a)[0]) for a in v] for k, v in actions.items()})
        steps += 1
    print(f"[3] N-invariant ({len(s4)} tensors); N=4 weights -> N=5 model: episode done t={steps}, "
          f"rescued {info['rescued_total']}/{len(env5.sim.targets)}, mask violations {env5.sim.mask_violation_total}")
    groups = p4.model.net.module_groups()
    print("[4] params (network): " + ", ".join(f"{k} {sum(p.numel() for m in ms for p in m.parameters()):,}" for k, ms in groups.items()))


if __name__ == "__main__":
    register_all()
    check_combos()
    print("[2] replay logits == rollout logits (decided heads)")
    check_n_invariance()
    print("smoke_role_policy: all ok")

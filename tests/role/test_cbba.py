"""CBBA 구조 할당 점검 (policies/cbba.py, policies/rescue_assign.py cbba_assign) — ray 불필요.

    python -m tests.role.test_cbba

[1] 용량: UAV A (용량 2), B (용량 3), 생존자 3 명 (모두 A 가 더 가까움) -> A 번들 <= 2, 남은 생존자는 B
[2] 마감 순서: A 에서 생존자 1 (τ 25), 2 (τ 100) 둘 다 거리 20, 1–2 사이 20, t = 0 -> 번들 [1, 2] (반대 순서는 1 이 마감을 넘김)
[3] 충돌: A, B 가 같은 생존자 X 에 입찰 -> 점수 높은 A 가 갖고, 진 B 는 X 와 번들에서 그 뒤 항목 Y 까지 내려놓음 (첫 합의 직후),
    다음 라운드에 B 가 Y 를 다시 가져감 (수렴 결과)
[4] env 재계획 (learn_cbba_utility): (a) 주기 재결정에서 다시 RESCUE 를 고른 UAV 는 직전 번들 [v1] 의 첫 항목에 묶이지 않고 더 나은
    경로 [v2, v1] 로 바뀜 (통계 cbba_calls · cbba_bundle_len 기록). (b) 재결정하지 않는 RESCUE UAV (keeper) 는 결정 UAV 에게 더
    가까운 생존자를 맡고 있어도 실행 중인 첫 항목 (assigned_target) 그대로
[6] 에너지 제약 삽입: 경로 이동 길이 + 마지막 생존자 -> depot > 에너지 인 삽입은 입찰하지 않음
[5] learn_cbba_utility: RESCUE 마스크 |A_g| > n^res_<i (env role_mask = 모델 r_mask), 번들이 빈 RESCUE UAV 는 EXPLORE 로
    (rescue_fallback 1, role 학습 표본은 모델이 고른 RESCUE 그대로, 역할 전환 판정은 실제 실행 역할)
"""
import copy

import numpy as np
import torch

from env.core.modes import Mode
from policies.cbba import cbba
from policies.role_rules import RuleDecider
from tests.role.test_events_targeted import add_victim, fresh
from tests.role.test_explore import connect, line, place, set_front, tick

E, R, D = Mode.EXPLORE.value, Mode.RESCUE.value, Mode.RETURN.value
CBBAU = {"role": "learn", "rescue": "cbba", "explore": "utility"}


def check_capacity():
    d0 = lambda i, j: {0: 5, 1: 15}[i] + (j - 10)                    # A (0) 가 모든 생존자에 더 가까움
    paths, info = cbba([0, 1], {}, {0: 2, 1: 3}, [10, 11, 12], d0, lambda a, b: 3 * abs(a - b), lambda j: 200, 0,
                       max_rounds=10)
    assert len(paths[0]) <= 2 and sorted(paths[0] + paths[1]) == [10, 11, 12] and len(paths[1]) == 1, paths
    print(f"[1] capacity: A (cap 2) {paths[0]}, B (cap 3) {paths[1]} — remaining survivor to B ({info['rounds']} rounds)")


def check_deadline_order():
    d0, dp, dl = {(0, 1): 20, (0, 2): 20}, {(1, 2): 20, (2, 1): 20}, {1: 25, 2: 100}
    paths, _ = cbba([0], {}, {0: 3}, [1, 2], lambda i, j: d0[(i, j)], lambda a, b: dp[(a, b)], lambda j: dl[j], 0)
    assert paths[0] == [1, 2], paths
    print(f"[2] deadline order: bundle {paths[0]} (1 at t=20 <= 25, 2 at t=40; [2, 1] would reach 1 at t=40 > 25)")


def check_conflict():
    d0 = lambda i, j: {(0, "X"): 1, (0, "Y"): 30, (1, "X"): 5, (1, "Y"): 6}[(i, j)]
    dp = lambda a, b: 1                                                # X–Y 1 칸: B 는 X 뒤에 Y 를 붙임
    args = ([0, 1], {}, {0: 1, 1: 2}, ["X", "Y"], d0, dp, lambda j: 100, 0)
    first, info0 = cbba(*args, max_rounds=0)                         # 첫 합의 직후에서 멈춤
    assert first == {0: ["X"], 1: []} and info0["cap_hit"], first
    final, info = cbba(*args, max_rounds=10)
    assert final == {0: ["X"], 1: ["Y"]} and not info["cap_hit"], final
    print(f"[3] conflict: A bids X at λ^1 > B's λ^5 -> after first consensus B drops X and the later Y {first}; "
          f"converged {final} ({info['rounds']} rounds)")


def scene_replan():
    sim = fresh(1, components=CBBAU)
    place(sim, [(15, 10)])
    set_front(sim, line(2, 2, 6))
    v1 = add_victim(sim, (15, 20), deadline=200)                      # d 10, 여유 큼
    v2 = add_victim(sim, (15, 12), deadline=30)                       # d 2, 급함
    tick(sim)
    sim._assign_rescue(0, v1)
    sim.bundle[0] = [v1]
    sim.events = [{"periodic"}]
    sim._set_decide_order()
    sim.step(RuleDecider())
    return sim, v1, v2


def scene_keeper():
    sim = fresh(2, components=CBBAU)
    place(sim, [(15, 10), (15, 30)])
    connect(sim, [[0, 1]])
    set_front(sim, line(2, 2, 6))
    v1 = add_victim(sim, (15, 20), deadline=200)                      # UAV 0 직전 번들
    v2 = add_victim(sim, (15, 12), deadline=30)                       # UAV 0 d 2, 급함
    v3 = add_victim(sim, (15, 14), deadline=200)                      # UAV 1 실행 중 — UAV 0 에게 더 가까움 (d 4 < 16)
    tick(sim)
    sim._assign_rescue(0, v1)
    sim._assign_rescue(1, v3)
    sim.bundle[0], sim.bundle[1] = [v1], [v3]
    sim.events = [{"periodic"}, set()]
    sim._set_decide_order()
    sim.step(RuleDecider())
    return sim, v1, v2, v3


def check_replan():
    sim, v1, v2 = scene_replan()
    assert sim.agents[0].assigned_target == v2 and sim.bundle[0] == [v2, v1], (sim.agents[0].assigned_target, sim.bundle[0])
    st = sim.ev_stats
    assert st["cbba_calls"] == 1 and st["cbba_bundle_len"] == [2], (st["cbba_calls"], st["cbba_bundle_len"])
    sim2, w1, w2, w3 = scene_keeper()
    assert sim2.agents[1].mode is Mode.RESCUE and sim2.agents[1].assigned_target == w3 and sim2.bundle[1][0] == w3, \
        (sim2.agents[1].mode, sim2.bundle)
    assert w3 not in sim2.bundle[0] and sim2.agents[0].assigned_target == w2, sim2.bundle
    print(f"[4] re-plan: (a) deciding UAV re-picks RESCUE -> previous bundle [v1] dropped, better path {sim.bundle[0]} "
          f"(target v2; cbba_calls 1, bundle len 2); (b) keeper UAV 1 keeps executing T{w3} (bundle {sim2.bundle[1]}) "
          f"although nearer to UAV 0 (UAV 0 bundle {sim2.bundle[0]})")


def _model(sim):
    """sim 설정 그대로의 RoleModel (무작위 초기화) — 관측 space 는 같은 설정의 RoleEnv 로."""
    from ray.rllib.models import ModelCatalog
    from ray.rllib.models.catalog import MODEL_DEFAULTS

    from env.role.gym_env import RoleEnv
    from models.role.rllib_model import RoleModel
    from training.config_loader import load_config
    env = RoleEnv(copy.deepcopy(sim.cfg))
    prep = ModelCatalog.get_preprocessor_for_space(env.observation_space)
    mc = copy.deepcopy(MODEL_DEFAULTS)
    mc.update(copy.deepcopy(load_config()["model"]))
    cmc = mc["custom_model_config"]
    cmc["components"] = dict(sim.components)
    cmc["cbba"] = dict(sim.cbba_cfg)
    cmc["gnn"] = dict(cmc["gnn"], s_max=sim.s_max)
    torch.manual_seed(0)
    return RoleModel(prep.observation_space, env.action_space, 0, mc, "test")


def as_torch(x):
    """관측 (dict / tuple / numpy) -> batch 1 텐서."""
    if isinstance(x, dict):
        return {k: as_torch(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return tuple(as_torch(v) for v in x)
    return torch.as_tensor(np.asarray(x, np.float32))[None]


def check_learn_cbba():
    from models.role.net import MASK_VALUE, stack_role_obs
    sim = fresh(3, components=CBBAU)
    place(sim, [(15, 10), (15, 20), (15, 30)])                        # 한 그룹 (connect)
    connect(sim, [[0, 1, 2]])
    set_front(sim, line(2, 2, 30))
    u1 = add_victim(sim, (15, 12), deadline=100)                      # UAV 0 d 2, UAV 1 d 8
    u2 = add_victim(sim, (15, 14), deadline=100)                      # UAV 0 d 4, UAV 1 d 6
    tick(sim)
    sim.agents[0].capacity = 2
    sim.events = [{"periodic"}, {"periodic"}, {"periodic"}]
    sim._set_decide_order()
    ob = sim.rl_observation()
    assert sim.avail_g[sim.comp[0]] == 2 and ob["team_avail"].tolist() == [2, 2, 2]
    # env 마스크: 앞 차례 RESCUE 수가 |A_g| 에 닿으면 RESCUE 금지
    assert sim.role_mask(2, n_res_before=1)[R] and not sim.role_mask(2, n_res_before=2)[R]
    # 모델 마스크: UAV 0, 1 이 RESCUE 를 고르면 (id 차례) UAV 2 의 RESCUE logit 은 막힘
    model = _model(sim)
    o = stack_role_obs(as_torch(ob))
    taken = {"role": torch.tensor([[R, R, R]]), "task": torch.zeros(1, 3, dtype=torch.long)}
    with torch.no_grad():
        out = model.net(o, taken=taken)
    lg = out["logits"]["role"][0]
    assert float(lg[2, R]) == MASK_VALUE and float(lg[0, R]) > MASK_VALUE and float(lg[1, R]) > MASK_VALUE, lg
    # env 실행: 모델 행동 RESCUE, RESCUE, EXPLORE -> CBBA 가 u1, u2 를 UAV 0 (용량 2, 더 가까움) 에 -> UAV 1 은 번들이 비어 EXPLORE
    done, info = sim.step_explicit({"role": np.array([R, R, E]), "task": np.array([0, 0, sim.s_max])})
    a1 = sim.agents[1]
    assert sim.bundle[0] == [u1, u2] and sim.agents[0].assigned_target == u1, sim.bundle
    assert a1.mode is Mode.EXPLORE and sim.ev_stats["rescue_fallback"] == 1, (a1.mode, sim.ev_stats["rescue_fallback"])
    assert info["role_train"][1] == 1.0 and info["role_valid"][1] == 1.0               # role 표본 = 모델이 고른 RESCUE
    assert sim.rw["role_switch"][1] == 0.0 and info["role"][1] == E                    # 실행 역할 EXPLORE = 이전 역할 -> 전환 아님
    print(f"[5] learn_cbba_utility: |A_g| = 2 -> RESCUE masked for the 3rd UAV after 2 RESCUE picks (env role_mask = model "
          f"logit {MASK_VALUE:.0e}); CBBA gives u1, u2 to UAV 0 (cap 2) -> UAV 1 empty bundle -> EXPLORE, rescue_fallback 1, "
          f"role sample kept (role_train 1), no switch penalty (executed EXPLORE)")


def check_energy():
    """에너지 제약 삽입: 경로 이동 길이 L + d(마지막 생존자, depot) > e 인 삽입은 한계 점수 0 (입찰 안 함).
    A: d0 = 10 (j1), 30 (j2), j1–j2 10, depot 거리 j1 10 · j2 20, 용량 3.  e = 30 -> [j1] 만 (j1 -> j2 는 20 + 20 = 40 > 30),
    e 없음 -> [j1, j2]. 남은 j2 는 에너지가 충분한 B 가 가져감."""
    d0 = lambda i, j: {(0, 1): 10, (0, 2): 30, (1, 1): 25, (1, 2): 12}[(i, j)]
    dp = lambda a, b: 10
    dep = {1: 10, 2: 20}
    free, _ = cbba([0], {}, {0: 3}, [1, 2], d0, dp, lambda j: 200, 0, max_rounds=5)
    assert free[0] == [1, 2], free
    tight, _ = cbba([0], {}, {0: 3}, [1, 2], d0, dp, lambda j: 200, 0, max_rounds=5, budget={0: 30}, ddep=dep.get)
    assert tight[0] == [1], tight
    both, _ = cbba([0, 1], {}, {0: 3, 1: 3}, [1, 2], d0, dp, lambda j: 200, 0, max_rounds=5, budget={0: 30, 1: 100},
                   ddep=dep.get)
    assert both == {0: [1], 1: [2]}, both
    print(f"[6] energy-constrained insertion: no budget {free[0]}, budget 30 -> {tight[0]} (L 20 + d_dep 20 = 40 > 30 for "
          f"[1, 2]); with B (budget 100) {both}")


if __name__ == "__main__":
    check_energy()
    check_capacity()
    check_deadline_order()
    check_conflict()
    check_replan()
    check_learn_cbba()
    print("test_cbba: all ok")

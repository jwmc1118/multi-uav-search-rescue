"""η (미관측 비율) 정의 · 메모리 노드 사용 여부 (env_config.memory.enabled) 점검 — ray 불필요.

    python -m tests.role.test_obs_memory

[1] η = 1 - (그룹 지식이 관측한 free + 장애물 셀) / (N_r · N_c): 아무것도 관측하지 않으면 1, 일부 관측이면 정의대로, 전부 관측하면 0
[2] memory off: 메모리 기록 없음 (갱신 생략), 관측 mem_valid 0, 모델 그래프의 U 노드 = 현재 그룹 멤버만 (그룹 밖 UAV 없음),
    U 입력 11 차원 (linked · age 없음, κ 마지막) —
    memory on 이면 그룹 밖 UAV 가 메모리 노드 (ℓ 0) 로 들어감
[3] 할당 충돌 판정 (_check_dup): memory on 이면 그룹 밖 UAV 의 메모리 기록 (같은 생존자를 더 가까이에서 쫓음) 도 충돌, off 면 현재 그룹
    멤버만 보므로 충돌 아님
[4] 메모리 기록은 관측 · 충돌 보상에만 쓰이므로 모델 없는 규칙 에피소드 (learn_llf_minpos, 역할 = 대체 규칙) 는 on / off 가
    같은 궤적 · 같은 평가 지표 (구조 · 동시 추격 · 헛걸음)
"""
import numpy as np
import torch

from env.core.modes import Mode
from tests.role.test_cbba import _model, as_torch
from tests.role.test_events_targeted import add_victim, fresh
from tests.role.test_explore import ROWS, COLS, connect, line, place, set_front, tick

LLL = {"role": "learn", "rescue": "learn", "explore": "learn"}


def check_eta():
    sim = fresh(1)
    kn = sim.knowledge
    kn.known_free[0][:] = False
    kn.known_obstacle[0][:] = False
    assert sim.uav_beliefs()["team_eta"][0] == 1.0
    kn.known_free[0][:5, :20] = True                                  # 100 셀
    kn.known_obstacle[0][10, :20] = True                              # 20 셀
    want = 1 - 120 / (ROWS * COLS)
    assert abs(float(sim.uav_beliefs()["team_eta"][0]) - want) < 1e-6
    kn.known_free[0][:] = True
    kn.known_obstacle[0][10, :20] = True
    kn.known_free[0][10, :20] = False
    assert sim.uav_beliefs()["team_eta"][0] == 0.0
    print(f"[1] eta: nothing observed 1.0, 120 / {ROWS * COLS} cells observed {want:.4f}, all observed 0.0")


def scene(memory):
    sim = fresh(5, components=LLL, memory={"enabled": memory})
    place(sim, [(15, 10), (15, 14), (15, 18), (15, 22), (2, 38)])
    connect(sim, [[0, 1, 2, 3], [4]])
    set_front(sim, line(25, 5, 30))
    add_victim(sim, (15, 8), deadline=100)
    tick(sim)
    return sim


def u_mask(sim):
    from models.role.net import stack_role_obs
    sim.events = [{"periodic"}] * 4 + [set()]
    sim._set_decide_order()
    ob = sim.rl_observation()
    model = _model(sim)
    model.net.debug_trace = []
    with torch.no_grad():
        model.net(stack_role_obs(as_torch(ob)), taken={"role": torch.tensor([[2, 2, 2, 2, 2]]),
                                                       "task": torch.zeros(1, 5, dtype=torch.long)})
    g = model.net.debug_trace[0]["graph"]
    return ob, g["mask"]["U"][0].numpy(), g["x"]["U"][0].numpy()


def check_graph():
    sim = scene(False)
    assert sim.memory is None and sim.memory_nodes(0) == []
    sim._memory_update()                                              # 꺼져 있으면 아무것도 하지 않음
    assert sim.memory is None
    ob, mask, x = u_mask(sim)
    assert all(a["mem_valid"].sum() == 0 for a in ob["agents"]), "memory off 인데 mem_valid"
    assert mask.tolist() == [True, True, True, True, False], mask       # 그룹 밖 UAV 4 없음
    assert x.shape[-1] == 11 and set(x[:4, 10].tolist()) <= {0.0, 1.0}  # linked · age 없음 — 열 10 = κ (마지막)
    sim = scene(True)
    _, mask_on, x_on = u_mask(sim)
    assert mask_on.tolist() == [True] * 5 and x_on.shape[-1] == 13 and x_on[4, 10] == 0   # memory on: UAV 4 = 메모리 노드 (ℓ 0)
    assert (x_on[:4, 10] == 1).all() and (x_on[:4, 11] == 0).all()     # ℓ = 1, age = 0 (그룹 멤버)
    print(f"[2] memory off: no memory records, mem_valid 0, U nodes = group members {mask.astype(int).tolist()} (U input 11, no ℓ / age); "
          f"memory on: out-of-group UAV 4 is a memory node {mask_on.astype(int).tolist()} (U input 13, members ℓ 1 / age 0)")


def dup_scene(memory):
    sim = fresh(2, memory={"enabled": memory})
    place(sim, [(15, 5), (15, 30)])
    connect(sim, [[0], [1]])                                          # 다른 그룹
    v = add_victim(sim, (15, 25), deadline=300)
    tick(sim)
    if memory:                                                        # UAV 0 이 기억하는 UAV 1: v 를 RESCUE 로, v 바로 옆
        sim.memory[0][1] = dict(sim.memory[0][1], role=Mode.RESCUE.value, target=v, pos=(15, 27))
    sim._assign_rescue(0, v)
    sim._check_dup(0)
    return sim.rw_stats["dup_in"] + sim.rw_stats["dup_out"]


def check_conflict():
    on, off = dup_scene(True), dup_scene(False)
    assert (on, off) == (1, 0), (on, off)
    print(f"[3] assignment-conflict reward check: memory on counts the remembered out-of-group pursuer ({on}), memory off only "
          f"the current group ({off})")


class _Rules:
    """모델 없는 실행 (역할 = 대체 규칙 rule_role, learn_llf_minpos 기본 조합의 할당 · 규칙) — run_episode_detailed 인터페이스."""
    name = "rules"

    def __init__(self, decider):
        self.decider = decider

    def step(self, sim):
        return sim.step(self.decider)

    def seed(self, seed):
        pass


def check_same_episode():
    from env.role.simulation import RoleSimulation
    from eval_common.episode import run_episode_detailed
    from policies.role_rules import RuleDecider
    from mc_evaluation.compare import eval_env_config
    keys = ("rescue_rate", "episode_len", "conflict_concurrent", "conflict_concurrent_cross_group", "wasted_trips", "wasted_steps")
    out = {}
    for mem in (True, False):
        sim = RoleSimulation(dict(eval_env_config(), memory={"enabled": mem, "T_age": 400}))
        m, ts, _ = run_episode_detailed(sim, _Rules(RuleDecider()), 3)
        out[mem] = ({k: m[k] for k in keys}, [r["cum_rescue_rate"] for r in ts])
    assert out[True] == out[False], out
    print(f"[4] rule episode (learn_llf_minpos, fallback role rule) identical with memory on / off: {out[True][0]}")


if __name__ == "__main__":
    check_eta()
    check_graph()
    check_conflict()
    check_same_episode()
    print("test_obs_memory: all ok")

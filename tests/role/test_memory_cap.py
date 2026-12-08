"""U 노드 차원 (memory on 13 / off 11) · 그래프 메모리 노드 상한 (memory.max_nodes) 점검 (ray 학습 불필요).

    python -m tests.role.test_memory_cap

[1] memory off: 특징 이름 (linked · age 없음, kappa 마지막) · 모델 그래프 U 입력 11 차원 · U 인코더 가중치 11 열
[2] memory on, UAV 5 대 (UAV 0 혼자, 그룹 밖 1 ~ 4): 메모리 노드 = t_last 최근 순 상위 3 개 — 가장 오래전에 끊긴 UAV 가 빠지고,
    t_last 동률이면 번호 작은 쪽이 남는다. 관측 mem_valid · 모델 그래프 U 마스크 · _memory_stats 가 같은 3 개 (관측 shape 그대로)
[3] UAV 10 대 (통신 반경을 줄여 그룹이 잘게 끊김): 관측 생성 · 모델 forward 가 돌고, 모든 결정 그래프의 메모리 노드 ≤ 3
[5] memory.T_age: null = max_episode_len (지금 400 = 이전 값), 숫자면 그 값, 문자열 · 0 이하 ValueError, 평가 검사 (check_memory_cfg)
    는 학습 · 평가 모두 같은 규칙으로 풀어 비교 (학습 null + T 400 == 평가 null + T 400, 평가 T 300 이면 에러)
[4] 할당 충돌 판정 (_check_dup): 그래프에서 빠진 (가장 오래된) 기록이 더 가까운 추격자여도 판정함 — 상한 3 과 상한 없음 결과가 같음
"""
import copy

import numpy as np
import torch

from env.core.modes import Mode
from tests.role.test_cbba import _model, as_torch
from tests.role.test_events_targeted import add_victim, fresh
from tests.role.test_explore import connect, place, tick

R, E = Mode.RESCUE.value, Mode.EXPLORE.value


def forward(sim, events=None):
    """sim 설정의 모델 (무작위 가중치) 로 한 번 forward — (관측, 그래프 trace, 모델)."""
    from models.role.net import stack_role_obs
    sim.events = events or [{"periodic"}] * sim.n_agents
    sim._set_decide_order()
    ob = sim.rl_observation()
    model = _model(sim)
    model.net.debug_trace = []
    with torch.no_grad():
        model.net(stack_role_obs(as_torch(ob)), greedy=True, values=False)
    return ob, model.net.debug_trace, model


def check_memory_off():
    from env.role.graph_obs import fu, u_features
    names = u_features(False)
    assert names == ("x", "y", "cap", "role_explore", "role_rescue", "role_return", "goal_x", "goal_y", "depot_bfs",
                     "omega_group", "kappa") and fu(False) == 11
    sim = fresh(3, memory={"enabled": False})
    place(sim, [(5, 5), (5, 8), (25, 35)])
    connect(sim, [[0, 1], [2]])
    add_victim(sim, (10, 10))
    tick(sim)
    assert sim.memory is None and sim.memory_nodes(0) == []
    ob, trace, model = forward(sim)
    assert not model.net.memory and trace
    assert all(e["graph"]["x"]["U"].shape[-1] == 11 for e in trace)
    assert model.net.role_net.gnn.enc["U"][0].weight.shape[-1] == 11
    kap = trace[0]["graph"]["x"]["U"][0, :, -1]                   # 마지막 열 = κ
    assert set(kap.tolist()) <= {0.0, 1.0}
    print(f"[1] memory off: U {fu(False)} features ({', '.join(names)}), graph U input / encoder width 11 in "
          f"{len(trace)} graphs")


def cap_scene(t_last):
    """UAV 0 혼자 (그룹 A), UAV 1 ~ 4 는 그룹 밖. UAV 0 이 가진 기록의 t_last 를 t_last {k: t} 로."""
    sim = fresh(5)
    place(sim, [(5, 5), (25, 5), (25, 15), (25, 25), (25, 35)])
    connect(sim, [[0], [1, 2, 3, 4]])
    add_victim(sim, (10, 10))
    sim.time = 50
    tick(sim)
    for k, t in t_last.items():
        sim.memory[0][k] = dict(sim.memory[0][k], t=t)
    return sim


def check_cap():
    sim = cap_scene({1: 30, 2: 40, 3: 10, 4: 40})                 # UAV 3 이 가장 오래전 (t_last 10)
    assert sim.memory_cfg["max_nodes"] == 3 and sim.memory_others(0) == [1, 2, 3, 4]
    assert sim.memory_nodes(0) == [1, 2, 4], sim.memory_nodes(0)
    ob, trace, _ = forward(sim)
    mv = ob["agents"][0]["mem_valid"]
    assert mv.shape == (5,) and mv.tolist() == [0, 1, 1, 0, 1], mv
    rows = [(e["graph"], r) for e in trace for r, i in enumerate(e["graph"]["ii"].tolist()) if i == 0]
    assert rows
    for g, r in rows:
        assert g["mask"]["U"][r].tolist() == [True, True, True, False, True], g["mask"]["U"][r]
        assert g["x"]["U"][r, :, 10].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]      # linked: 메모리 노드 0 (빠진 UAV 3 은 패딩)
    cnt, age = sim._memory_stats([0])
    want_age = np.mean([min(1.0, (sim.time - t) / sim.t_age) for t in (30, 40, 40)])
    assert sim.memory_cfg["T_age"] is None and sim.t_age == float(sim.cfg["max_episode_len"])   # null = max_episode_len
    assert cnt == 3 and abs(age - want_age) < 1e-12, (cnt, age, want_age)
    sim = cap_scene({1: 40, 2: 20, 3: 20, 4: 20})                 # 2 · 3 · 4 동률 -> 번호 작은 2 · 3 이 남음
    assert sim.memory_nodes(0) == [1, 2, 3], sim.memory_nodes(0)
    print(f"[2] 4 UAVs outside the group, max_nodes 3: t_last (30, 40, 10, 40) -> memory nodes [1, 2, 4] (oldest UAV 3 "
          f"dropped; mem_valid {mv.astype(int).tolist()}, graph U mask, mem stats 3 nodes / age {age:.3f}); tie "
          f"(40, 20, 20, 20) -> [1, 2, 3]")


def check_ten(steps=40, comm_range=4):
    from training.config_loader import load_config
    from env.role.gym_env import RoleEnv
    cfg = load_config()["env_config"]
    ec = copy.deepcopy(cfg)
    ec["agents"] = [dict(ec["agents"][0], comm_range=comm_range) for _ in range(10)]
    ec["components"] = {"role": "learn", "rescue": "learn", "explore": "learn"}
    ec["events"] = dict(ec.get("events") or {}, log_dir=None)
    env = RoleEnv(ec)
    env.seed(0)
    env.reset()
    sim = env.sim
    model = _model(sim)
    from models.role.net import stack_role_obs
    most = n_graph = 0
    for _ in range(steps):
        ob = sim.rl_observation()
        assert all(a["mem_valid"].shape == (10,) and a["mem_valid"].sum() <= 3 for a in ob["agents"])
        model.net.debug_trace = []
        with torch.no_grad():
            out = model.net(stack_role_obs(as_torch(ob)), values=False)
        for e in model.net.debug_trace:
            g = e["graph"]
            for r, i in enumerate(g["ii"].tolist()):
                memn = g["mask"]["U"][r] & ~torch.as_tensor(ob["group"][i] > 0.5)
                most = max(most, int(memn.sum()))
                n_graph += 1
        acts = {k: [int(x) for x in out["actions"][k][0]] for k in ("role", "task")}
        _, _, done, _ = env.step(acts)
        if done:
            break
    assert most <= 3 and n_graph > 0
    print(f"[3] 10 UAVs (comm_range {comm_range}): obs + forward ok for {steps} steps, {n_graph} graphs, max memory nodes "
          f"{most} (<= 3)")


def check_dup():
    sim = cap_scene({1: 30, 2: 40, 3: 10, 4: 40})
    v = 0
    rec = sim.memory[0][3]
    sim.memory[0][3] = dict(rec, role=R, target=v, pos=(10, 11))   # 빠진 기록 (UAV 3) 이 생존자 바로 옆에서 쫓음
    sim._assign_rescue(0, v)
    assert 3 not in sim.memory_nodes(0)
    out = {}
    for cap in (3, 10):
        sim.memory_cfg["max_nodes"] = cap
        sim._dup_pending = [0.0] * sim.n_agents
        sim.rw_stats["dup_out"] = 0
        sim._check_dup(0)
        out[cap] = (sim._dup_pending[0], sim.rw_stats["dup_out"])
    sim.memory_cfg["max_nodes"] = 3
    assert out[3] == out[10] == (1.0, 1), out
    print(f"[4] _check_dup: the dropped (oldest) record UAV 3 chases the same survivor from closer -> conflict with cap 3 "
          f"and without cap alike {out[3]}")


def check_t_age():
    from env.role.simulation import RoleSimulation, t_age_of
    from mc_evaluation import compare
    from training.config_loader import load_config
    ec = load_config()["env_config"]
    sim = RoleSimulation(ec)
    assert ec["memory"]["T_age"] is None and sim.t_age == float(ec["max_episode_len"]) == 400.0
    assert RoleSimulation(dict(ec, memory=dict(ec["memory"], T_age=200))).t_age == 200.0
    for bad in ("max_episode_len", 0, -5, True):
        try:
            RoleSimulation(dict(ec, memory=dict(ec["memory"], T_age=bad)))
            raise AssertionError(f"T_age={bad!r} 가 통과함")
        except ValueError:
            pass
    pol = [{"label": "x#0", "model": "x", "memory": True, "t_age": t_age_of(ec), "max_nodes": 3}]
    compare.check_memory_cfg(pol, ec)                                   # 학습 null (400) == 평가 null (400)
    try:
        compare.check_memory_cfg(pol, dict(ec, max_episode_len=300))     # 평가 null -> 300
        raise AssertionError("T_age 400 vs 300 이 통과함")
    except ValueError:
        pass
    print("[5] T_age null -> max_episode_len 400 (= previous value), 200 -> 200, string / <= 0 -> ValueError; eval check resolves "
          "null on both sides (400 == 400 ok, eval max_episode_len 300 -> ValueError)")


def main():
    check_memory_off()
    check_cap()
    check_ten()
    check_dup()
    check_t_age()
    print("test_memory_cap: all ok")


if __name__ == "__main__":
    main()

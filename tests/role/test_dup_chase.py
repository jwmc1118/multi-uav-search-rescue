"""중복 추격 penalty (task 보상 task_conflict, env/role/simulation.py _dup_chase) · 메모리 노드 제거 점검 — ray 학습 불필요.

    python -m tests.role.test_dup_chase

매 step, RESCUE UAV i 가 그 step 에 실제로 향한 생존자 m (chosen_target) 이 (A) 이미 다른 UAV 에게 구조됨, 또는 (B) 같은 m 을 향한
다른 RESCUE UAV 가 실제 지도 BFS 로 더 가까움 (같으면 번호 큰 쪽) 이면 그 step task 보상에 -(w_dup / T_max). 그 step 에 구조를
완료한 UAV 는 제외. 장면은 role_rewards 를 step 마다 직접 부른다 (이동은 위치를 직접 옮김).
[a] 서로 다른 그룹의 두 UAV 가 같은 생존자를 쫓음: 실제 지도 (그룹 지도에는 없는 벽) 기준 먼 쪽만 매 step penalty, 가까운 쪽 0 —
    벽을 모르는 직선 (Chebyshev) 거리로는 반대
[b] 다른 UAV 가 구조한 뒤에도 모르고 계속 가는 UAV: 목표를 바꿀 때까지 매 step (A) penalty, 바꾼 step 부터 0. 구조한 UAV 는 그 step 0
[c] 실제 지도 거리가 같으면 번호 큰 쪽만 penalty
[d] UAV 노드 특징 10 차원 (모델 그래프), 관측 · info 에 mem_* 키 없음, 에피소드 통계 dup_steps = A + B
[e] 메모리 노드 모델 (메타데이터 memory.enabled true / U 노드 입력 13 차원) 로드 -> UnsupportedMemoryModel ("메모리 노드 모델은
    지원하지 않음"), 구성요소 메타데이터 없음 -> MissingMetadata, GUI run 목록 표시 (best_model 에 메모리 모델이 없으면 [e] 일부 생략)
"""
import glob
import json
import os
import shutil
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

from env.core.modes import Mode
from tests.role.test_events_targeted import add_victim, fresh
from tests.role.test_explore import connect, place, tick

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = Mode.RESCUE


def _step(sim, modes, targets, rescued=()):
    """한 step 의 보상 (이동 · 구조 처리 뒤라고 보고 role_rewards 만) -> UAV 별 task_conflict 증가분, _dup_step."""
    before = sim.rw["task_conflict"].copy()
    sim.role_rewards(list(rescued), [], chosen_mode=list(modes), newly_found=[], chosen_target=list(targets))
    return sim.rw["task_conflict"] - before, list(sim._dup_step)


def _unit(sim):
    return float(sim.rewards_cfg["task"]["w_dup"]) / float(sim.cfg["max_episode_len"])


def check_true_map():
    sim = fresh(2)
    for r in range(0, 29):                                          # 실제 장애물 벽 (열 15, 행 29 만 통과) — 그룹 지도에는 없음
        sim.obstacles[r][15] = True
    v = add_victim(sim, (15, 20), deadline=500)
    p0, p1 = (15, 10), (15, 32)
    place(sim, [p0, p1])
    connect(sim, [[0], [1]])                                         # 서로 다른 그룹
    tick(sim)
    assert not sim.knowledge.known_obstacle[0][5, 15], "그룹 지도는 벽을 모름"
    cheb = [max(abs(p[0] - 15), abs(p[1] - 20)) for p in (p0, p1)]
    assert cheb[0] < cheb[1]                                        # 직선 거리로는 UAV 0 이 가까움
    u = _unit(sim)
    n0 = n1 = 0
    for k in range(4):
        d = [sim.true_dist(v, sim.agents[i].pos) for i in range(2)]
        assert d[0] > d[1], d                                       # 실제 지도로는 UAV 1 이 가까움
        dr, flag = _step(sim, [R, R], [v, v])
        assert flag == [2, 0] and abs(dr[0] + u) < 1e-12 and dr[1] == 0, (k, flag, dr)
        n0, n1 = n0 + (dr[0] < 0), n1 + (dr[1] < 0)
        sim.agents[1].pos = (15, sim.agents[1].pos[1] - 1)          # UAV 1 이 한 칸 다가감
    assert sim.rw_stats["dup_steps_B"] == 4 and sim.rw_stats["dup_steps_A"] == 0
    print(f"[a] cross-group chase, wall only on the true map: Chebyshev {cheb} (UAV 0 nearer) but true BFS "
          f"{[sim.true_dist(v, p) for p in (p0, p1)]} -> UAV 0 penalised every step ({n0}/4 x -{u:.5f}), UAV 1 {n1}/4")


def check_after_rescue():
    sim = fresh(2)
    v = add_victim(sim, (5, 8), deadline=500)
    w = add_victim(sim, (25, 30), deadline=500)
    place(sim, [(5, 7), (20, 30)])
    connect(sim, [[0], [1]])
    tick(sim)
    u = _unit(sim)
    t = sim.targets[v]
    t.rescued_at, t.rescued_by = sim.time, 0                         # UAV 0 이 이번 step 에 구조
    dr, flag = _step(sim, [R, R], [v, v], rescued=[SimpleNamespace(target=v, agent=0)])
    assert flag == [0, 1] and dr[0] == 0 and abs(dr[1] + u) < 1e-12, (flag, dr)   # 구조한 UAV 0 은 0, UAV 1 (A)
    seq = []
    for k in range(3):                                              # UAV 1 은 모르고 계속 v 로 (UAV 0 은 RETURN)
        sim.agents[1].pos = (sim.agents[1].pos[0] - 1, sim.agents[1].pos[1] - 1)
        dr, flag = _step(sim, [Mode.RETURN, R], [None, v])
        assert flag == [0, 1] and abs(dr[1] + u) < 1e-12, (k, flag, dr)
        seq.append(int(flag[1]))
    dr, flag = _step(sim, [Mode.RETURN, R], [None, w])              # 목표를 w 로 바꿈 -> 0
    assert flag == [0, 0] and dr[1] == 0, (flag, dr)
    seq.append(int(flag[1]))
    assert sim.rw_stats["dup_steps_A"] == 4 and sim.rw_stats["dup_steps_B"] == 0
    print(f"[b] UAV 0 rescues v (that step: rescuer 0, UAV 1 (A)); UAV 1 keeps heading to v -> (A) every step {seq[:-1]}, "
          f"after switching to w {seq[-1]} (dup_steps_A {sim.rw_stats['dup_steps_A']})")


def check_tie():
    sim = fresh(3)
    v = add_victim(sim, (15, 20), deadline=500)
    place(sim, [(15, 15), (15, 25), (2, 2)])
    connect(sim, [[0, 1], [2]])
    tick(sim)
    d = [sim.true_dist(v, sim.agents[i].pos) for i in range(2)]
    assert d[0] == d[1], d
    dr, flag = _step(sim, [R, R, Mode.EXPLORE], [v, v, None])
    assert flag == [0, 2, 0] and dr[0] == 0 and dr[1] < 0 and dr[2] == 0, (flag, dr)
    print(f"[c] equal true distance {d[0]}: only the larger index (UAV 1) is penalised, UAV 0 not")


def check_no_memory_keys():
    from tests.role.test_gnn import make, obs_t
    env, prep, m = make()
    env.seed(0)
    obs = env.reset()
    n_graph, dims, info_keys = 0, set(), set()
    for _ in range(30):
        assert not any(k.startswith("mem_") for a in obs["agents"] for k in a), "관측에 mem_* 키"
        trace = []
        m.net.debug_trace = trace
        with torch.no_grad():
            m({"obs": obs_t(prep, obs)}, [], None)
        for e in trace:
            dims.add(int(e["graph"]["x"]["U"].shape[-1]))
            n_graph += 1
        obs, _, done, info = env.step({k: [int(x) for x in m.last_out["actions"][k][0]] for k in ("role", "task")})
        info_keys |= set(info)
        assert not any(k.startswith("mem_") for k in info), sorted(k for k in info if k.startswith("mem_"))
        assert len(info["dup_chase"]) == env.sim.n_agents
        if done:
            break
    assert dims == {11} and n_graph > 0, dims
    assert "dup_chase" in info_keys and not hasattr(env.sim, "memory") and not hasattr(env.sim, "memory_cfg")
    st = env.sim.rw_stats
    assert st["dup_steps"] == st["dup_steps_A"] + st["dup_steps_B"]
    assert set(env.sim.reward_summary()) >= {"dup_steps", "dup_steps_A", "dup_steps_B"}
    assert not {"dup_in", "dup_out"} & set(env.sim.reward_summary())
    print(f"[d] {n_graph} decision graphs: U input dims {sorted(dims)}; no mem_* in observations / info, sim has no memory "
          f"state; reward summary dup_steps {st['dup_steps']} = A {st['dup_steps_A']} + B {st['dup_steps_B']}")


def _raises(fn, exc, text):
    try:
        fn()
    except exc as e:
        assert text in str(e), (text, str(e))
        return str(e)
    raise AssertionError(f"{exc.__name__} 가 나지 않음")


def check_memory_model_error():
    from eval_common.model_loader import (IncompatibleModel, MissingMetadata, UnsupportedMemoryModel, components_from_meta,
                                          inspect_model, load_model)
    from gui.model_library import ModelEntry, RunEntry
    _raises(lambda: components_from_meta(None, "marl_models/learn_llf_minpos_20260101_000000"), MissingMetadata, "지원하지 않음")
    tmp = tempfile.mkdtemp(prefix="dup_chase_")
    try:
        old = os.path.join(tmp, "learn_llf_minpos_20260101_000000")      # 구성요소 메타데이터 없는 run
        os.makedirs(os.path.join(old, "checkpoints"))
        json.dump({"env_config": {}}, open(os.path.join(old, "params.json"), "w"))
        assert "unsupported (no metadata)" in RunEntry(old).label()
        memrun = os.path.join(tmp, "learn_learn_learn_s1_20260101_000000")   # 메모리 노드 모델의 run
        os.makedirs(os.path.join(memrun, "checkpoints"))
        json.dump({"components": {k: {"mode": "learn", "path": None} for k in ("role", "rescue", "explore")},
                   "memory": {"enabled": True}}, open(os.path.join(memrun, "run_meta.json"), "w"))
        run_label = RunEntry(memrun).label()
        assert "unsupported (memory-node model)" in run_label, run_label
        src = None
        for p in sorted(glob.glob(os.path.join(ROOT, "marl_models/best_model/*/model_v*"))):
            meta = json.load(open(os.path.join(p, "meta.json"))) if os.path.exists(os.path.join(p, "meta.json")) else {}
            if (meta.get("memory") or {}).get("enabled") is True:
                src = (p, meta)
                break
        if src is None:
            print("[e] MissingMetadata / GUI run labels ok; skipped real memory checkpoint (none under marl_models/best_model)")
            return
        p, meta = src
        msg = _raises(lambda: load_model(p), UnsupportedMemoryModel, "메모리 노드 모델은 지원하지 않음")
        assert issubclass(UnsupportedMemoryModel, IncompatibleModel)
        _raises(lambda: inspect_model(p), UnsupportedMemoryModel, "메모리 노드 모델은 지원하지 않음")   # 가중치 없이도
        e = ModelEntry("saved", os.path.basename(os.path.dirname(p)), os.path.basename(p), p)
        assert e.error and "메모리 노드 모델" in e.error and "(cannot load)" in e.label(), (e.error, e.label())
        from eval_common.light_policy import LightPolicy
        _raises(lambda: LightPolicy(p), UnsupportedMemoryModel, "메모리 노드 모델은 지원하지 않음")
        fake = os.path.join(tmp, "learn_learn_learn", "model_v01")      # 메타데이터의 memory 키를 지운 13 차원 모델 -> 차원 검사로 거부
        os.makedirs(fake)
        for f in os.listdir(p):
            if f == "meta.json":
                continue
            os.symlink(os.path.join(p, f), os.path.join(fake, f))
        json.dump({k: v for k, v in meta.items() if k != "memory"}, open(os.path.join(fake, "meta.json"), "w"))
        inspect_model(fake)                                              # 메타데이터만으로는 통과
        msg2 = _raises(lambda: load_model(fake), UnsupportedMemoryModel, "메모리 노드 모델은 지원하지 않음")
    finally:
        shutil.rmtree(tmp)
    print(f"[e] memory-node model {os.path.relpath(p, ROOT)}: load_model / inspect_model / LightPolicy -> UnsupportedMemoryModel "
          f"({msg.split(' — ')[1][:40]}...), GUI '(cannot load)'; metadata key removed -> U-dim check "
          f"({msg2.split('(')[1][:40]}...); run list '{run_label.split('(')[-1].rstrip(')')}'; no components -> MissingMetadata")


def main():
    check_true_map()
    check_after_rescue()
    check_tie()
    check_no_memory_keys()
    check_memory_model_error()
    print("test_dup_chase: all ok")


if __name__ == "__main__":
    from training.catalog import register_all
    register_all()
    main()

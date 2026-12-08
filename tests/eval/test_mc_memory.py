"""main_mc 의 memory 해석 점검 (시뮬레이션 없음) — memory.enabled 는 모델 메타데이터 하나로 정한다.

    python -m tests.eval.test_mc_memory

임시 폴더에 실제 best 모델 (marl_models/best_model/learn_learn_learn/model_vXX 중 메타데이터에 memory 가 있는 것) 로 가짜 모델을
만든다 (best_model 은 건드리지 않음 — 읽기만): meta.json (memory · 가짜마다 다른 train_seed — 같은 학습 seed 모델 2 개는 main_mc 가
막음) 과 params.json (env_config.memory = {enabled, T_age, max_nodes 3} · 모델 옵션 memory) 은 새로 쓰고,
memory on 은 체크포인트를 심볼릭 링크로, memory false 는 체크포인트를 11 차원 그래프 모델로 새로 쓴다 (세 네트워크의 U 인코더
첫 층에서 linked · age 열을 뺀 가중치 — 지금 코드의 U 차원 검사를 그대로 통과).
[1] 메타데이터 memory.enabled 를 그대로 쓴다 (true / false 모델, false 는 name 꼬리 _nomem)
[2] name 의 _nomem 꼬리와 메타데이터가 다르면 ValueError (양방향)
[3] 한 방법의 학습 seed 모델끼리 memory 가 다르면 ValueError
[4] 메타데이터에 memory 가 없으면 ValueError (resolve_methods) · MissingMemory (require_memory, LightPolicy)
[5] methods 의 memory 키는 ValueError (없앤 설정)
[6] 메모리를 쓰는 모델의 학습 T_age · max_nodes 가 평가 env memory 값과 다르거나 (max_nodes) 없으면 ValueError (memory false 모델은
    비교 안 함)
[0] 구성요소 메타데이터가 없으면 (옛 모델 · run) MissingMetadata (IncompatibleModel) — 폴더 이름 · params.json 으로 추측하지 않음,
    GUI run 목록은 그 run 을 "unsupported (no metadata)" 로 표시 (모델 없이 점검 — best 모델이 없어도 실행)
[7] memory false 가짜 모델 = U 11 차원 가중치 (load_model 의 차원 검사 통과), LightPolicy 로 env 에서 한 step 실행
"""
import glob
import json
import os
import shutil
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _source():
    for p in sorted(glob.glob(os.path.join(ROOT, "marl_models/best_model/learn_learn_learn/model_v*")), reverse=True):
        meta = json.load(open(os.path.join(p, "meta.json")))
        if (meta.get("memory") or {}).get("enabled") is True:
            return p, meta
    return None, None


MEM_COLS = (10, 11)            # memory on U 특징의 linked · age 열 (env/role/graph_obs.py u_features)


def _nomem_checkpoint(src_dir, dst_dir):
    """src 체크포인트 폴더 (checkpoint_XXXXXX) 를 복사하면서 세 네트워크의 U 인코더 첫 층 (…gnn.enc.U.0.weight, (D, 13)) 에서 linked ·
    age 열을 뺀 (D, 11) 가중치로 바꾼다 (U 차원만 memory off 그래프에 맞춘 모델)."""
    import pickle

    import numpy as np
    os.makedirs(dst_dir)
    for f in os.listdir(src_dir):
        a, b = os.path.join(src_dir, f), os.path.join(dst_dir, f)
        if f.startswith("checkpoint-") and not f.endswith(".tune_metadata"):
            with open(a, "rb") as fh:
                outer = pickle.load(fh)
            inner = pickle.loads(outer["worker"])
            pol = inner["state"]["default_policy"]
            n = 0
            for k in list(pol):
                if k.endswith("gnn.enc.U.0.weight"):
                    w = np.asarray(pol[k])
                    assert w.shape[-1] == 13, (k, w.shape)
                    pol[k] = np.delete(w, MEM_COLS, axis=-1)
                    n += 1
            assert n == 3, n
            pol.pop("_optimizer_variables", None)               # 옵티마이저 상태 (shape 이 옛 가중치) — 실행에 쓰지 않음
            outer["worker"] = pickle.dumps(inner)
            with open(b, "wb") as fh:
                pickle.dump(outer, fh)
        else:
            shutil.copy2(a, b)


def _fake(tmp, src, meta, name, version, memory):
    """tmp/best_model/<name>/<version>: meta.json (memory = True / False / None (키 없음)) · params.json (memory 설정) 새로 쓰고, 체크포인트
    = src 링크 (memory on / None) 또는 11 차원 가중치로 새로 쓴 사본 (memory False)."""
    d = os.path.join(tmp, "best_model", name, version)
    os.makedirs(d)
    for f in os.listdir(src):
        a = os.path.join(src, f)
        if f in ("meta.json", "params.json", "params.pkl"):
            continue
        if memory is False and f.startswith("checkpoint_") and os.path.isdir(a):
            _nomem_checkpoint(a, os.path.join(d, f))
        else:
            os.symlink(a, os.path.join(d, f))
    params = json.load(open(os.path.join(src, "params.json")))
    on = memory is not False
    params["env_config"]["memory"] = dict(params["env_config"].get("memory") or {}, enabled=on, max_nodes=3)
    params.setdefault("model", {}).setdefault("custom_model_config", {})["memory"] = on
    json.dump(params, open(os.path.join(d, "params.json"), "w"))
    m = {k: v for k, v in meta.items() if k != "memory"}
    m["train_seed"] = 100 + len(glob.glob(os.path.join(tmp, "best_model", "*", "*")))   # 가짜 모델마다 다른 학습 seed
    if memory is not None:
        m["memory"] = {"enabled": memory}
    json.dump(m, open(os.path.join(d, "meta.json"), "w"))
    return d


def _raises(fn, text):
    try:
        fn()
    except ValueError as e:
        assert text in str(e), f"다른 에러: {e}"
        return str(e)
    raise AssertionError(f"ValueError ({text}) 가 나지 않음")


def check_missing_metadata():
    from eval_common.model_loader import IncompatibleModel, MissingMetadata, components_from_meta
    from gui.model_library import RunEntry
    try:
        components_from_meta(None, "marl_models/learn_llf_minpos_20260101_000000")
        raise AssertionError("MissingMetadata 가 나지 않음")
    except MissingMetadata as e:
        assert isinstance(e, IncompatibleModel) and "지원하지 않음" in str(e), e
    tmp = tempfile.mkdtemp(prefix="mc_meta_")
    try:
        old = os.path.join(tmp, "learn_llf_minpos_20260101_000000")       # 조합 이름 폴더 + params.json, run_meta.json 없음
        os.makedirs(os.path.join(old, "checkpoints"))
        json.dump({"env_config": {"components": {"role": "learn", "rescue": "llf", "explore": "minpos"}}},
                  open(os.path.join(old, "params.json"), "w"))
        label = RunEntry(old).label()
        assert "unsupported (no metadata)" in label, label
    finally:
        shutil.rmtree(tmp)
    print(f"[0] no component metadata -> MissingMetadata (not guessed from folder name / params.json); GUI run list: {label}")


def main():
    from eval_common.model_loader import MissingMemory, load_model, require_memory
    from mc_evaluation import compare
    check_missing_metadata()
    src, meta = _source()
    if src is None:
        print("test_mc_memory: skipped (memory 메타데이터가 있는 learn_learn_learn 모델 없음)")
        return
    tmp = tempfile.mkdtemp(prefix="mc_memory_")
    try:
        on = _fake(tmp, src, meta, "learn_learn_learn", "model_v01", True)
        on2 = _fake(tmp, src, meta, "learn_learn_learn", "model_v02", True)
        off = _fake(tmp, src, meta, "learn_learn_learn_nomem", "model_v01", False)
        none = _fake(tmp, src, meta, "learn_learn_learn", "model_v03", None)

        methods, pols, warn = compare.resolve_methods([
            {"name": "learn_learn_learn", "models": [on, on2]}, {"name": "learn_learn_learn_nomem", "models": [off]}])
        assert not warn, warn
        assert [(m["name"], m["memory"], m["n_models"]) for m in methods] == \
            [("learn_learn_learn", True, 2), ("learn_learn_learn_nomem", False, 1)], methods
        assert [p["memory"] for p in pols] == [True, True, False]
        print(f"[1] metadata memory used: {[(m['name'], m['memory']) for m in methods]}")

        e1 = _raises(lambda: compare.resolve_methods([{"name": "learn_learn_learn_nomem", "models": [on]}]), "_nomem 꼬리")
        e2 = _raises(lambda: compare.resolve_methods([{"name": "learn_learn_learn", "models": [off]}]), "_nomem 꼬리")
        print(f"[2] name tail vs metadata -> ValueError: {e1[:70]}... / {e2[:50]}...")

        e = _raises(lambda: compare.resolve_methods([{"name": "learn_learn_learn", "models": [on, off]}]), "학습 seed 모델끼리")
        print(f"[3] training seeds disagree -> ValueError: {e[:80]}...")

        e = _raises(lambda: compare.resolve_methods([{"name": "learn_learn_learn", "models": [none]}]), "memory.enabled 가 없음")
        spec = load_model(none)
        assert spec.memory_enabled is None and spec.combo is None
        try:
            require_memory(spec)
            raise AssertionError("MissingMemory 가 나지 않음")
        except MissingMemory:
            pass
        try:
            from eval_common.light_policy import LightPolicy
            LightPolicy(none)
            raise AssertionError("LightPolicy 가 memory 없는 모델을 받음")
        except MissingMemory:
            pass
        print(f"[4] missing metadata memory -> ValueError ({e[:60]}...), MissingMemory (require_memory, LightPolicy)")

        e = _raises(lambda: compare.resolve_methods([{"name": "learn_learn_learn", "memory": True, "models": [on]}]),
                    "memory 키는 없앰")
        print(f"[5] methods memory key -> ValueError: {e[:60]}...")

        t_train = pols[0]["t_age"]
        env = compare.eval_env_config()
        ok = {"T_age": t_train, "max_nodes": 3}
        compare.check_memory_cfg(pols, dict(env, memory=ok))
        e = _raises(lambda: compare.check_memory_cfg(pols[:2], dict(env, memory=dict(ok, T_age=t_train + 1))), "T_age")
        compare.check_memory_cfg(pols[2:], dict(env, memory=dict(ok, T_age=t_train + 1, max_nodes=5)))   # memory false 는 비교 안 함
        e2 = _raises(lambda: compare.check_memory_cfg(pols[:2], dict(env, memory=dict(ok, max_nodes=4))), "max_nodes")
        old = [dict(p, max_nodes=None) for p in pols[:2]]                                   # 상한 도입 전 학습 모델 (값 없음)
        e3 = _raises(lambda: compare.check_memory_cfg(old, dict(env, memory=ok)), "max_nodes")
        print(f"[6] T_age: train {t_train} == eval ok, != eval -> ValueError ({e[:60]}...); max_nodes 3 == eval ok, != eval "
              f"({e2[:50]}...) / missing (pre-cap model: {e3[:40]}...) -> ValueError; nomem not compared")

        import numpy as np
        from env.role.simulation import RoleSimulation
        from eval_common.light_policy import LightPolicy
        spec = load_model(off)
        w = [spec.weights[k].shape for k in spec.weights if k.endswith("gnn.enc.U.0.weight")]
        assert spec.memory_enabled is False and len(w) == 3 and all(x[-1] == 11 for x in w), w
        pol = LightPolicy(off, mode="greedy")
        run = pol.prepare(dict(env, memory=ok))
        assert run["memory"]["enabled"] is False and pol.model.net.memory is False
        sim = RoleSimulation(run)
        pol.seed(0)
        sim.random_state = np.random.RandomState(0)
        sim.reset()
        for _ in range(3):
            pol.step(sim)
        print(f"[7] nomem fake model: U encoder weights {w[0]} (11 columns) pass the load check; LightPolicy runs it "
              f"(model memory off, 3 env steps)")
    finally:
        shutil.rmtree(tmp)
    print("test_mc_memory: all ok")


if __name__ == "__main__":
    main()

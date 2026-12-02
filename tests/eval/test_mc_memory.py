"""main_mc 의 memory 해석 점검 (시뮬레이션 없음) — memory.enabled 는 모델 메타데이터 하나로 정한다.

    python -m tests.eval.test_mc_memory

임시 폴더에 실제 best 모델 (marl_models/best_model/learn_learn_learn/model_vXX 중 메타데이터에 memory 가 있는 것) 의 체크포인트 ·
params 를 심볼릭 링크로 두고 meta.json 만 바꾼 모델을 만든다 (best_model 은 건드리지 않음).
[1] 메타데이터 memory.enabled 를 그대로 쓴다 (true / false 모델, false 는 name 꼬리 _nomem)
[2] name 의 _nomem 꼬리와 메타데이터가 다르면 ValueError (양방향)
[3] 한 방법의 학습 seed 모델끼리 memory 가 다르면 ValueError
[4] 메타데이터에 memory 가 없으면 ValueError (resolve_methods) · MissingMemory (require_memory, LightPolicy)
[5] methods 의 memory 키는 ValueError (없앤 설정)
[6] 메모리를 쓰는 모델의 학습 T_age 가 평가 env memory.T_age 와 다르면 ValueError (memory false 모델은 비교 안 함)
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


def _fake(tmp, src, meta, name, version, memory):
    """tmp/best_model/<name>/<version>: src 의 파일 링크 + meta.json (memory = True / False / None (키 없음))."""
    d = os.path.join(tmp, "best_model", name, version)
    os.makedirs(d)
    for f in os.listdir(src):
        if f != "meta.json":
            os.symlink(os.path.join(src, f), os.path.join(d, f))
    m = {k: v for k, v in meta.items() if k != "memory"}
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


def main():
    from eval_common.model_loader import MissingMemory, load_model, require_memory
    from mc_evaluation import compare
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
        compare.check_t_age(pols, dict(env, memory={"T_age": t_train}))
        e = _raises(lambda: compare.check_t_age(pols[:2], dict(env, memory={"T_age": t_train + 1})), "T_age")
        compare.check_t_age(pols[2:], dict(env, memory={"T_age": t_train + 1}))        # memory false 모델은 비교 안 함
        print(f"[6] T_age: train {t_train} == eval ok, != eval -> ValueError ({e[:60]}...), nomem not compared")
    finally:
        shutil.rmtree(tmp)
    print("test_mc_memory: all ok")


if __name__ == "__main__":
    main()

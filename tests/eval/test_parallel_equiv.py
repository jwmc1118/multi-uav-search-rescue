"""병렬 평가 = 순차 평가 점검 (eval_common/parallel.py). CPU 만, ray 불필요.

    python -m tests.eval.test_parallel_equiv [--checkpoint <모델 폴더 · checkpoint_XXXXXX 폴더 또는 파일>] [--workers 4]

[1] main_mc 경로 (mc_evaluation.compare.run_parallel — 모델 없는 조합 llf_minpos · cbba_utility + marl_models/best_model 에서
    로드되고 main_mc 메모리 설정 검사 (check_memory_cfg — 학습 T_age · max_nodes = 평가 env) 를 통과하는 모델, 구조 할당 learn /
    llf / cbba 조합을 하나씩 (있으면), (정책 × seed) 작업), seed 0-9: workers = 1 과 workers = W 의 per_episode / timeseries 행이 완전히 같다
    (결정 시간 열 — infer_ms_per_uav · decision_ms · t_<단계>_ms 제외), 행 순서 = 정책 · seed 순
[2] 경량 정책 (LightPolicy) = ray CheckpointPolicy: seed 0-1 greedy 에서 지표 · 시계열 · 초기 상태 지문이 같다 (--skip-ray 로 생략)
--checkpoint 를 안 주면 [2] 는 marl_models/best_model 에서 지금 코드로 로드되는 가장 최근 모델. 로드되는 모델이 없으면 건너뛴다
(U 노드 차원이 다르거나 메타데이터가 없는 모델은 로드되지 않음).
"""
import argparse
import glob
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

def _timing(k):
    """결정 시간 열 (벽시계 — 실행마다 다름)."""
    return k in ("infer_ms_per_uav", "decision_ms") or (k.startswith("t_") and k.endswith("_ms"))


def _strip(rows):
    return [{k: v for k, v in r.items() if not _timing(k)} for r in rows]


def _same(a, b):
    """NaN 끼리는 같다고 본다."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x.keys() != y.keys():
            return False
        for k in x:
            u, v = x[k], y[k]
            if isinstance(u, float) and isinstance(v, float) and u != u and v != v:
                continue
            if u != v:
                return False
    return True


def _loadable_models():
    """marl_models/best_model 에서 지금 코드로 로드되는 model_vXX (메타데이터에 memory.enabled 가 있는 것, 최근 순)."""
    from eval_common.model_loader import load_model, require_memory
    out = []
    for p in sorted(glob.glob("marl_models/best_model/*/model_v*"), key=os.path.getmtime, reverse=True):
        try:
            require_memory(load_model(p))
            out.append(os.path.abspath(p))
        except Exception:
            continue
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-ray", action="store_true")
    args = ap.parse_args()
    found = _loadable_models()
    ckpt = os.path.abspath(args.checkpoint) if args.checkpoint else (found[0] if found else None)
    from eval_common.model_loader import inspect_model
    from mc_evaluation import compare as rc

    seeds = list(range(10))
    by_rescue = {}                                                    # 구조 할당 learn / llf / cbba 하나씩 (explore learn 우선)
    for p in found:
        spec = inspect_model(p)
        cur = by_rescue.get(spec.modes["rescue"])
        if cur is None or (spec.modes["explore"] == "learn" and inspect_model(cur).modes["explore"] != "learn"):
            by_rescue[spec.modes["rescue"]] = p
    base = rc.eval_env_config()
    items, excluded = [{"name": "llf_minpos"}, {"name": "cbba_utility"}], []
    for p in by_rescue.values():                                      # main_mc 이 평가할 수 있는 모델만 (메모리 설정 일치)
        it = {"name": inspect_model(p).combo, "models": [p]}
        try:
            rc.check_memory_cfg(rc.resolve_methods([it])[1], base)
            items.append(it)
        except ValueError as e:
            excluded.append(f"{it['name']} ({str(e)[:40]}...)")
    if excluded:
        print(f"[1] models excluded (main_mc memory check): {'; '.join(excluded)}")
    _, pols, warn = rc.resolve_methods(items)
    assert not warn, warn
    labels = [p["label"] for p in pols]
    a = rc.run_parallel(pols, seeds, 1, label="w=1")
    b = rc.run_parallel(pols, seeds, args.workers, label=f"w={args.workers}")
    assert _same(_strip(a[0]), _strip(b[0])) and a[2] == b[2], "per_episode 가 workers 수에 따라 다름"
    assert _same(a[1], b[1]), "timeseries 가 workers 수에 따라 다름"
    assert [(r["policy"], r["seed"]) for r in a[0]] == [(p, s) for p in labels for s in seeds]
    print(f"[1] main_mc path: workers 1 == {args.workers} ({', '.join(labels)}; {len(a[0])} episodes, {len(a[1])} timeseries rows)")

    if not ckpt:
        print("[2] skipped (no loadable model)")
    elif not args.skip_ray:
        from env.role.simulation import RoleSimulation
        from eval_common.checkpoint_policy import CheckpointPolicy
        from eval_common.model_loader import find_checkpoint
        from eval_common.episode import run_episode_detailed
        from eval_common.light_policy import LightPolicy
        heavy = CheckpointPolicy(find_checkpoint(ckpt), env_config=base, mode="greedy")
        light = LightPolicy(ckpt, mode="greedy")
        assert light.prepare(base) == heavy.env_config
        sim = RoleSimulation(heavy.env_config)
        for s in (0, 1):
            x, tx, gx = run_episode_detailed(sim, heavy, s)
            y, ty, gy = run_episode_detailed(sim, light, s)
            assert _same(_strip([x]), _strip([y])) and tx == ty and gx == gy, f"seed {s}: LightPolicy != CheckpointPolicy"
        heavy.trainer.stop()
        print("[2] LightPolicy == CheckpointPolicy (ray trainer), seeds 0-1 greedy")
    print("test_parallel_equiv: all ok")


if __name__ == "__main__":
    main()

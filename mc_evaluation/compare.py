"""Monte Carlo 비교 로직 (main_mc.py) — 같은 seed 집합에서 방법 (조합) 여러 개 + 짝 비교 + 시나리오 스윕.

    resolve_methods(items)     mc.yaml methods -> (방법 목록, 정책 목록, 경고). 방법 = {name (조합 이름), label, group, models} —
                               learn 이 없는 조합은 모델 없이, learn 이 있으면 models (학습 seed 별 모델 경로) 마다 정책 하나
                               (label "<name>#<학습 seed 번호>"). 모델 폴더에서 판별한 조합 이름이 name 과 다르면 ValueError, 없거나
                               로드할 수 없는 경로는 경고하고 건너뜀 (남은 모델이 없으면 그 방법을 건너뜀)
    run_env_config(policies)   실행 env_config (평가 yaml + 모델이 고정하는 관측 shape 키, FREE_KEYS 는 yaml 값) + 고정된 키 목록.
                               평가 env 의 max_targets 가 num_targets 상한보다 작으면 ValueError
    run_parallel(policies, seeds, workers, mode)   (정책 × seed) 작업을 한 워커 풀에서 병렬 실행 (eval_common/parallel.py,
                               경량 정책) -> per 행 (policy = label, 정책 · seed 순), step 별 시계열 행, 실제 env_config, 강제된 키.
                               같은 seed 의 초기 상태 지문 (맵 / depot / 조난자 / 골든타임) 이 정책마다 다르면 AssertionError
    run_env_summary(env, policies)   실제 실행 env 의 크기 · 조건 (rows, cols, max_targets, max_episode_len, d_max, s_max, UAV 수,
                               num_targets, target_golden_time) — 콘솔 · meta.json. s_max 가 모델 체크포인트 값과 다르면
                               "32 (checkpoint 16)" 처럼 둘 다
    eval_env_config(files)     평가 env = files (기본 mc_evaluation/config 의 env_mc → role_mc → task_mc.yaml) 를 합친 env_config
    aggregate(per, policies, metrics)   방법 · 평가 seed 별 행 (학습 seed 가 여러 개면 그 seed 의 학습 seed 평균) — 표 · 그림 · 짝 비교 입력
    train_seed_stats(per, policies, metrics)   학습 seed 가 2 개 이상인 방법: 학습 seed 별 (평가 seed 평균) 의 평균 · 표준편차
    summarize(rows, names, ...)    방법 · 지표별 평균, 표준편차, bootstrap 95% CI
    pair_stats(rows, pairs, metric, boot)   쌍 (A, B) 마다 seed 별 차이 A - B 의 평균 · bootstrap CI · 승 / 무 / 패 · Wilcoxon p
    factor_cells(rows)         role learn 조합의 rescue {greedy, cbba, learn} x explore {greedy, learn} 구조율 (없는 칸 None)
    progress_bins(ts, n_bins)  (정책, seed) 별 에피소드 진행률 (step / 에피소드 길이) 구간 값: 누적 발견율 · 구조율 = 구간 끝 값,
                               역할 비율 (EXPLORE / RESCUE / RETURN) = 구간 안 step 평균, 동시 추격 = 구간 안 합
    aggregate_progress(prog, policies)   진행률 구간 값을 방법 · seed 별로 (학습 seed 평균)
    progress_stats(rows, names, boot)    방법 · 구간별 seed 평균 · 표준편차 + bootstrap 95% CI
    SWEEP_PARAMS / sweep_env(base, param, value)   스윕 param -> 평가 env 키 (값을 쓸 수 없으면 SkipValue)
평가 env 는 모든 정책에 같다 (구성요소 모드 · role 순서만 정책마다). 모델은 가중치 · 구성요소 모드 · role 순서와 관측 shape 키 (SHAPE_KEYS + cluster.k_max,
eval_common/checkpoint_policy.py runtime_env_config) 에만 쓰고, 그 키가 평가 env 와 다르면 모델 값으로 고정 — 단 FREE_KEYS
(rows / cols / max_targets / max_episode_len / s_max, 모델 파라미터와 무관) 는 평가 yaml 값을 그대로 쓴다 (s_max 를 바꾸면
그리디 규칙의 후보 (victim_slots) 도 같이 바뀜). 모델끼리 고정 값이
다르면 같은 조건으로 비교할 수 없으므로 ValueError. 모델 없는 조합도 그 고정된 env 로 실행한다.
"""
import os

import numpy as np

from eval_common.stats import bootstrap_ci, diff_stats, mean_std
from training.config_loader import MC_FILES, load_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _abs(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def eval_env_config(files=MC_FILES):
    """평가 env_config = files (env → role → task 순) 를 training/config_loader.load_config 로 합친 값."""
    return load_config(files)["env_config"]


def resolve_methods(items):
    """mc.yaml methods [{name, label, group, models}] -> (methods [{name, label, group, modes, describe, models, n_models}],
    policies [{label, method, train_seed, path, free, combo, describe, model, iteration}], warnings)."""
    from eval_common.model_loader import combo_of_name, describe_components, load_model, rel
    names = [str(m["name"]) for m in items]
    dup = sorted({x for x in names if names.count(x) > 1})
    if dup:
        raise ValueError(f"methods name 중복: {dup}")
    methods, policies, warnings = [], [], []
    for m in items:
        name = str(m["name"])
        modes = combo_of_name(name)
        if modes is None:
            raise ValueError(f"{name}: 조합 이름이 아님 (<role>_<rescue>_<explore>[_rf|_id], eval_common/model_loader.py)")
        describe = describe_components({k: {"mode": v, "path": None} for k, v in modes.items()})
        if "learn" not in modes.values():
            pols = [{"label": f"{name}#0", "method": name, "train_seed": 0, "path": name, "free": True, "combo": name,
                     "describe": describe, "model": name, "iteration": None}]
        else:
            pols = []
            for k, path in enumerate(m.get("models") or []):
                p = _abs(os.path.expanduser(str(path)))
                if not os.path.exists(p):
                    warnings.append(f"{name}: 모델 경로가 없음 — {path} (건너뜀)")
                    continue
                try:
                    spec = load_model(p)
                except Exception as e:
                    warnings.append(f"{name}: 모델을 로드할 수 없음 — {path}: {str(e).splitlines()[0]} (건너뜀)")
                    continue
                if spec.combo != name:
                    raise ValueError(f"{name}: 모델 {path} 의 조합 (폴더에서 판별) 은 {spec.combo} — name 과 다름")
                pols.append({"label": f"{name}#{k}", "method": name, "train_seed": k, "path": p, "free": False,
                             "combo": spec.combo, "describe": spec.describe(), "model": rel(p), "iteration": spec.iteration})
            if not pols:
                warnings.append(f"{name}: 쓸 수 있는 모델이 없어 이 방법을 건너뜀")
                continue
        methods.append({"name": name, "label": str(m.get("label") or name), "group": str(m.get("group") or "-"),
                        "modes": modes, "describe": describe, "models": [q["model"] for q in pols], "n_models": len(pols)})
        policies += pols
    return methods, policies, warnings


def run_env_config(policies, env_config=None):
    """모든 정책이 쓸 실행 env_config + 모델 값으로 고정된 키 목록. env_config None = 평가 yaml (eval_env_config).
    모델이 있으면 FREE_KEYS 를 뺀 관측 shape 키를 체크포인트 값으로 고정 (모델끼리 다르면 ValueError).
    max_targets < num_targets 상한이면 ValueError (조난자 슬롯이 조용히 잘리지 않게)."""
    from eval_common.checkpoint_policy import FREE_KEYS, load_train_config, runtime_env_config
    from eval_common.model_loader import find_checkpoint
    env = env_config if env_config is not None else eval_env_config()
    env = dict(env, events=dict(env.get("events") or {}, log_dir=None))
    nt = env.get("num_targets")
    nt_max = max(nt) if isinstance(nt, (list, tuple)) else nt
    if nt_max and int(nt_max) > int(env["max_targets"]):
        raise ValueError(f"max_targets {env['max_targets']} < num_targets 상한 {nt_max} (num_targets {nt}) — 조난자 슬롯이 "
                         f"잘리지 않게 평가 env yaml 의 max_targets 를 {nt_max} 이상으로")
    run_env, warnings = None, []
    for p in policies:
        if not p["free"]:
            e, w = runtime_env_config(load_train_config(find_checkpoint(p["path"])).get("env_config", {}), env, FREE_KEYS)
            e = {k: v for k, v in e.items() if k not in ("components", "order")}
            if run_env is not None and e != run_env:
                raise ValueError(f"{p['label']}: 관측 shape 키가 다른 모델과 달라 같은 env 로 비교할 수 없음 ({'; '.join(w)})")
            run_env = e
            warnings += [f"{p['label']}: {x}" for x in w]
    return (run_env if run_env is not None else env), warnings


def run_parallel(policies, seeds, workers, mode="greedy", env_config=None, label="mc"):
    """(정책 × seed) 를 한 풀에서 실행 (env = run_env_config). 반환 (per_episode [policy, seed, 지표...], 시계열 [policy, seed,
    step, 누적 발견 · 구조율, 역할 비율], 실제 env_config, 강제된 키 목록).
    결과는 정책 (목록 순) · seed 순 (workers 수와 무관)."""
    from eval_common.checkpoint_policy import FREE_KEYS
    from eval_common.parallel import Task, run_tasks
    run_env, warnings = run_env_config(policies, env_config)
    labels = [p["label"] for p in policies]
    tasks = [Task(k, run_env, FREE_KEYS, s, True, (lab,)) for s in seeds for k, lab in enumerate(labels)]
    res = run_tasks({p["label"]: p["path"] for p in policies}, mode, tasks, workers, label)
    for s in seeds:
        sig = {x.sig for x in res if x.seed == s}
        assert len(sig) == 1, f"seed {s}: 정책마다 초기 상태가 다름 (맵 / 조난자 / 골든타임)"
    assert all(x.env_used == res[0].env_used for x in res), "정책마다 실행 env 가 다름"
    per = [r for x in res for r in x.per]
    ts = [r for x in res for r in x.ts]
    return per, ts, res[0].env_used, warnings


def run_env_summary(env, policies=()):
    """실제 실행 env 의 크기 · 조건 (yaml 값이 들어갔는지 확인용). d_max = 설정값 (null 이면 rows + cols).
    s_max 가 모델 체크포인트 값과 다르면 "32 (checkpoint 16)"."""
    from eval_common.checkpoint_policy import load_train_config
    from eval_common.model_loader import find_checkpoint
    s = int(env.get("s_max") or 16)
    ck = sorted({int(load_train_config(find_checkpoint(p["path"])).get("env_config", {}).get("s_max") or 16)
                 for p in policies if not p["free"]})
    return {"rows": env["rows"], "cols": env["cols"], "max_targets": env["max_targets"],
            "max_episode_len": env["max_episode_len"], "d_max": env.get("d_max") or env["rows"] + env["cols"],
            "s_max": s if ck in ([], [s]) else f"{s} (checkpoint {', '.join(map(str, ck))})",
            "n_uav": len(env.get("agents") or []), "num_targets": env.get("num_targets"),
            "target_golden_time": env.get("target_golden_time")}


def _by(rows, name):
    return {r["seed"]: r for r in rows if r["policy"] == name}


def _nanmean(v):
    v = np.asarray(v, float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def aggregate(per, policies, metrics):
    """per (정책 label 행) -> 방법 · 평가 seed 별 행 [{policy (= 방법 이름), seed, n_models, n_targets, 지표...}] — 학습 seed 가
    여러 개면 그 평가 seed 의 학습 seed 평균 (nan 제외). 방법 순서 = policies 순서."""
    method = {p["label"]: p["method"] for p in policies}
    groups = {}
    for r in per:
        groups.setdefault((method[r["policy"]], r["seed"]), []).append(r)
    names = list(dict.fromkeys(p["method"] for p in policies))
    out = []
    for name in names:
        for seed in sorted(s for n, s in groups if n == name):
            rs = groups[(name, seed)]
            row = {"policy": name, "seed": seed, "n_models": len(rs), "n_targets": rs[0]["n_targets"]}
            row.update({k: _nanmean([r[k] for r in rs]) for k in metrics})
            out.append(row)
    return out


def train_seed_stats(per, policies, metrics):
    """학습 seed 가 2 개 이상인 방법: {방법: {지표: (학습 seed 별 평가 seed 평균의 평균, 학습 seed 간 표준편차 (ddof 1))}}."""
    out = {}
    for name in dict.fromkeys(p["method"] for p in policies):
        labs = [p["label"] for p in policies if p["method"] == name]
        if len(labs) < 2:
            continue
        out[name] = {}
        for k in metrics:
            means = [_nanmean([r[k] for r in per if r["policy"] == lab]) for lab in labs]
            out[name][k] = (float(np.mean(means)), float(np.std(means, ddof=1)))
    return out


def summarize(rows, names, metrics, boot):
    """[{policy, metric, n, mean, std, ci_lo, ci_hi}] (지표 순 → 방법 순)."""
    out = []
    for m in metrics:
        for name in names:
            x = np.array([r[m] for r in _by(rows, name).values()], float)
            mu, sd = mean_std(x)
            lo, hi = bootstrap_ci(x, boot["n"], boot["alpha"], boot["seed"])
            out.append({"policy": name, "metric": m, "n": int(np.isfinite(x).sum()), "mean": mu, "std": sd, "ci_lo": lo,
                        "ci_hi": hi})
    return out


def pair_stats(rows, pairs, metric, boot):
    """[{a, b, metric, n, mean (A - B), ci_lo, ci_hi, win, tie, loss, p_wilcoxon (차이가 모두 0 이거나 scipy 가 없으면 nan)}]
    — 같은 평가 seed 의 차이 (eval_common/stats.py diff_stats, 승 = A 가 큼)."""
    out = []
    for a, b in pairs:
        ba, bb = _by(rows, a), _by(rows, b)
        d = [ba[s][metric] - bb[s][metric] for s in sorted(set(ba) & set(bb))]
        st = diff_stats(d, boot["n"], boot["alpha"], boot["seed"], higher_better=True)
        if st["win"] + st["loss"] == 0:                                # 차이가 모두 0
            st["p_wilcoxon"] = float("nan")
        out.append({"a": a, "b": b, "metric": metric, **st})
    return out


FACTOR_RESCUE, FACTOR_EXPLORE = ("greedy", "cbba", "learn"), ("greedy", "learn")


def factor_cells(rows, metric="rescue_rate"):
    """role learn 조합 (순서 꼬리 없는 이름) 의 {(rescue, explore): (평균, 표준편차) | None}."""
    names = {r["policy"] for r in rows}
    out = {}
    for rs in FACTOR_RESCUE:
        for ex in FACTOR_EXPLORE:
            name = f"learn_{rs}_{ex}"
            x = np.array([r[metric] for r in rows if r["policy"] == name], float) if name in names else None
            out[(rs, ex)] = mean_std(x) if x is not None and np.isfinite(x).any() else None
    return out


CUMULATIVE = ("cum_discover_rate", "cum_rescue_rate")
ROLES = ("role_explore", "role_rescue", "role_return")
SUMS = ("conflict_concurrent",)                    # 구간 안 합 (step 별 발생 수)


def progress_bins(ts, n_bins=10):
    """[{policy, seed, bin, progress (%), cum_*, role_*, conflict_concurrent}] — 구간 k = 진행률 ((k-1)/n, k/n] (에피소드 길이 =
    마지막 step)."""
    eps = {}
    for r in ts:
        eps.setdefault((r["policy"], r["seed"]), []).append(r)
    out = []
    for (pol, seed), rows in eps.items():
        rows.sort(key=lambda r: r["step"])
        L = rows[-1]["step"]
        for k in range(1, n_bins + 1):
            inb = [r for r in rows if (k - 1) * L < r["step"] * n_bins <= k * L]
            last = inb[-1] if inb else max((r for r in rows if r["step"] * n_bins <= k * L), key=lambda r: r["step"],
                                           default=rows[0])
            row = {"policy": pol, "seed": seed, "bin": k, "progress": 100.0 * k / n_bins}
            row.update({c: last[c] for c in CUMULATIVE})
            row.update({c: float(np.mean([r[c] for r in inb])) if inb else float("nan") for c in ROLES})
            row.update({c: int(sum(r[c] for r in inb)) for c in SUMS})
            out.append(row)
    return out


def aggregate_progress(prog, policies):
    """progress_bins 행 (policy = 정책 label) -> 방법 · seed · 구간 별 (학습 seed 평균)."""
    method = {p["label"]: p["method"] for p in policies}
    groups = {}
    for r in prog:
        groups.setdefault((method[r["policy"]], r["seed"], r["bin"]), []).append(r)
    out = []
    for (name, seed, k), rs in groups.items():
        row = {"policy": name, "seed": seed, "bin": k, "progress": rs[0]["progress"]}
        row.update({c: _nanmean([r[c] for r in rs]) for c in CUMULATIVE + ROLES + SUMS})
        out.append(row)
    return out


def progress_stats(rows, names, boot):
    """[{policy, bin, progress, n, <키>_mean / _std / _lo / _hi}] (방법 순 → 구간 순), seed 평균 · 표준편차 + bootstrap CI."""
    out = []
    for name in names:
        mine = [r for r in rows if r["policy"] == name]
        for k in sorted({r["bin"] for r in mine}):
            b = [r for r in mine if r["bin"] == k]
            row = {"policy": name, "bin": k, "progress": b[0]["progress"], "n": len(b)}
            for c in CUMULATIVE + ROLES + SUMS:
                x = np.array([r[c] for r in b], float)
                lo, hi = bootstrap_ci(x, boot["n"], boot["alpha"], boot["seed"])
                mu, sd = mean_std(x)
                row.update({f"{c}_mean": mu, f"{c}_std": sd, f"{c}_lo": lo, f"{c}_hi": hi})
            out.append(row)
    return out


# ---------------------------------------------------------------- 시나리오 스윕 (평가 전용)

class SkipValue(Exception):
    """스윕 값을 이 설정에서 쓸 수 없음 (경고하고 건너뜀)."""


SWEEP_PARAMS = {                     # 스윕 param -> 바꾸는 평가 env 키 (나머지는 평가 yaml = 학습 설정 그대로)
    "n_uav": "agents (UAV 목록 길이 — 첫 UAV 의 sensor_range / comm_range 를 복제)",
    "n_survivors": "num_targets (고정 수) + max_targets (값보다 작으면 값으로 — critic 슬롯, FREE_KEYS)",
    "golden_time_scale": "target_golden_time (min, max 를 배율로, 반올림) — 최댓값이 max_episode_len 을 넘으면 건너뜀",
    "comm_range": "agents[*].comm_range (모든 UAV)",
}


def sweep_env(base, param, value):
    """평가 env_config 사본에 스윕 값 하나를 넣는다. 쓸 수 없는 값이면 SkipValue (이유)."""
    env = dict(base)
    agents = [dict(a) for a in base["agents"]]
    if param == "n_uav":
        if int(value) < 1:
            raise SkipValue(f"n_uav {value} < 1")
        env["agents"] = [dict(agents[0]) for _ in range(int(value))]
    elif param == "n_survivors":
        if int(value) < 1:
            raise SkipValue(f"n_survivors {value} < 1")
        env["num_targets"] = int(value)
        env["max_targets"] = max(int(base["max_targets"]), int(value))
    elif param == "golden_time_scale":
        gt = base["target_golden_time"]
        gt = [int(round(g * float(value))) for g in (gt if isinstance(gt, (list, tuple)) else [gt, gt])]
        if max(gt) > int(base["max_episode_len"]):
            raise SkipValue(f"golden_time_scale {value}: 골든타임 최댓값 {max(gt)} > max_episode_len {base['max_episode_len']} "
                            f"(모델 내 greedy 재현의 us_slack 순서가 env 와 달라질 수 있음 — training/config_loader.py check_golden_time)")
        if min(gt) < 1:
            raise SkipValue(f"golden_time_scale {value}: 골든타임 최솟값 {min(gt)} < 1")
        env["target_golden_time"] = gt
    elif param == "comm_range":
        if float(value) <= 0:
            raise SkipValue(f"comm_range {value} <= 0")
        env["agents"] = [dict(a, comm_range=value) for a in agents]
    else:
        raise SkipValue(f"알 수 없는 스윕 param {param!r} — {list(SWEEP_PARAMS)}")
    return env

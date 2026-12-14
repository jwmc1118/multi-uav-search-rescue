"""Monte Carlo 비교 로직 (main_mc.py) — 같은 seed 집합에서 방법 (조합) 여러 개 + 짝 비교 + 시나리오 스윕.

    resolve_methods(items)     mc.yaml methods -> (방법 목록, 정책 목록, 경고). 방법 = {name (조합 이름), label, models} —
                               models (학습 seed 별 모델 경로) 마다 정책 하나 (label "<name>#<학습 seed 번호>"). learn 구성요소가 없는
                               조합 (llf_minpos · cbba_utility) 은 모델 없이 정책 하나 ("<name>#0", path None, memory None = env
                               기본값 — eval_common/light_policy.py RulePolicy), models 를 적으면 ValueError. memory (메모리 노드)
                               = 모델 메타데이터 memory.enabled 하나로 정한다 — 메타데이터에 없음 · 학습 seed 모델끼리 다름 · name 의
                               _nomem 꼬리와 다름은 ValueError. 모델 폴더에서 판별한 구성요소가 name 과 다르면 ValueError, 없거나
                               로드할 수 없는 경로는 경고하고 건너뜀 (남은 모델이 없으면 그 방법을 건너뜀)
    check_memory_cfg(policies, env) 메모리를 쓰는 모델의 학습 memory.T_age · memory.max_nodes 가 평가 env 값과 다르면 ValueError
    run_env_config(policies)   실행 env_config (평가 yaml + 모델이 고정하는 관측 shape 키, FREE_KEYS 는 yaml 값) + 고정된 키 목록.
                               평가 env 의 max_targets 가 num_targets 상한보다 작으면 ValueError, check_memory_cfg
    run_parallel(policies, seeds, workers, mode)   (정책 × seed) 작업을 한 워커 풀에서 병렬 실행 (eval_common/parallel.py,
                               경량 정책) -> per 행 (policy = label, 정책 · seed 순), step 별 시계열 행, 실제 env_config, 강제된 키.
                               같은 seed 의 초기 상태 지문 (맵 / depot / 조난자 / 골든타임) 이 정책마다 다르면 AssertionError
    run_env_summary(env, policies)   실제 실행 env 의 크기 · 조건 (rows, cols, max_targets, max_episode_len, d_max, s_max, UAV 수,
                               num_targets, target_golden_time) — 콘솔 · meta.json. s_max 가 모델 체크포인트 값과 다르면
                               "32 (checkpoint 16)" 처럼 둘 다
    eval_env_config(files)     평가 env = files (기본 mc_evaluation/config 의 env_mc → role_mc → task_mc.yaml) 를 합친 env_config
    aggregate(per, policies, metrics)   방법 · 평가 seed 별 행 (학습 seed 가 여러 개면 그 seed 의 학습 seed 평균) — 표 · 그림 · 짝 비교 입력
    resolve_comparisons(items, declared, methods)   mc.yaml comparisons 검사 · 해석 (methods 에 없는 이름 · 모르는 그림 · 비교 밖
                               짝은 ValueError, 모델이 없어 건너뛴 방법은 경고하고 그 비교에서 뺌)
    train_seed_means(per, policies, metric)   방법 -> 학습 seed 별 (평가 seed 평균) 값 목록 (모델 없는 방법은 값 하나)
    train_seed_std(means, method)  학습 seed 간 표준편차 (모델 2 개 이상만, 아니면 None)
    summarize(rows, names, ...)    방법 · 지표별 평균, 표준편차, bootstrap 95% CI
    pair_stats(rows, pairs, metrics, boot)   쌍 (A, B) · 지표마다 평가 seed 별 차이 A - B 의 평균 · bootstrap CI · 승 / 무 / 패 (A 가
                               좋은 쪽, paper_style.BETTER) · Wilcoxon p
    train_pair_stats(...)      학습 seed 단위 비교: 학습 seed 별 평균끼리 Welch t 95% CI, A 의 가장 나쁜 seed 가 B 의 가장 좋은 seed
                               보다 좋은가 — 모델 없는 방법 = 상수 (분산 0), 모델 1 개 방법이 있으면 None
    progress_bins(ts, n_bins)  (정책, seed) 별 에피소드 진행률 (step / 에피소드 길이) 구간 값: 누적 발견율 · 구조율 = 구간 끝 값,
                               역할 비율 (EXPLORE / RESCUE / RETURN) = 구간 안 step 평균, 동시 추격 = 구간 안 합
    aggregate_progress(prog, policies)   진행률 구간 값을 방법 · seed 별로 (학습 seed 평균)
    progress_stats(rows, names, boot)    방법 · 구간별 seed 평균 · 표준편차 + bootstrap 95% CI
    SWEEP_PARAMS / sweep_env(base, param, value)   스윕 param -> 평가 env 키 (값을 쓸 수 없으면 SkipValue)
평가 env 는 모든 정책에 같다 (구성요소 모드 · memory.enabled 만 정책마다 — 모델 메타데이터). 모델은 가중치 · 구성요소 모드 · memory 와 관측 shape 키 (SHAPE_KEYS + cluster.k_max,
eval_common/checkpoint_policy.py runtime_env_config) 에만 쓰고, 그 키가 평가 env 와 다르면 모델 값으로 고정 — 단 FREE_KEYS
(rows / cols / max_targets / max_episode_len / s_max, 모델 파라미터와 무관) 는 평가 yaml 값을 그대로 쓴다 (s_max 를 바꾸면
구조 할당 후보 (victim_slots) 도 같이 바뀜). 모델끼리 고정 값이 다르면 같은 조건으로 비교할 수 없으므로 ValueError.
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
    """mc.yaml methods [{name, label, models}] -> (methods [{name, label, no_model, memory, modes, describe, models,
    n_models}], policies [{label, method, model_index (방법 안 모델 번호), train_seed (모델 메타데이터 학습 seed, 없으면 None),
    seed_label, path, memory, combo, describe, model, iteration, t_age, max_nodes}], warnings). 한 방법의 models 에 train_seed 가 같은 모델이 둘
    이상이면 경고 (seed 미기록끼리는 제외).
    memory = 모델 메타데이터 memory.enabled 하나로 정한다 — 메타데이터에 없거나, 학습 seed 모델끼리 다르거나, name 의 _nomem 꼬리와
    다르면 ValueError. 메모리를 쓰는 모델의 t_age · max_nodes = 학습 때 memory.T_age · memory.max_nodes (params.json env_config,
    run_env_config 가 평가 값과 비교 — 없으면 None).
    모델 없는 조합 (needs_model False): models 키가 있으면 ValueError, 정책 하나 {label "<name>#0", path None, rule True,
    memory None} — memory 는 실행 env 값 (행동과 무관), 방법의 memory 도 None."""
    from env.role.simulation import t_age_of
    from eval_common.model_loader import (combo_name, combo_of_name, describe_components, load_model, memory_of_name,
                                          needs_model, rel)
    methods, policies, warnings = [], [], []
    for m in items:
        name = str(m["name"])
        if "memory" in m:
            raise ValueError(f"{name}: methods 의 memory 키는 없앰 — memory 는 모델 메타데이터 값 (이름 꼬리 _nomem)")
        if "group" in m:
            raise ValueError(f"{name}: methods 의 group 키는 없앰 — 순서 = methods 순서, 색 = mc.yaml style")
        modes = combo_of_name(name)
        if modes is None:
            raise ValueError(f"{name}: 조합 이름이 아님 (learn_<rescue>_<explore>[_nomem] / <llf|cbba>_<explore>[_nomem], "
                             f"eval_common/model_loader.py)")
        if name in [x["name"] for x in methods]:
            raise ValueError(f"methods name 중복: {name}")
        describe = describe_components({k: {"mode": v, "path": None} for k, v in modes.items()})
        if not needs_model(modes):
            if "models" in m:
                raise ValueError(f"{name}: learn 구성요소가 없는 조합 (모델 없이 실행) — models 를 적지 않는다")
            policies.append({"label": f"{name}#0", "method": name, "model_index": 0, "train_seed": None,
                             "seed_label": "no model", "path": None, "rule": True,
                             "memory": None, "combo": name, "describe": describe + " (no model)", "model": "(no model)",
                             "iteration": None, "t_age": None, "max_nodes": None})
            methods.append({"name": name, "label": str(m.get("label") or name), "no_model": True,
                            "memory": None, "modes": modes, "describe": describe, "models": ["(no model)"],
                            "train_seeds": ["no model"], "n_models": 1})
            continue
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
            if spec.memory_enabled is None:
                raise ValueError(f"{name}: 모델 {path} 의 메타데이터 (meta.json / run_meta.json) 에 memory.enabled 가 없음")
            if spec.modes != modes:
                raise ValueError(f"{name}: 모델 {path} 의 구성요소 (폴더 · 메타데이터에서 판별) 는 "
                                 f"{combo_name(spec.modes)} — name 과 다름")
            mem_cfg = (spec.train_cfg.get("env_config") or {}).get("memory") or {}
            pols.append({"label": f"{name}#{k}", "method": name, "model_index": k, "train_seed": spec.train_seed,
                         "seed_recorded": spec.seed_recorded, "seed_label": spec.seed_label, "path": p,
                         "memory": spec.memory_enabled, "combo": spec.combo, "describe": spec.describe(), "model": rel(p),
                         "iteration": spec.iteration,
                         "t_age": t_age_of(spec.train_cfg.get("env_config") or {}) if spec.memory_enabled else None,
                         "max_nodes": mem_cfg.get("max_nodes") if spec.memory_enabled else None})
        if not pols:
            warnings.append(f"{name}: 쓸 수 있는 모델이 없어 이 방법을 건너뜀")
            continue
        seen = {}
        for q in pols:
            if q["seed_recorded"]:
                seen.setdefault(q["train_seed"], []).append(q["model"])
        for sd, ms in seen.items():
            if len(ms) > 1:
                warnings.append(f"{name}: train_seed {sd} 가 같은 모델 {len(ms)} 개 — {', '.join(ms)} (학습 seed 로 구분되지 않음)")
        mems = sorted({q["memory"] for q in pols})
        if len(mems) > 1:
            raise ValueError(f"{name}: 학습 seed 모델끼리 메타데이터 memory.enabled 가 다름 — "
                             + ", ".join(f"{q['model']} {q['memory']}" for q in pols))
        memory = mems[0]
        if memory != memory_of_name(name):
            raise ValueError(f"{name}: 이름의 _nomem 꼬리 ({'없음' if memory_of_name(name) else '있음'}) 와 모델 메타데이터 "
                             f"memory.enabled {memory} 가 다름 ({', '.join(q['model'] for q in pols)})")
        methods.append({"name": name, "label": str(m.get("label") or name), "no_model": False,
                        "memory": memory, "modes": modes, "describe": describe, "models": [q["model"] for q in pols],
                        "train_seeds": [q["seed_label"] for q in pols], "n_models": len(pols)})
        policies += pols
    return methods, policies, warnings


FIGURES = ("paired_bar", "explored_bar", "roles", "cumulative", "expire_cause", "conflict")   # comparisons figures 에 쓸 수 있는 그림 (mc_evaluation/plots.py)


def resolve_comparisons(items, declared, methods):
    """mc.yaml comparisons [{id, title, methods, pairs, table, figures}] -> ([{id, title, methods (실행된 방법만), pairs, table,
    figures}], 경고). declared = mc.yaml methods 의 이름 전부, methods = resolve_methods 가 실행하는 방법. ValueError: id 없음 · 중복,
    declared 에 없는 이름, 비교의 methods 밖의 짝, 모르는 그림. 모델이 없어 건너뛴 방법은 경고하고 그 비교 · 짝에서 뺀다."""
    ran = {m["name"] for m in methods}
    out, warnings, ids = [], [], set()
    for c in items or []:
        cid = str(c.get("id") or "")
        if not cid or cid in ids:
            raise ValueError(f"comparisons: id 가 없거나 중복 ({cid!r})")
        ids.add(cid)
        names = [str(n) for n in c.get("methods") or []]
        pairs = [tuple(str(x) for x in pr) for pr in c.get("pairs") or []]
        unknown = [n for n in names + [x for pr in pairs for x in pr] if n not in declared]
        if unknown:
            raise ValueError(f"comparisons.{cid}: methods 에 없는 이름 {sorted(set(unknown))}")
        bad = [pr for pr in pairs if len(pr) != 2 or pr[0] == pr[1] or any(x not in names for x in pr)]
        if bad:
            raise ValueError(f"comparisons.{cid}: 짝 {bad} — 두 방법, 서로 다르고 그 비교의 methods 안")
        figs = [str(f) for f in c.get("figures") or []]
        if set(figs) - set(FIGURES):
            raise ValueError(f"comparisons.{cid}: 모르는 그림 {sorted(set(figs) - set(FIGURES))} — {list(FIGURES)}")
        if {"paired_bar", "explored_bar"} & set(figs) and not pairs:
            raise ValueError(f"comparisons.{cid}: paired_bar · explored_bar 는 pairs 가 필요")
        skip = [n for n in names if n not in ran]
        if skip:
            warnings.append(f"comparisons.{cid}: 실행하지 않은 방법 {skip} 을 빼고 비교 (그 방법이 든 짝도 뺌)")
        out.append({"id": cid, "title": str(c.get("title") or cid), "methods": [n for n in names if n in ran],
                    "pairs": [pr for pr in pairs if pr[0] in ran and pr[1] in ran],
                    "table": [str(k) for k in c.get("table") or []], "figures": figs})
    return out, warnings


def check_memory_cfg(policies, env, mem_rule=None):
    """메모리를 쓰는 정책의 학습 메모리 설정 (모델 params.json env_config.memory) 이 평가 env 와 다르거나 없으면 ValueError.
    memory false 정책은 메모리 노드가 없으므로 비교하지 않는다. mem_rule (scale) = (항목, 학습 값) -> 기대값 (학습 값 x 그 항목의 scale
    규칙) — 그 값과 비교 (일반 평가는 None = 학습 값 그대로).
        T_age      메모리 노드 age 특징의 정규화
        max_nodes  그래프 메모리 노드 상한 (상한 도입 전 모델은 값이 없어 에러)."""
    from env.role.simulation import MEMORY_DEFAULTS, t_age_of
    mem = env.get("memory") or {}
    t_eval = t_age_of(env)
    n_eval = mem.get("max_nodes", MEMORY_DEFAULTS["max_nodes"])
    rule = mem_rule or (lambda item, v: v)
    tag = " (x scale 규칙)" if mem_rule else ""
    used = [p for p in policies if p.get("memory")]
    bad = [f"{p['label']} ({p['model']}) T_age {p['t_age']}" for p in used
           if p.get("t_age") is None or float(rule("T_age", p["t_age"])) != float(t_eval)]
    if bad:
        raise ValueError(f"학습 T_age{tag} 가 평가 env memory.T_age {t_eval} 와 다르거나 없음: {'; '.join(bad)}")
    bad = [f"{p['label']} ({p['model']}) max_nodes {p.get('max_nodes')}" for p in used
           if p.get("max_nodes") is None or int(rule("max_nodes", p["max_nodes"])) != int(n_eval)]
    if bad:
        raise ValueError(f"학습 memory.max_nodes{tag} 가 평가 env memory.max_nodes {n_eval} 와 다르거나 없음 (상한 도입 전 모델은 "
                         f"새로 학습): {'; '.join(bad)}")


def run_env_config(policies, env_config=None, mem_rule=None):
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
    from eval_common.parallel import strip_policy_keys
    check_memory_cfg(policies, env, mem_rule)
    run_env, warnings = None, []
    for p in policies:
        if p["path"] is None:                                  # 모델 없는 조합: 고정할 관측 shape 키 없음
            continue
        e, w = runtime_env_config(load_train_config(find_checkpoint(p["path"])).get("env_config", {}), env, FREE_KEYS)
        e = strip_policy_keys(e)
        if run_env is not None and e != run_env:
            raise ValueError(f"{p['label']}: 관측 shape 키가 다른 모델과 달라 같은 env 로 비교할 수 없음 ({'; '.join(w)})")
        run_env = e
        warnings += [f"{p['label']}: {x}" for x in w]
    return (run_env if run_env is not None else env), warnings


def run_parallel(policies, seeds, workers, mode="greedy", env_config=None, label="mc", events=False, mem_rule=None):
    """(정책 × seed) 를 한 풀에서 실행 (env = run_env_config). 반환 (per_episode [policy, seed, 지표...], 시계열 [policy, seed,
    step, 누적 발견 · 구조율, 역할 비율], 실제 env_config, 강제된 키 목록, 이벤트 행 (events = True 면 재결정 이벤트마다 단계별
    결정 시간 — eval_common/episode.py event_log, 아니면 [])). mem_rule = check_memory_cfg (scale).
    결과는 정책 (목록 순) · seed 순 (workers 수와 무관)."""
    from eval_common.checkpoint_policy import FREE_KEYS
    from eval_common.parallel import Task, run_tasks
    run_env, warnings = run_env_config(policies, env_config, mem_rule)
    labels = [p["label"] for p in policies]
    tasks = [Task(k, run_env, FREE_KEYS, s, True, events, (lab,)) for s in seeds for k, lab in enumerate(labels)]
    res = run_tasks({p["label"]: p["path"] if p["path"] is not None else {"rule": p["combo"]} for p in policies}, mode, tasks,
                    workers, label)
    for s in seeds:
        sig = {x.sig for x in res if x.seed == s}
        assert len(sig) == 1, f"seed {s}: 정책마다 초기 상태가 다름 (맵 / 조난자 / 골든타임)"
    assert all(x.env_used == res[0].env_used for x in res), "정책마다 실행 env 가 다름"
    per = [r for x in res for r in x.per]
    ts = [r for x in res for r in x.ts]
    ev = [r for x in res for r in x.events]
    return per, ts, res[0].env_used, warnings, ev


def run_env_summary(env, policies=()):
    """실제 실행 env 의 크기 · 조건 (yaml 값이 들어갔는지 확인용). d_max = 설정값 (null 이면 rows + cols).
    s_max 가 모델 체크포인트 값과 다르면 "32 (checkpoint 16)"."""
    from eval_common.checkpoint_policy import load_train_config
    from eval_common.model_loader import find_checkpoint
    s = int(env.get("s_max") or 16)
    ck = sorted({int(load_train_config(find_checkpoint(p["path"])).get("env_config", {}).get("s_max") or 16)
                 for p in policies if p["path"] is not None})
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


def train_seed_means(per, policies, metric):
    """{방법: [학습 seed 별 평가 seed 평균]} (nan 제외 평균, 정책 순서). 모델 없는 방법은 값 하나 (학습 seed 없음 — 상수)."""
    out = {}
    for p in policies:
        x = _nanmean([r[metric] for r in per if r["policy"] == p["label"]])
        out.setdefault(p["method"], []).append(x)
    return out


def train_seed_std(means, method):
    """학습 seed 간 표준편차 (ddof 1) — 모델 2 개 이상인 방법만, 아니면 None (모델 없음 · 모델 1 개)."""
    x = np.asarray(means, float)
    x = x[np.isfinite(x)]
    return float(x.std(ddof=1)) if not method["no_model"] and len(x) >= 2 else None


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


def pair_stats(rows, pairs, metrics, boot):
    """[{a, b, metric, n, mean (A - B), ci_lo, ci_hi, win, tie, loss, p_wilcoxon (차이가 모두 0 이거나 scipy 가 없으면 nan)}] (쌍 순 →
    지표 순) — 같은 평가 seed 의 차이 (eval_common/stats.py diff_stats). 승 = A 가 좋은 쪽 (paper_style.BETTER, 방향이 없는 지표는
    A 가 큼)."""
    from eval_common.paper_style import BETTER
    out = []
    for a, b in pairs:
        ba, bb = _by(rows, a), _by(rows, b)
        for metric in metrics:
            d = [ba[s][metric] - bb[s][metric] for s in sorted(set(ba) & set(bb))]
            st = diff_stats(d, boot["n"], boot["alpha"], boot["seed"], higher_better=BETTER.get(metric, 1) > 0)
            if st["win"] + st["loss"] == 0:                            # 차이가 모두 0
                st["p_wilcoxon"] = float("nan")
            out.append({"a": a, "b": b, "metric": metric, **st})
    return out


def train_pair_stats(means_a, means_b, method_a, method_b, metric, alpha=0.05):
    """학습 seed 단위 비교 (A - B). means_* = 학습 seed 별 평균 (train_seed_means). 모델 없는 방법 = 상수 (값 하나, 분산 0 — Welch 식에서
    그 항 0, 자유도는 다른 쪽 n - 1). 반환 None (모델 1 개인 방법이 있음 · 둘 다 모델 없음) 또는 {n_a, n_b, mean, lo, hi (Welch t
    95% CI), separated (A 의 가장 나쁜 seed 가 B 의 가장 좋은 seed 보다 좋음, 좋은 방향 = paper_style.BETTER — 방향이 없으면 None)}."""
    from eval_common.paper_style import BETTER
    from eval_common.stats import welch_ci
    a = np.asarray(means_a, float)
    b = np.asarray(means_b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if any(not m["no_model"] and len(x) < 2 for m, x in ((method_a, a), (method_b, b))) or \
            (method_a["no_model"] and method_b["no_model"]) or not len(a) or not len(b):
        return None
    mean, lo, hi = welch_ci(a, None if method_a["no_model"] else a, b, None if method_b["no_model"] else b, alpha)
    d = BETTER.get(metric)
    sep = None if d is None else bool(min(d * a) > max(d * b))
    return {"n_a": len(a), "n_b": len(b), "mean": mean, "lo": lo, "hi": hi, "separated": sep}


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
                            f"(에피소드 안에 마감이 오지 않는 생존자 — 관측 s_tau 를 1 에서 자름)")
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


def train_value(param, train_env, eval_env):
    """스윕 param 의 학습 조건 값 (학습 모델 메타데이터 env_config) — 숫자 하나 또는 범위 (lo, hi), 알 수 없으면 None.
    n_uav = agents 길이, n_survivors = num_targets ([min, max] 면 범위), comm_range = agents[*].comm_range (UAV 마다 다르면 범위),
    golden_time_scale = 학습 target_golden_time / 평가 target_golden_time (min · max 배율이 다르면 범위)."""
    def rng(xs):
        xs = sorted({float(x) for x in xs})
        return xs[0] if len(xs) == 1 else (xs[0], xs[-1])
    try:
        if param == "n_uav":
            return float(len(train_env["agents"]))
        if param == "n_survivors":
            v = train_env["num_targets"]
            return rng(v if isinstance(v, (list, tuple)) else [v])
        if param == "comm_range":
            return rng([a["comm_range"] for a in train_env["agents"]])
        if param == "golden_time_scale":
            two = lambda g: list(g) if isinstance(g, (list, tuple)) else [g, g]
            tr, ev = two(train_env["target_golden_time"]), two(eval_env["target_golden_time"])
            return rng([round(t / e, 6) for t, e in zip(tr, ev)])
    except (KeyError, TypeError, ZeroDivisionError):
        return None
    return None


def train_values(param, policies, eval_env):
    """param 의 학습 조건 값 목록 (정책들의 모델 메타데이터, 중복 제거, 모델 없는 정책 제외)."""
    from eval_common.model_loader import load_model
    out = []
    for p in policies:
        if p["path"] is None:
            continue
        v = train_value(param, load_model(p["path"]).train_cfg.get("env_config") or {}, eval_env)
        if v is not None and v not in out:
            out.append(v)
    return out


SCALE_ITEMS = ("n_uav", "num_targets", "max_targets", "rows", "cols", "target_golden_time", "max_episode_len", "comm_range",
               "sensor_range", "capacity", "s_max", "k_max", "T_age", "max_nodes", "d_max", "n_hop")   # mc.yaml scale.rules 항목 (모두 필요)
SCALE_RULES = ("k", "sqrt", "none", "max")                  # max = n_hop 전용 (n_uav - 1: 연결된 UAV 전부가 한 hop 범위)


def check_scale_rules(rules):
    """scale.rules 검사 — SCALE_ITEMS 가 모두 있고 그 밖의 항목이 없으며, 값은 SCALE_RULES, max 는 n_hop 만. 아니면 ValueError."""
    rules = dict(rules or {})
    missing, extra = [k for k in SCALE_ITEMS if k not in rules], sorted(set(rules) - set(SCALE_ITEMS))
    if missing or extra:
        raise ValueError("scale.rules: " + "; ".join(([f"빠진 항목 {missing}"] if missing else []) +
                                                      ([f"모르는 항목 {extra}"] if extra else [])) + f" — {list(SCALE_ITEMS)}")
    bad = {k: v for k, v in rules.items() if v not in SCALE_RULES}
    if bad:
        raise ValueError(f"scale.rules: 모르는 규칙 {bad} — {list(SCALE_RULES)}")
    bad = [k for k, v in rules.items() if v == "max" and k != "n_hop"]
    if bad:
        raise ValueError(f"scale.rules: max 는 n_hop 전용 — {bad}")
    return rules


def scale_factor(rule, k):
    import math
    return {"k": float(k), "sqrt": math.sqrt(float(k)), "none": 1.0}[rule]


def scale_value(v, f):
    """기준값 v x 배율 f — 정수 기준값은 반올림 (최솟값 1), 실수는 그대로, 범위 [min, max] 는 양끝에 각각."""
    if isinstance(v, (list, tuple)):
        return [scale_value(x, f) for x in v]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"scale: 숫자가 아닌 기준값 {v!r}")
    return max(1, int(round(v * f))) if isinstance(v, int) else float(v) * f


def scale_bases(policies):
    """학습 모델 메타데이터의 기준값 {d_max, T_age, max_nodes} — d_max = 학습 env_config.d_max (null 이면 학습 rows + cols, 모든 모델),
    T_age · max_nodes = 학습 memory.T_age · memory.max_nodes (메모리를 쓰는 모델). 모델끼리 다르면 ValueError, 해당 모델이 없으면 None."""
    from eval_common.model_loader import load_model
    from env.role.simulation import t_age_of
    d, t, mn = {}, {}, {}
    for p in policies:
        if p["path"] is None:
            continue
        e = load_model(p["path"]).train_cfg.get("env_config") or {}
        d.setdefault(int(e.get("d_max") or (int(e["rows"]) + int(e["cols"]))), []).append(p["model"])
        if p.get("memory"):
            t.setdefault(int(t_age_of(e)), []).append(p["model"])
            n = (e.get("memory") or {}).get("max_nodes")
            if n is not None:
                mn.setdefault(int(n), []).append(p["model"])
    for name, v in (("d_max", d), ("T_age", t), ("max_nodes", mn)):
        if len(v) > 1:
            raise ValueError(f"scale: 학습 모델끼리 {name} 가 다름 — {v}")
    first = lambda v: next(iter(v)) if v else None
    return {"d_max": first(d), "T_age": first(t), "max_nodes": first(mn)}


def scale_env(base, k, rules, bases):
    """면적 배율 k 의 평가 env (zero-shot) — 항목마다 rules (k = 기준 x k, sqrt = 기준 x √k, none = 그대로, max = n_hop 전용 n_uav - 1).
    기준값 = 평가 env (base), 단 d_max · T_age · max_nodes 는 학습 모델 메타데이터 (bases, 없으면 평가 env 값). UAV = 첫 UAV 설정 복제 (sweep
    n_uav 와 같음) 후 comm_range · sensor_range. 골든타임 최댓값 > max_episode_len 이면 SkipValue, max_targets 는 num_targets 상한 이상.
    반환 (env, 실제 값 {항목: 값})."""
    from env.role.simulation import CLUSTER_DEFAULTS, MEMORY_DEFAULTS, t_age_of
    if float(k) <= 0:
        raise SkipValue(f"scale {k} <= 0")
    f = {it: None if rules[it] == "max" else scale_factor(rules[it], k) for it in SCALE_ITEMS}
    a0 = dict(base["agents"][0])
    cl, mem = dict(base.get("cluster") or {}), dict(base.get("memory") or {})
    ref = {"n_uav": len(base["agents"]), "num_targets": base["num_targets"], "max_targets": int(base["max_targets"]),
           "rows": base["rows"], "cols": base["cols"], "target_golden_time": base["target_golden_time"],
           "max_episode_len": int(base["max_episode_len"]), "comm_range": a0["comm_range"], "sensor_range": a0["sensor_range"],
           "capacity": base["capacity"], "s_max": int(base.get("s_max") or 16),
           "k_max": int(cl.get("k_max", CLUSTER_DEFAULTS["k_max"])),
           "T_age": bases.get("T_age") or int(t_age_of(base)),
           "max_nodes": bases.get("max_nodes") or int(mem.get("max_nodes", MEMORY_DEFAULTS["max_nodes"])),
           "d_max": bases.get("d_max") or int(base.get("d_max") or (base["rows"] + base["cols"])), "n_hop": int(base["n_hop"])}
    val = {it: scale_value(ref[it], f[it]) for it in SCALE_ITEMS if it != "n_hop"}
    val["n_hop"] = max(1, val["n_uav"] - 1) if rules["n_hop"] == "max" else scale_value(ref["n_hop"], f["n_hop"])
    nmax = max(val["num_targets"]) if isinstance(val["num_targets"], list) else val["num_targets"]
    val["max_targets"] = max(val["max_targets"], nmax)
    gmax = max(val["target_golden_time"]) if isinstance(val["target_golden_time"], list) else val["target_golden_time"]
    if gmax > val["max_episode_len"]:
        raise SkipValue(f"scale {k}: 골든타임 최댓값 {gmax} > max_episode_len {val['max_episode_len']}")
    env = dict(base)
    env["agents"] = [dict(a0, comm_range=val["comm_range"], sensor_range=val["sensor_range"]) for _ in range(val["n_uav"])]
    for it in ("num_targets", "max_targets", "rows", "cols", "target_golden_time", "max_episode_len", "capacity", "s_max",
               "d_max", "n_hop"):
        env[it] = val[it]
    env["cluster"] = dict(cl, k_max=val["k_max"])
    same = mem.get("T_age") is None and val["T_age"] == val["max_episode_len"]   # null 이 풀리는 값과 같으면 null 유지 (k = 1 == 평가 env)
    env["memory"] = dict(mem, T_age=None if same else val["T_age"], max_nodes=val["max_nodes"])
    return env, val


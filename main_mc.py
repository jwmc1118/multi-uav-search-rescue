"""Monte Carlo 비교 평가 진입점 — mc_evaluation/config/mc.yaml 의 비교 (comparisons) 들을 같은 평가 seed 집합에서.

    python main_mc.py                                   # mc.yaml methods 를 한 번 실행 -> 비교마다 표 · 그림, 평가 seed
                                                        #   seed_start .. seed_start + n_seeds - 1 (기본 · sweep · scale · timing 공통)
    python main_mc.py --n_seeds 3 --tag quick --workers 8
    python main_mc.py --sweep                           # mc.yaml sweep 만 (param 마다 값 · 방법 목록, 구조율)
    python main_mc.py --timing [--tag name]             # mc.yaml timing: 결정 시간 측정 (워커 1 · torch 스레드 1, 단계별)
    python main_mc.py --scale [--tag name] [--workers N]   # mc.yaml scale: 면적 배율 k zero-shot 규모 확장 (개수 x k, 길이 · 시간 x √k)
    python main_mc.py --replot results/mc_evaluation/<결과 폴더>   # 저장된 per_seed.csv · progress.csv 로 표 · 그림만 다시 (비교 ·
                                                                    # 그림 · style · label 은 지금 mc.yaml)

방법 = mc.yaml methods 의 {name (조합 이름 learn_<rescue>_<explore>[_nomem] / <llf|cbba>_<explore>[_nomem]), label, models}. 순서 =
methods 순서, 그림 스타일 = mc.yaml style (방법 이름 -> color / linestyle / hatch / marker). memory.enabled 는 모델 메타데이터 (이름 꼬리 ·
학습 seed 끼리와 다르면 에러, mc_evaluation/compare.py resolve_methods). learn 구성요소가 없는 조합 (cbba_utility 등) 은 모델 없이 정책
하나 (models 를 적으면 에러, memory 는 env 기본값). models 의 모델 (학습 seed) 마다 정책 하나 — 모델 폴더에서 판별한 조합이 name 과
다르면 에러, 없거나 로드할 수 없는 경로는 경고하고 건너뜀 (모델이 하나도 없으면 그 방법을 건너뛰고 비교 · 짝에서도 뺌). 평가 seed 마다
학습 seed 평균을 그 방법의 값으로 쓴다 (mc_evaluation/compare.py aggregate).
비교 = mc.yaml comparisons 의 {id, title, methods, pairs, table, figures} (compare.resolve_comparisons — methods 에 없는 이름은 에러).
모든 비교의 방법을 합쳐 한 번만 시뮬레이션하고, 비교마다 tables/<id>_main · <id>_pairs.{csv,md,tex} 와 figures/<id>/ 를 만든다
(mc_evaluation/tables.py · plots.py).
평가: (정책 × 평가 seed) 작업을 한 워커 풀 (spawn, CPU, torch 스레드 1, eval_common/parallel.py) 에서 실행 — 같은 seed 는 모든 정책에서
같은 맵 · 생존자 · depot (초기 상태 지문 확인). 결과는 정책 · seed 순 정렬 — workers 수와 무관하게 같다 (결정 시간 열 제외).
설정: mc_evaluation/config/mc.yaml (CLI 인자가 우선). 평가 env = mc_evaluation/config/env_mc.yaml → role_mc.yaml → task_mc.yaml 병합
(training/config 와 같은 값으로 유지, tests/role/test_config.py) — 모든 방법에 같은 env. 맵 크기 · 조난자 슬롯 · 에피소드 길이 ·
S 노드 수 (FREE_KEYS = rows, cols, max_targets, max_episode_len, s_max) 는 모델이 있어도 평가 yaml 값을 쓴다.
결과: results/mc_evaluation/<YYYYMMDD_HHMMSS>_<tag>/  tables/<id>_{main,pairs}.{csv,md,tex}, figures/<id>/fig_*.{pdf,png,csv},
      table_all.{csv,md} (부록: 모든 방법 x 표 지표), summary.csv (방법 x metrics 평균 · 표준편차 · 95% CI), summary.txt,
      per_seed.csv · progress.csv (캐시 — --replot 입력), config.yaml (실제 설정 + 해석된 방법 · 비교), command.txt, meta.json
      (방법 · 정책, 실제 env, 결정 시간 측정 장치 · 스레드, git). 이 구성이 아닌 예전 결과 폴더는 --replot 할 수 없다 (에러).
      --sweep: results/mc_evaluation/<YYYYMMDD_HHMMSS>_<tag>_sweep/  table_sweep_<param>.{csv,md} (값 x 지표 x 방법),
      figures/fig_sweep_<param>.* (sweep.params metrics 마다 패널, 학습 조건 값 = 점선 / 범위 음영), figures/<sweep.combined name>.*
      (param 들의 같은 지표 한 줄 묶음), sweep_<param>.csv (값 · 정책 · seed 원자료)
      --scale: results/mc_evaluation/<YYYYMMDD_HHMMSS>_<tag>_scale/  table_scale.{csv,md,tex} (방법 x 배율 x 지표),
      table_scale_pairs.{csv,md,tex}, figures/<scale.figures 의 name>.*, per_seed.csv (scale 열 — --replot 입력),
      config.yaml (scale_resolved: 배율별 실제 env 값), meta.json (배율별 실행 시간)
      --timing: results/mc_evaluation/<YYYYMMDD_HHMMSS>_<tag>_timing/  timing_per_event.csv (재결정 이벤트마다 단계별 ms · 이벤트
      크기), per_seed.csv, tables/compute.{csv,md,tex}, figures/fig_compute_breakdown.*, meta.json (CPU · 버전 · 다른 python
      프로세스 · 설정). 결정 시간 단계 = env/role/stage_timer.py (일반 실행의 결정 시간 열은 병렬 실행 값 — 비교는 --timing)
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ["PYTHONPATH"] = ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")
os.environ["CUDA_VISIBLE_DEVICES"] = ""                 # 평가는 CPU 만 (학습이 GPU 를 쓰는 중이어도 방해하지 않게)
_CALLER_CWD = os.getcwd()
os.chdir(ROOT)

import argparse  # noqa: E402
import platform  # noqa: E402
import shlex  # noqa: E402
import time  # noqa: E402

import yaml  # noqa: E402

DEFAULT_CONFIG = os.path.join(ROOT, "mc_evaluation", "config", "mc.yaml")
PER_SEED_KEYS = ("n_targets",)                          # per_seed.csv 에 지표와 같이 남기는 열
TEXT_COLS = ("policy", "method")                        # CSV 를 다시 읽을 때 숫자로 바꾸지 않는 열


def _read_rows(path):
    """write_csv 로 쓴 CSV -> [dict] (TEXT_COLS 밖의 열은 숫자, 빈칸 = nan)."""
    import csv
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            out.append({k: (v if k in TEXT_COLS else (float(v) if v not in ("", "None", "nan") else float("nan")))
                        for k, v in r.items()})
    for r in out:                                         # seed · bin · model_index · train_seed 는 정수 (train_seed 빈칸 = nan)
        for k in ("seed", "bin", "model_index", "train_seed"):
            if k in r and r[k] == r[k]:
                r[k] = int(r[k])
    return out


def _mem(v):
    """memory 표시: on / off, None (모델 없는 조합 — env 기본값, 행동과 무관) 은 n/a."""
    return "n/a" if v is None else ("on" if v else "off")


def eval_seeds(cfg, n):
    """평가 seed seed_start .. seed_start + n - 1 (mc.yaml seed_start, 기본 0 — 학습 중 고정 seed 평가 (best 선택, training env.yaml
    eval.n_seeds = seed 0 ..) 와 겹치지 않게 그 뒤에서 시작). ValueError: 0 이상 정수가 아님."""
    s = cfg.get("seed_start", 0)
    if isinstance(s, bool) or not isinstance(s, int) or s < 0:
        raise ValueError(f"seed_start = {s!r} — 0 이상 정수")
    return list(range(s, s + int(n)))


def _metrics(cfg, comparisons):
    """per_seed · summary 에 남길 지표: mc.yaml metrics + table_all 지표 + 비교 표 지표 + 그림이 쓰는 지표."""
    from mc_evaluation.plots import BAR_FIGURES, CONFLICT_METRICS, EXPIRE_CAUSES
    from mc_evaluation.tables import TABLE_METRICS
    extra = [k for c in comparisons for k in c["table"]] + [k for k, _ in BAR_FIGURES.values()] + list(EXPIRE_CAUSES) \
        + list(CONFLICT_METRICS)
    return list(dict.fromkeys(list(cfg.get("metrics") or []) + list(TABLE_METRICS) + extra))


def _check_table_metrics(comparisons):
    """비교 표 지표는 지표 사전 (paper_style.LABEL) 에 있어야 한다 (열 머리 · 축 이름)."""
    from eval_common.paper_style import LABEL
    bad = sorted({k for c in comparisons for k in c["table"] if k not in LABEL})
    if bad:
        raise ValueError(f"comparisons table: 지표 사전 (eval_common/paper_style.py LABEL) 에 없는 지표 {bad}")


def build_outputs(out, cfg, methods, comparisons, policies, per, prog, boot, figures=True):
    """비교마다 표 2 개 (main · pairs, csv · md · tex) · 그림 + table_all · summary.csv / summary.txt (시뮬레이션 없이 per · prog 만으로 —
    --replot 도 같은 함수). 반환 (요약 글, 파일)."""
    from eval_common.io import write_csv
    from eval_common.paper_style import method_styles
    from mc_evaluation import compare, plots, tables
    names = [m["name"] for m in methods]
    metrics = _metrics(cfg, comparisons)
    rows = compare.aggregate(per, policies, metrics)
    summary = compare.summarize(rows, names, metrics, boot)
    sty = method_styles(names, cfg.get("style"))
    files = [write_csv(os.path.join(out, "summary.csv"), summary)]
    files += tables.table_all(rows, methods, per, policies, out)
    pstats = compare.progress_stats(compare.aggregate_progress(prog, policies), names, boot) if figures else None
    tmeans = {k: compare.train_seed_means(per, policies, k)
              for k in [k for k, _ in plots.BAR_FIGURES.values()] + list(plots.CONFLICT_METRICS)}
    n_seeds = len({r["seed"] for r in rows})
    text = [f"methods ({n_seeds} evaluation seeds; training seeds per method in n_models)"]
    for m in methods:
        text.append(f"  {m['name']:<24} label {m['label']}  memory {_mem(m['memory'])}  models "
                    + ", ".join(f"{x} ({sd})" for x, sd in zip(m["models"], m["train_seeds"])))
    for c in comparisons:
        files += tables.comparison_main(c, rows, methods, per, policies, boot, out)
        files += tables.comparison_pairs(c, compare.pair_stats(rows, c["pairs"], c["table"], boot), rows, methods, per, policies,
                                         boot, out)
        if figures:
            files += plots.make_comparison(c, summary, pstats, tmeans, methods, sty, out, cfg.get("figures") or {})
        text += ["", f"# {c['id']}: {c['title']}  ({', '.join(c['methods'])})"]
        for kind in ("main", "pairs"):
            with open(os.path.join(out, "tables", f"{c['id']}_{kind}.md")) as f:
                text += ["", f"## {c['id']}_{kind}", f.read().rstrip()]
    with open(os.path.join(out, "table_all.md")) as f:
        text += ["", "## table_all", f.read().rstrip()]
    text = "\n".join(text) + "\n"
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(text)
    return text, files


REPLOT_ERROR = "구성이 바뀌어 replot 할 수 없다 (comparisons 구성 이전의 결과 폴더) — 지금 main_mc 로 다시 실행하세요"


def _methods_from_saved(cfg, per, current=None):
    """--replot: config.yaml 의 methods_resolved + per_seed.csv 의 정책 열로 방법 · 정책 목록 (모델은 읽지 않음). 비교 = current (지금
    mc.yaml) 의 comparisons (figures · table · title 은 지금 설정) 를 저장된 방법으로 해석 — current 가 없으면 저장된
    comparisons_resolved. label 도 지금 mc.yaml 값 (그 방법이 있으면). 이 구성으로 저장한 결과가 아니면 SystemExit (REPLOT_ERROR).
    반환 (methods, comparisons, policies, 경고)."""
    from eval_common.model_loader import combo_of_name
    saved = cfg.get("methods_resolved") or []
    if "comparisons_resolved" not in cfg or not saved or any("no_model" not in m or "train_seeds" not in m for m in saved):
        raise SystemExit(f"[mc] {REPLOT_ERROR}")
    pols = {}
    for r in per:
        pols.setdefault(r["policy"], {"label": r["policy"], "method": r["method"], "model_index": r["model_index"]})
    policies = list(pols.values())
    methods = []
    labels = {str(m["name"]): m.get("label") for m in (current or {}).get("methods") or []}
    for m in saved:
        n = sum(1 for p in policies if p["method"] == m["name"])
        methods.append(dict(m, label=str(labels.get(m["name"]) or m["label"]), modes=combo_of_name(m["name"]), n_models=n))
    if current is None:
        return methods, [dict(c, pairs=[tuple(p) for p in c["pairs"]]) for c in cfg["comparisons_resolved"]], policies, []
    from mc_evaluation import compare
    declared = list(dict.fromkeys([m["name"] for m in saved] + list(labels)))
    try:
        comparisons, warn = compare.resolve_comparisons(current.get("comparisons"), declared, methods)
        _check_table_metrics(comparisons)
    except ValueError as e:
        raise SystemExit(f"[mc] replot: 지금 mc.yaml comparisons — {e}")
    have = set(per[0]) if per else set()
    missing = sorted({k for k in _metrics({}, comparisons) if k not in have} - {"policy", "method", "seed", "model_index"})
    if missing:
        raise SystemExit(f"[mc] replot: 저장된 per_seed.csv 에 없는 지표 {missing} — 지표를 추가했으면 다시 실행하세요")
    return methods, comparisons, policies, [w.replace("실행하지 않은", "저장된 결과에 없는") for w in warn]


SWEEP_KEYS = ("n_seeds", "params", "combined", "conflict_metrics")   # mc.yaml sweep 키
SWEEP_PARAM_KEYS = ("values", "methods", "metrics")          # sweep.params.<param> 키
SWEEP_DEFAULT_METRICS = ("rescue_rate",)


def sweep_params(cfg, declared, methods):
    """mc.yaml sweep -> ([(param, 값 목록, 방법 목록 (실행된 방법만), 지표 목록)], combined [{name, params, metric}], 충돌 그림 지표
    (sweep.conflict_metrics, 없으면 [] — param 마다 figures/fig_sweep_<param>_conflict), 경고).
    값이 빈 param 은 건너뜀, metrics 기본 [rescue_rate]. combined 는 실행하는 param 만 남긴다 (남는 param 이 없으면 경고하고 뺌).
    ValueError: 모르는 키 · param · 형식이 아님 · methods 에 없는 이름 · 지표 사전 (paper_style.LABEL) 에 없는 지표 · combined 의
    param 이 sweep.params 에 없음 / 그 param metrics 에 없는 지표 · combined name 중복."""
    from eval_common.paper_style import LABEL
    from mc_evaluation import compare
    sw = cfg.get("sweep") or {}
    bad = sorted(set(sw) - set(SWEEP_KEYS))
    if bad:
        raise ValueError(f"sweep: 모르는 키 {bad} — {list(SWEEP_KEYS)}")
    conflict = [str(k) for k in sw.get("conflict_metrics") or []]
    nolab = [k for k in conflict if k not in LABEL]
    if nolab:
        raise ValueError(f"sweep.conflict_metrics: 지표 사전 (eval_common/paper_style.py LABEL) 에 없는 지표 {nolab}")
    ran = {m["name"] for m in methods}
    out, warn, declared_metrics = [], [], {}
    for param, spec in (sw.get("params") or {}).items():
        if not isinstance(spec, dict) or set(spec) - set(SWEEP_PARAM_KEYS):
            raise ValueError(f"sweep.params.{param}: {{values: [...], methods: [...], metrics: [...]}} 형식")
        if param not in compare.SWEEP_PARAMS:
            raise ValueError(f"sweep.params.{param}: 모르는 스윕 param — {list(compare.SWEEP_PARAMS)}")
        values, names = list(spec.get("values") or []), [str(n) for n in spec.get("methods") or []]
        metrics = [str(k) for k in spec.get("metrics") or SWEEP_DEFAULT_METRICS]
        unknown = [n for n in names if n not in declared]
        if unknown:
            raise ValueError(f"sweep.params.{param}: methods 에 없는 이름 {unknown}")
        nolab = [k for k in metrics if k not in LABEL]
        if nolab:
            raise ValueError(f"sweep.params.{param}: 지표 사전 (eval_common/paper_style.py LABEL) 에 없는 지표 {nolab}")
        declared_metrics[param] = metrics
        if not values:
            continue
        skip = [n for n in names if n not in ran]
        if skip:
            warn.append(f"sweep {param}: 실행하지 않은 방법 {skip} 을 뺌")
        if any(n in ran for n in names):
            out.append((param, values, [n for n in names if n in ran], metrics))
    combined, names_seen, run = [], set(), {p for p, _, _, _ in out}
    for c in sw.get("combined") or []:
        if not isinstance(c, dict) or set(c) != {"name", "params", "metric"}:
            raise ValueError(f"sweep.combined: {{name, params: [...], metric}} 형식 — {c}")
        name, params, metric = str(c["name"]), [str(p) for p in c["params"]], str(c["metric"])
        if name in names_seen:
            raise ValueError(f"sweep.combined: name 중복 {name}")
        names_seen.add(name)
        for p in params:
            if p not in declared_metrics:
                raise ValueError(f"sweep.combined.{name}: sweep.params 에 없는 param {p}")
            if metric not in declared_metrics[p]:
                raise ValueError(f"sweep.combined.{name}: 지표 {metric} 가 sweep.params.{p}.metrics 에 없음")
        keep = [p for p in params if p in run]
        if len(keep) < len(params):
            warn.append(f"sweep.combined {name}: 실행하지 않는 param {[p for p in params if p not in run]} 을 뺌")
        if keep:
            combined.append({"name": name, "params": keep, "metric": metric})
    return out, combined, conflict, warn


def run_sweep(cfg, methods, policies, declared, workers, boot):
    """mc.yaml sweep: param 마다 값을 하나씩 넣은 평가 env 로 그 param 의 methods 를 실행 -> table_sweep_<param> (metrics x 방법),
    figures/fig_sweep_<param> (metrics 마다 패널, 학습 조건 값 표시), figures/fig_sweep_<param>_conflict (sweep.conflict_metrics 가
    있으면 같은 형식), figures/<combined name> (스타일 = mc.yaml style)."""
    from eval_common.io import make_run_dir, write_csv
    from eval_common.paper_style import method_styles
    from eval_common.stats import bootstrap_ci, mean_std
    from mc_evaluation import compare, plots, tables
    sw = cfg.get("sweep") or {}
    try:
        params, combined, conflict, warn = sweep_params(cfg, declared, methods)
        seeds = eval_seeds(cfg, int(sw.get("n_seeds", 50)))
    except ValueError as e:
        raise SystemExit(f"[mc] {e}")
    if not params:
        raise SystemExit("[mc] sweep: 실행할 param 이 없음 — mc.yaml sweep.params 의 values / methods")
    out = make_run_dir("mc_evaluation", f"{cfg.get('tag') or 'mc'}_sweep")
    fdir = os.path.join(out, "figures")
    dpi = int((cfg.get("figures") or {}).get("dpi", 300))
    base = compare.eval_env_config()
    sty = method_styles([m["name"] for m in methods], cfg.get("style"))
    print(f"[mc] sweep: {', '.join(p for p, _, _, _ in params)}  seeds {seeds[0]}..{seeds[-1]} ({len(seeds)})  -> "
          f"{os.path.relpath(out, ROOT)}")
    done, train_info = {}, {}
    for param, values, names, metrics in params:
        sel = [m for m in methods if m["name"] in names]
        pols = [p for p in policies if p["method"] in names]
        train = compare.train_values(param, pols, base)            # 학습 조건 값 (모델 메타데이터 env)
        train_info[param] = [list(v) if isinstance(v, tuple) else v for v in train]
        if len(train) > 1:
            warn.append(f"sweep {param}: 모델마다 학습 조건 값이 다름 {train} — 모두 표시")
        results, raw = {}, []
        for v in values:
            results[v] = {}
            try:
                env = compare.sweep_env(base, param, v)
                per, _, _, _, _ = compare.run_parallel(pols, seeds, workers, cfg.get("mode", "greedy"), env_config=env,
                                                       label=f"{param}={v}")
            except (compare.SkipValue, ValueError, RuntimeError) as e:
                warn.append(f"{param}={v}: 건너뜀 — {str(e).splitlines()[0]}")
                print(f"[mc] warning: {warn[-1]}")
                continue
            used = list(dict.fromkeys(metrics + conflict))          # 표 · 그림 지표 + 충돌 그림 지표
            missing = [k for k in used if k not in per[0]]
            if missing:
                raise SystemExit(f"[mc] sweep.params.{param}.metrics / sweep.conflict_metrics: 에피소드 지표에 없는 이름 {missing} "
                                 f"(eval_common/episode.py run_episode_detailed)")
            rows = compare.aggregate(per, pols, used)
            for k in used:
                results[v][k] = {}
                for m in sel:
                    x = [r[k] for r in rows if r["policy"] == m["name"] and r[k] == r[k]]
                    results[v][k][m["name"]] = (mean_std(x)[0], *bootstrap_ci(x, boot["n"], boot["alpha"], boot["seed"])) \
                        if x else None
            raw += [dict(r, **{param: v}) for r in per]
        write_csv(os.path.join(out, f"sweep_{param}.csv"), raw)
        tables.sweep_table(param, values, results, sel, metrics, out)
        plots.fig_sweep(param, values, results, sel, metrics, sty, train, fdir, dpi=dpi)
        if conflict:
            plots.fig_sweep(param, values, results, sel, conflict, sty, train, fdir, dpi=dpi, fname=f"fig_sweep_{param}_conflict")
        done[param] = (values, results, train, names)
    for c in combined:
        items = [(p, done[p][0], done[p][1], done[p][2]) for p in c["params"]]
        used = {n for p in c["params"] for n in done[p][3]}
        plots.fig_sweep_combined(c["name"], items, c["metric"], [m for m in methods if m["name"] in used], sty, fdir, dpi=dpi)
    cfg = dict(cfg, sweep_train_values=train_info, seeds_used=[seeds[0], seeds[-1]])
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    if warn:
        with open(os.path.join(out, "warnings.txt"), "w") as f:
            f.write("\n".join(warn) + "\n")
    print(f"[mc] sweep saved {os.path.relpath(out, ROOT)}" + (f"  ({len(warn)} warnings)" if warn else ""))


SCALE_KEYS = ("n_seeds", "values", "rules", "methods", "metrics", "pairs", "figures")   # mc.yaml scale 키
SCALE_FIG_KEYS = ("name", "metrics", "methods")                                         # scale.figures 항목 키


def scale_settings(sc, declared, methods):
    """mc.yaml scale -> (n_seeds, 배율 목록, rules, 방법 이름 목록 (실행된 방법만), 지표, 짝 [(A, B)], 그림 목록, 경고). ValueError:
    모르는 키 · rules (compare.check_scale_rules — 빠진 · 모르는 항목, 모르는 규칙, n_hop 밖의 max) · 배율이 양수가 아님 / 중복 ·
    methods 에 없는 이름 · 지표 사전 (paper_style.LABEL) 에 없는 지표 · 짝이 scale.methods 밖 · 그림 항목 오류 (scale_figures).
    실행하지 않은 방법 (모델 없음) 은 경고하고 뺀다."""
    from eval_common.paper_style import LABEL
    from mc_evaluation.compare import check_scale_rules
    sc = sc or {}
    bad = sorted(set(sc) - set(SCALE_KEYS))
    if bad:
        raise ValueError(f"scale: 모르는 키 {bad} — {list(SCALE_KEYS)}")
    rules = check_scale_rules(sc.get("rules"))
    values = [float(v) for v in sc.get("values") or []]
    if not values or any(v <= 0 for v in values) or len(set(values)) != len(values):
        raise ValueError(f"scale.values: 서로 다른 양수 배율 목록이어야 함 — {sc.get('values')}")
    names = [str(n) for n in sc.get("methods") or []]
    unknown = [n for n in names if n not in declared]
    if unknown or not names:
        raise ValueError(f"scale.methods: methods 에 없는 이름 {unknown}" if unknown else "scale.methods 가 비어 있음")
    metrics = [str(k) for k in sc.get("metrics") or ["rescue_rate"]]
    nolab = [k for k in metrics if k not in LABEL]
    if nolab:
        raise ValueError(f"scale.metrics: 지표 사전 (eval_common/paper_style.py LABEL) 에 없는 지표 {nolab}")
    pairs = [tuple(str(x) for x in pr) for pr in sc.get("pairs") or []]
    out_pairs = [pr for pr in pairs if len(pr) != 2 or not set(pr) <= set(names)]
    if out_pairs:
        raise ValueError(f"scale.pairs: [A, B] 이고 scale.methods 안의 이름이어야 함 — {out_pairs}")
    figures = scale_figures(sc.get("figures"), names)
    ran = {m["name"] for m in methods}
    warn = [f"scale: 실행하지 않은 방법 {[n for n in names if n not in ran]} 을 뺌"] if any(n not in ran for n in names) else []
    figures = [dict(f, methods=[n for n in f["methods"] if n in ran] if isinstance(f["methods"], list) else f["methods"])
               for f in figures]
    return (int(sc.get("n_seeds", 30)), values, rules, [n for n in names if n in ran], metrics,
            [pr for pr in pairs if set(pr) <= ran], figures, warn)


def scale_figures(figs, names):
    """mc.yaml scale.figures -> [{name, metrics, methods}] (없으면 [] — 그림 없음). methods = null (scale.methods 전부) |
    learned (모델 있는 방법만) | scale.methods 안의 이름 목록. ValueError: 항목이 dict 가 아님 · 모르는 키 · name 이 비었거나 중복 ·
    파일 이름에 못 쓰는 글자 · metrics 가 비었거나 지표 사전 (paper_style.LABEL) 에 없음 · methods 가 scale.methods 밖."""
    from eval_common.paper_style import LABEL
    out, seen = [], set()
    for f in figs or []:
        if not isinstance(f, dict):
            raise ValueError(f"scale.figures: 항목은 {{name, metrics, methods}} — {f!r}")
        bad = sorted(set(f) - set(SCALE_FIG_KEYS))
        if bad:
            raise ValueError(f"scale.figures: 모르는 키 {bad} — {list(SCALE_FIG_KEYS)}")
        name = str(f.get("name") or "")
        if not name or name in seen or not all(c.isalnum() or c in "_-" for c in name):
            raise ValueError(f"scale.figures: name {name!r} — 비었거나 중복이거나 파일 이름에 못 쓰는 글자")
        seen.add(name)
        mets = [str(k) for k in f.get("metrics") or []]
        nolab = [k for k in mets if k not in LABEL]
        if not mets or nolab:
            raise ValueError(f"scale.figures {name}: metrics 가 비었거나 지표 사전 (eval_common/paper_style.py LABEL) 에 없는 "
                             f"지표 {nolab}")
        meth = f.get("methods")
        if meth is not None and meth != "learned":
            meth = [str(n) for n in meth]
            outside = [n for n in meth if n not in names]
            if not meth or outside:
                raise ValueError(f"scale.figures {name}: methods 는 null | learned | scale.methods 안의 이름 — {outside or meth}")
        out.append({"name": name, "metrics": mets, "methods": meth})
    return out


def _scale_metrics(metrics, figures):
    """per_seed 에 남길 지표: scale.metrics + 그림 지표 (scale.figures)."""
    return list(dict.fromkeys(list(metrics) + [k for f in figures for k in f["metrics"]]))


def _fig_methods(methods, sel):
    """그림 하나의 곡선 방법: sel = None (전부) | learned (모델 있는 방법) | 이름 목록 (그 순서가 아니라 methods 순서)."""
    if sel is None:
        return list(methods)
    if sel == "learned":
        return [m for m in methods if not m["no_model"]]
    return [m for m in methods if m["name"] in sel]


def build_scale_outputs(out, cfg, methods, policies, per, values, metrics, pairs, figs, boot, figures=True):
    """table_scale · table_scale_pairs · figures/<scale.figures name> (per_seed 만으로 — --replot 도 같은 함수). 반환 파일."""
    from eval_common.paper_style import method_styles
    from mc_evaluation import compare, plots, tables
    by_k = {}
    for k in values:
        pk = [r for r in per if abs(float(r["scale"]) - k) < 1e-9]
        by_k[k] = (compare.aggregate(pk, policies, _scale_metrics(metrics, figs)), pk)
    files = tables.scale_table(by_k, methods, policies, metrics, boot, out)
    files += tables.scale_pairs(by_k, pairs, methods, policies, metrics, boot, out)
    if figures:
        sty = method_styles([m["name"] for m in methods], cfg.get("style"))
        dpi = int((cfg.get("figures") or {}).get("dpi", 300))
        for f in figs:
            fm = _fig_methods(methods, f["methods"])
            if fm:
                files += plots.fig_scale(by_k, fm, f["metrics"], sty, os.path.join(out, "figures"), f["name"], boot, dpi)
    return files


def _env_table(vals, rules):
    """배율별 실제 값 표 (마크다운 줄 목록) — 행 = 항목 (규칙), 열 = 배율."""
    from mc_evaluation.compare import SCALE_ITEMS
    ks = list(vals)
    lines = ["| item | rule | " + " | ".join(f"k={k:g}" for k in ks) + " |", "|---|---|" + "---|" * len(ks)]
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    for it in SCALE_ITEMS:
        lines.append(f"| {it} | {rules[it]} | " + " | ".join(fmt(vals[k][it]) for k in ks) + " |")
    return lines


def run_scale(cfg, methods, policies, declared, workers, boot, figures=True):
    """mc.yaml scale: 면적 배율 k 마다 scale_env (mc_evaluation/compare.py, scale.rules) 로 scale.methods 를 실행 (zero-shot) ->
    per_seed.csv (scale 열), table_scale · table_scale_pairs, figures/<scale.figures name>, config.yaml (배율별 실제 값 전체 +
    rules). 메모리 모델의 T_age · max_nodes 검사는 학습 값 x 규칙 값과 비교."""
    from eval_common.io import git_info, make_run_dir, write_csv, write_json
    from mc_evaluation import compare
    try:
        n_seeds, values, rules, names, metrics, pairs, figs, warn = scale_settings(cfg.get("scale"), declared, methods)
    except ValueError as e:
        raise SystemExit(f"[mc] {e}")
    if not names:
        raise SystemExit("[mc] scale: 실행할 방법이 없음 (scale.methods)")
    sel = [m for m in methods if m["name"] in names]
    pols = [p for p in policies if p["method"] in names]
    try:
        seeds = eval_seeds(cfg, n_seeds)
    except ValueError as e:
        raise SystemExit(f"[mc] {e}")
    base = compare.eval_env_config()
    envs, vals = {}, {}
    try:
        bases = compare.scale_bases(pols)
        for k in values:
            envs[k], vals[k] = compare.scale_env(base, k, rules, bases)
    except (ValueError, compare.SkipValue) as e:
        raise SystemExit(f"[mc] {e}")
    out = make_run_dir("mc_evaluation", f"{cfg.get('tag') or 'mc'}_scale")
    print(f"[mc] scale: k = {', '.join(f'{k:g}' for k in values)}  methods {len(sel)} / policies {len(pols)}  seeds {len(seeds)}  "
          f"workers {workers}  -> {os.path.relpath(out, ROOT)}")
    print(f"       기준값: 평가 env yaml, d_max {bases['d_max']} · T_age {bases['T_age']} · max_nodes {bases['max_nodes']} = 학습 모델 "
          f"메타데이터")
    print("\n".join("       " + ln for ln in _env_table(vals, rules)))
    for w in warn:
        print(f"[mc] warning: {w}")
    metrics_all = _scale_metrics(metrics, figs)
    pinfo = {p["label"]: p for p in pols}
    order = {p["label"]: k for k, p in enumerate(pols)}
    per_seed, elapsed = [], {}
    for k in values:
        m_rule = lambda item, v, k=k: compare.scale_value(int(v), compare.scale_factor(rules[item], k))   # 학습 값 x 규칙
        t0 = time.time()
        try:
            per, _, _, _, _ = compare.run_parallel(pols, seeds, workers, cfg.get("mode", "greedy"), env_config=envs[k],
                                                   label=f"k={k:g}", mem_rule=m_rule)
        except (ValueError, RuntimeError) as e:
            raise SystemExit(f"[mc] scale k={k:g}: {str(e).splitlines()[0]}")
        elapsed[k] = time.time() - t0
        missing = [x for x in metrics_all if x not in per[0]]
        if missing:
            raise SystemExit(f"[mc] scale.metrics / figures: 에피소드 지표에 없는 이름 {missing} (eval_common/episode.py)")
        per_seed += [{"scale": k, "seed": r["seed"], "policy": r["policy"], "method": pinfo[r["policy"]]["method"],
                      "model_index": pinfo[r["policy"]]["model_index"], "train_seed": pinfo[r["policy"]]["train_seed"],
                      "n_targets": r["n_targets"], **{x: r[x] for x in metrics_all}} for r in per]
    per_seed.sort(key=lambda r: (r["scale"], r["seed"], order[r["policy"]]))
    write_csv(os.path.join(out, "per_seed.csv"), per_seed)
    cfg = dict(cfg, scale_resolved={"values": values, "rules": rules, "methods": names, "metrics": metrics,
                                    "pairs": [list(p) for p in pairs], "figures": figs, "n_seeds": n_seeds, "bases_from_models": bases,
                                    "values_used": {f"{k:g}": vals[k] for k in values},
                                    "env_config_used": {f"{k:g}": envs[k] for k in values}},
               methods_resolved=[{x: m[x] for x in ("name", "label", "no_model", "memory", "models", "train_seeds")} for m in sel])
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    with open(os.path.join(out, "scale_values.md"), "w") as f:
        f.write("\n".join(_env_table(vals, rules)) + "\n")
    files = build_scale_outputs(out, cfg, sel, pols, per_seed, values, metrics, pairs, figs, boot, figures)
    with open(os.path.join(out, "command.txt"), "w") as f:
        f.write(f"cd {shlex.quote(_CALLER_CWD)}\n{shlex.join([os.path.basename(sys.executable), *sys.argv])}\n")
    n_eps = len(seeds) * len(pols)
    write_json(os.path.join(out, "meta.json"), {"script": "main_mc.py --scale", "argv": sys.argv[1:], "methods": sel,
                                                "policies": pols, "warnings": warn, "workers": workers, "git": git_info(),
                                                "elapsed_s": {f"{k:g}": elapsed[k] for k in values},
                                                "files": [os.path.relpath(f, out) for f in files]})
    with open(os.path.join(out, "table_scale.md")) as f:
        print("\n" + f.read())
    for k in values:
        print(f"[mc] k={k:g}: {n_eps} episodes in {elapsed[k]:.0f}s")
    print(f"[mc] scale saved {os.path.relpath(out, ROOT)}")


def _replot_scale(out, saved, current, per, args):
    """--replot 의 scale 결과 폴더: 저장된 per_seed (방법 · 배율) + 지금 mc.yaml 의 scale.metrics · pairs · figures · style · label
    (그림 지표가 저장된 per_seed.csv 에 없으면 에러 — 다시 실행)."""
    from eval_common.model_loader import combo_of_name
    sr = saved["scale_resolved"]
    pols = {}
    for r in per:
        pols.setdefault(r["policy"], {"label": r["policy"], "method": r["method"], "model_index": r["model_index"]})
    policies = list(pols.values())
    labels = {str(m["name"]): m.get("label") for m in current.get("methods") or []}
    methods = [dict(m, label=str(labels.get(m["name"]) or m["label"]), modes=combo_of_name(m["name"]),
                    n_models=sum(1 for p in policies if p["method"] == m["name"])) for m in saved["methods_resolved"]]
    declared = list(dict.fromkeys([m["name"] for m in methods] + list(labels)))
    sc = dict(current.get("scale") or {}, values=sr["values"], rules=sr["rules"])
    try:
        _, values, _, _, metrics, pairs, figs, warn = scale_settings(sc, declared, methods)
    except ValueError as e:
        raise SystemExit(f"[mc] replot: 지금 mc.yaml scale — {e}")
    missing = [x for x in _scale_metrics(metrics, figs) if per and x not in per[0]]
    if missing:
        raise SystemExit(f"[mc] replot: 저장된 per_seed.csv 에 없는 지표 {missing} — 다시 실행하세요")
    names = {m["name"] for m in methods}
    pairs = [p for p in pairs if set(p) <= names]
    boot = dict(saved["bootstrap"], **({"n": args.n_boot} if args.n_boot else {}))
    cfg = dict(saved, style=current.get("style"), figures=current.get("figures", saved.get("figures")))
    build_scale_outputs(out, cfg, methods, policies, per, values, metrics, pairs, figs, boot, not args.no_figs)
    with open(os.path.join(out, "table_scale.md")) as f:
        print(f.read())
    print(f"[mc] replot (scale) {os.path.relpath(out, ROOT)} (no simulation)" + (f"  warnings: {warn}" if warn else ""))


TIMING_KEYS = ("n_seeds", "methods", "workers", "torch_threads")      # mc.yaml timing 키
TIMING_METRICS = ("infer_ms_per_uav", "decision_ms", "decision_events", "rescue_rate")   # per_seed.csv (+ t_<단계>_ms)


def timing_settings(cfg, declared, cli_workers=None):
    """mc.yaml timing -> (n_seeds, 방법 이름 목록). workers · torch_threads 는 1 만 (다른 값이면 ValueError — 무시하지 않음),
    CLI --workers 도 1 만. methods 기본 = mc.yaml methods 전부."""
    tm = cfg.get("timing") or {}
    bad = sorted(set(tm) - set(TIMING_KEYS))
    if bad:
        raise ValueError(f"timing: 모르는 키 {bad} — {list(TIMING_KEYS)}")
    for k in ("workers", "torch_threads"):
        if tm.get(k, 1) != 1:
            raise ValueError(f"timing.{k}={tm[k]!r} — 결정 시간 측정은 1 만 (워커 1 개, torch 스레드 1 개)")
    if cli_workers is not None and cli_workers != 1:
        raise ValueError(f"--workers {cli_workers} — --timing 은 워커 1 개만")
    names = [str(n) for n in tm.get("methods") or declared]
    unknown = [n for n in names if n not in declared]
    if unknown:
        raise ValueError(f"timing.methods: methods 에 없는 이름 {unknown}")
    return int(tm.get("n_seeds", 20)), names


def system_info():
    """CPU 모델명 · 코어 수 (논리 / 물리) · python · torch · numpy 버전 · 실행 중인 이 사용자의 다른 python 프로세스 (pid, 명령 앞부분)."""
    import numpy
    import torch
    model, cores = platform.processor() or platform.machine(), set()
    try:
        with open("/proc/cpuinfo") as f:
            phys = None
            for line in f:
                k, _, v = line.partition(":")
                k, v = k.strip(), v.strip()
                if k == "model name":
                    model = v
                elif k == "physical id":
                    phys = v
                elif k == "core id":
                    cores.add((phys, v))
    except OSError:
        pass
    me, others = {os.getpid(), os.getppid()}, []
    for d in os.listdir("/proc") if os.path.isdir("/proc") else []:
        if not d.isdigit() or int(d) in me:
            continue
        try:
            if os.stat(f"/proc/{d}").st_uid != os.getuid():        # 이 사용자의 프로세스만 (시스템 데몬 제외)
                continue
        except OSError:
            continue
        try:
            with open(f"/proc/{d}/cmdline", "rb") as f:
                argv = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
        except OSError:
            continue
        if argv and os.path.basename(argv[0]).startswith("python"):
            others.append({"pid": int(d), "cmd": " ".join(argv)[:160]})
    return {"cpu": model, "logical_cores": os.cpu_count(), "physical_cores": len(cores) or None,
            "platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
            "numpy": numpy.__version__, "torch_threads": torch.get_num_threads(), "other_python_processes": others}


def run_timing(cfg, methods, policies, declared, cli_workers, boot):
    """mc.yaml timing: 워커 1 · torch 스레드 1 로 방법마다 평가 seed seed_start .. seed_start + n_seeds - 1 을 실행하고 재결정 이벤트마다 단계별 결정 시간을
    남긴다 -> timing_per_event.csv, per_seed.csv, tables/compute, figures/fig_compute_breakdown, meta.json."""
    import torch
    from eval_common.io import git_info, make_run_dir, write_csv, write_json
    from eval_common.light_policy import LightPolicy
    from env.role.stage_timer import STAGES
    from mc_evaluation import compare, plots, tables
    try:
        n_seeds, names = timing_settings(cfg, declared, cli_workers)
    except ValueError as e:
        raise SystemExit(f"[mc] {e}")
    torch.set_num_threads(1)
    sel = [m for m in methods if m["name"] in names]
    pols = [p for p in policies if p["method"] in names]
    if not sel:
        raise SystemExit("[mc] timing: 실행할 방법이 없음 (timing.methods)")
    try:
        seeds = eval_seeds(cfg, n_seeds)
    except ValueError as e:
        raise SystemExit(f"[mc] {e}")
    info = system_info()
    out = make_run_dir("mc_evaluation", f"{cfg.get('tag') or 'mc'}_timing")
    print(f"[mc] timing: {len(sel)} methods / {len(pols)} policies  seeds {len(seeds)}  workers 1  torch threads 1  -> "
          f"{os.path.relpath(out, ROOT)}")
    print(f"       CPU {info['cpu']}  cores {info['physical_cores']} physical / {info['logical_cores']} logical  python "
          f"{info['python']}  torch {info['torch']}  numpy {info['numpy']}")
    if info["other_python_processes"]:
        print(f"[mc] warning: 다른 python 프로세스 {len(info['other_python_processes'])} 개가 실행 중 — 측정값이 흔들릴 수 있음")
        for q in info["other_python_processes"][:8]:
            print(f"       pid {q['pid']}: {q['cmd'][:110]}")
    try:
        env_cfg, _ = compare.run_env_config(pols)
        params = {}
        for m in sel:                                        # 파라미터 수 (learn 인 actor 네트워크, 학습 seed 끼리 같은 구조)
            counts = []
            for p in (q for q in pols if q["method"] == m["name"] and q["path"] is not None):
                lp = LightPolicy(p["path"])
                lp.prepare(env_cfg, ("rows", "cols", "max_targets", "max_episode_len", "s_max"))
                counts.append(lp.param_counts())
            if counts and any(c != counts[0] for c in counts):
                raise SystemExit(f"[mc] timing: {m['name']} 학습 seed 모델끼리 파라미터 수가 다름 — {counts}")
            params[m["name"]] = counts[0] if counts else None
        per, _, env_used, _, events = compare.run_parallel(pols, seeds, 1, cfg.get("mode", "greedy"), label="timing", events=True)
    except ValueError as e:
        raise SystemExit(f"[mc] {e}")
    threads = torch.get_num_threads()
    if threads != 1:
        raise SystemExit(f"[mc] timing: torch 스레드 {threads} — 1 이어야 함")
    pinfo = {p["label"]: p for p in pols}
    order = {p["label"]: k for k, p in enumerate(pols)}
    ev_rows = [{"method": pinfo[r["policy"]]["method"], "model_index": pinfo[r["policy"]]["model_index"],
                "train_seed": pinfo[r["policy"]]["train_seed"], **r}
               for r in sorted(events, key=lambda r: (order[r["policy"]], r["seed"], r["event"]))]
    stage_cols = [f"t_{k}_ms" for k in STAGES]
    write_csv(os.path.join(out, "timing_per_event.csv"), ev_rows,
              ["method", "policy", "model_index", "train_seed", "seed", "event", "step", *stage_cols, "decision_ms", "wall_ms", "group_size",
               "n_deciding", "n_known", "n_blobs"])
    metrics = list(TIMING_METRICS) + stage_cols
    per_seed = sorted(({"seed": r["seed"], "policy": r["policy"], "method": pinfo[r["policy"]]["method"],
                        "model_index": pinfo[r["policy"]]["model_index"], "train_seed": pinfo[r["policy"]]["train_seed"],
                        "n_targets": r["n_targets"],
                        **{k: r[k] for k in metrics}} for r in per),
                      key=lambda r: (r["seed"], order[r["policy"]]))
    write_csv(os.path.join(out, "per_seed.csv"), per_seed)
    rows = compare.aggregate(per_seed, pols, metrics)
    files = tables.compute_table(rows, sel, params, boot, out)
    files += plots.fig_compute_breakdown(rows, sel, os.path.join(out, "figures"),
                                         dpi=int((cfg.get("figures") or {}).get("dpi", 300)))
    tot_dec = sum(r["decision_ms"] for r in ev_rows)
    tot_wall = sum(r["wall_ms"] for r in ev_rows)
    worst = max((abs(r["decision_ms"] - r["wall_ms"]) / r["wall_ms"] for r in ev_rows if r["wall_ms"] > 0), default=0.0)
    check = {"events": len(ev_rows), "sum_stages_ms": tot_dec, "sum_window_minus_skip_ms": tot_wall,
             "rel_diff_total": abs(tot_dec - tot_wall) / tot_wall if tot_wall else 0.0, "rel_diff_worst_event": worst}
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    with open(os.path.join(out, "command.txt"), "w") as f:
        f.write(f"cd {shlex.quote(_CALLER_CWD)}\n{shlex.join([os.path.basename(sys.executable), *sys.argv])}\n")
    write_json(os.path.join(out, "meta.json"), {
        "script": "main_mc.py --timing", "argv": sys.argv[1:], "hardware": info, "torch_threads_after": threads,
        "workers": 1, "seeds": seeds, "mode": cfg.get("mode", "greedy"), "methods": sel, "policies": pols, "params": params,
        "env_config_used": env_used, "stages": list(STAGES), "stage_sum_check": check, "git": git_info(),
        "files": [os.path.relpath(f, out) for f in files]})
    with open(os.path.join(out, "tables", "compute.md")) as f:
        print("\n" + f.read())
    print(f"[mc] stage sum check: {check['events']} events, sum of stages vs window - skip: total rel. diff "
          f"{100 * check['rel_diff_total']:.4f} %, worst event {100 * check['rel_diff_worst_event']:.4f} %")
    print(f"[mc] timing saved {os.path.relpath(out, ROOT)}")


def main():
    ap = argparse.ArgumentParser(description="Monte Carlo comparison of methods (mc_evaluation/config/mc.yaml)",
                                 epilog="examples:\n"
                                        "  python main_mc.py                      # mc.yaml methods, n_seeds\n"
                                        "  python main_mc.py --n_seeds 3 --tag quick\n"
                                        "  python main_mc.py --sweep\n"
                                        "  python main_mc.py --timing --tag cpu\n"
                                        "  python main_mc.py --scale --workers 16\n"
                                        "  python main_mc.py --replot results/mc_evaluation/<folder>",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--n_seeds", type=int, default=None, help="평가 seed 수 (mc.yaml n_seeds)")
    ap.add_argument("--seed_start", type=int, default=None, help="첫 평가 seed (mc.yaml seed_start — 기본 · sweep · scale · timing 공통)")
    ap.add_argument("--mode", default=None, choices=["greedy", "sample"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--n_boot", type=int, default=None, help="bootstrap 횟수 (mc.yaml bootstrap.n)")
    ap.add_argument("--workers", type=int, default=None, help="병렬 워커 수 (mc.yaml workers, null = CPU 코어 수 - 2)")
    ap.add_argument("--no-figs", action="store_true")
    ap.add_argument("--sweep", action="store_true", help="mc.yaml sweep 만 실행")
    ap.add_argument("--timing", action="store_true", help="mc.yaml timing 만 실행 (결정 시간, 워커 1 · torch 스레드 1)")
    ap.add_argument("--scale", action="store_true", help="mc.yaml scale 만 실행 (면적 배율 zero-shot 규모 확장)")
    ap.add_argument("--replot", default=None, help="결과 폴더 — 저장된 per_seed.csv · progress.csv 로 표 · 그림만 다시")
    args = ap.parse_args()
    if sum(map(bool, (args.sweep, args.timing, args.scale, args.replot))) > 1:
        raise SystemExit("[mc] --sweep · --timing · --scale · --replot 은 하나만 쓴다")

    from eval_common.io import git_info, make_run_dir, write_csv, write_json
    from eval_common.parallel import default_workers
    from mc_evaluation import compare
    from training.config_loader import MC_FILES

    if args.replot:
        out = args.replot if os.path.isabs(args.replot) else os.path.join(_CALLER_CWD, args.replot)
        with open(os.path.join(out, "config.yaml")) as f:
            cfg = yaml.safe_load(f)
        with open(os.path.join(_CALLER_CWD, args.config) if not os.path.isabs(args.config) else args.config) as f:
            current = yaml.safe_load(f) or {}              # 비교 · 그림 · style · label = 지금 mc.yaml (시뮬레이션 결과만 저장된 것)
        if "scale_resolved" in cfg:                        # --scale 결과 폴더
            _replot_scale(out, cfg, current, _read_rows(os.path.join(out, "per_seed.csv")), args)
            return
        per, prog = _read_rows(os.path.join(out, "per_seed.csv")), _read_rows(os.path.join(out, "progress.csv"))
        methods, comparisons, policies, warn = _methods_from_saved(cfg, per, current)
        for w in warn:
            print(f"[mc] warning: {w}")
        cfg = dict(cfg, style=current.get("style"), figures=current.get("figures", cfg.get("figures")),
                   metrics=[k for k in cfg.get("metrics") or []])
        boot = dict(cfg["bootstrap"], **({"n": args.n_boot} if args.n_boot else {}))
        text, _ = build_outputs(out, cfg, methods, comparisons, policies, per, prog, boot, not args.no_figs)
        print(text)
        print(f"[mc] replot {os.path.relpath(out, ROOT)} (no simulation)")
        return

    with open(os.path.join(_CALLER_CWD, args.config) if not os.path.isabs(args.config) else args.config) as f:
        cfg = yaml.safe_load(f) or {}
    if (args.timing or args.scale) and args.n_seeds is not None:
        raise SystemExit("[mc] --timing / --scale 의 seed 수는 mc.yaml timing.n_seeds / scale.n_seeds")
    for k in ("n_seeds", "seed_start", "mode", "tag") + (() if args.timing else ("workers",)):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    boot = dict(cfg.get("bootstrap") or {})
    if args.n_boot:
        boot["n"] = args.n_boot
    cfg["bootstrap"] = boot
    workers = int(cfg.get("workers") or default_workers())
    for k in ("key_methods", "pairs"):
        if k in cfg:
            raise SystemExit(f"[mc] mc.yaml {k} 키는 없앰 — 비교는 comparisons (methods · pairs · table · figures)")
    declared = [str(m["name"]) for m in cfg.get("methods") or []]
    try:
        methods, policies, warnings = compare.resolve_methods(cfg.get("methods") or [])
        comparisons, cw = compare.resolve_comparisons(cfg.get("comparisons"), declared, methods)
        _check_table_metrics(comparisons)
        from eval_common.paper_style import method_styles
        method_styles(declared, cfg.get("style"))                # style 키 검사
    except ValueError as e:
        raise SystemExit(f"[mc] {e}")
    warnings += cw
    for w in warnings:
        print(f"[mc] warning: {w}")
    if not methods:
        raise SystemExit("[mc] 실행할 방법이 없음 — mc.yaml methods")
    if args.sweep:
        run_sweep(cfg, methods, policies, declared, workers, boot)
        return
    if args.timing:
        run_timing(cfg, methods, policies, declared, args.workers, boot)
        return
    if args.scale:
        run_scale(cfg, methods, policies, declared, workers, boot,
                  (cfg.get("figures") or {}).get("enabled", True) and not args.no_figs)
        return
    if not comparisons:
        raise SystemExit("[mc] 비교가 없음 — mc.yaml comparisons")
    try:
        seeds = eval_seeds(cfg, int(cfg["n_seeds"]))
    except ValueError as e:
        raise SystemExit(f"[mc] {e}")
    t0 = time.time()
    try:
        env_cfg, forced = compare.run_env_config(policies)
    except ValueError as e:
        raise SystemExit(f"[mc] {e}")
    run_env = compare.run_env_summary(env_cfg, policies)
    out = make_run_dir("mc_evaluation", cfg.get("tag") or "mc")
    print(f"[mc] {len(methods)} methods / {len(policies)} policies  seeds {seeds[0]}..{seeds[-1]} ({len(seeds)})  mode {cfg['mode']}  "
          f"workers {workers}  -> "
          f"{os.path.relpath(out, ROOT)}")
    for p in policies:
        print(f"       {p['label']:<26} {p['describe']} · memory {_mem(p['memory'])} · {p['seed_label']}  {p['model']}"
              + (f"  iteration {p['iteration']}" if p["iteration"] is not None else ""))
    print("       env: " + "  ".join(f"{k} {v}" for k, v in run_env.items()))
    if forced:
        print(f"       모델 값으로 고정한 키: {'; '.join(forced)}")
    try:
        per, ts, env_cfg, forced, _ = compare.run_parallel(policies, seeds, workers, cfg.get("mode", "greedy"))
    except ValueError as e:
        raise SystemExit(f"[mc] {e}")
    info = {p["label"]: p for p in policies}
    metrics = _metrics(cfg, comparisons)
    order = {p["label"]: k for k, p in enumerate(policies)}
    per_seed = sorted(({"seed": r["seed"], "policy": r["policy"], "method": info[r["policy"]]["method"],
                        "model_index": info[r["policy"]]["model_index"], "train_seed": info[r["policy"]]["train_seed"],
                        **{k: r[k] for k in PER_SEED_KEYS + tuple(metrics)}}
                       for r in per), key=lambda r: (r["seed"], order[r["policy"]]))
    prog = compare.progress_bins(ts)
    write_csv(os.path.join(out, "per_seed.csv"), per_seed)
    write_csv(os.path.join(out, "progress.csv"), sorted(prog, key=lambda r: (r["seed"], order[r["policy"]], r["bin"])))
    cfg["methods_resolved"] = [{k: m[k] for k in ("name", "label", "no_model", "memory", "models", "train_seeds")} for m in methods]
    cfg["comparisons_resolved"] = [dict(c, pairs=[list(p) for p in c["pairs"]]) for c in comparisons]
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    text, files = build_outputs(out, cfg, methods, comparisons, policies, per_seed, prog, boot,
                                (cfg.get("figures") or {}).get("enabled", True) and not args.no_figs)
    if warnings:
        with open(os.path.join(out, "summary.txt"), "a") as f:
            f.write("\n".join(["method warnings:"] + [f"  {w}" for w in warnings]) + "\n")
    with open(os.path.join(out, "command.txt"), "w") as f:
        f.write(f"cd {shlex.quote(_CALLER_CWD)}\n{shlex.join([os.path.basename(sys.executable), *sys.argv])}\n")
    write_json(os.path.join(out, "meta.json"), {
        "script": "main_mc.py", "argv": sys.argv[1:], "methods": methods, "policies": policies, "warnings": warnings,
        "env_config_files": [os.path.relpath(f, ROOT) for f in MC_FILES], "run_env": run_env, "env_config_used": env_cfg,
        "forced_checkpoint_keys": forced, "git": git_info(), "seeds": seeds, "workers": workers,
        "decision_time": {"device": "cpu", "torch_threads_per_process": 1, "processes": workers, "cpu_count": os.cpu_count(),
                          "cpu": platform.processor() or platform.machine(),
                          "definition": "decision_ms = 재결정 이벤트마다 단계 합 (env/role/stage_timer.py — 준비: belief 병합 · BFS · "
                                        "덩어리 · 구간 rebalance · 이벤트, 모델 act, env 결정; 시뮬레이션 · 보상 재료 제외), 병렬 "
                                        "실행 중 측정 — 계산 비용 비교는 main_mc.py --timing"},
        "statistics": f"mean ± std over evaluation seeds (training-seed mean per seed); paired difference A - B on the same seeds, "
                      f"95% bootstrap CI ({boot['n']} resamples, seed {boot['seed']}), Wilcoxon signed-rank (n/a if all "
                      f"differences are 0)",
        "files": [os.path.relpath(f, out) for f in files], "elapsed_s": time.time() - t0})
    print("\n" + text)
    print(f"[mc] saved {os.path.relpath(out, ROOT)}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

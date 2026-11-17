"""Monte Carlo 비교 평가 진입점 — mc_evaluation/config/mc.yaml 의 방법 (조합) 들을 같은 평가 seed 집합에서 비교.

    python main_mc.py                                   # mc.yaml methods · pairs, 평가 seed 0 .. n_seeds - 1
    python main_mc.py --n_seeds 3 --tag quick --workers 8
    python main_mc.py --sweep                           # mc.yaml sweep 만 (param 하나씩 바꿔 key_methods 구조율)
    python main_mc.py --replot results/mc_evaluation/<결과 폴더>   # 저장된 per_seed.csv · progress.csv 로 표 · 그림만 다시

방법 = mc.yaml methods 의 {name (조합 이름), label, group, models}. learn 이 없는 조합은 모델 없이 (greedy = 그리디 규칙, cbba =
CBBA), learn 이 있으면 models 의 모델 (학습 seed) 마다 정책 하나 — 모델 폴더에서 판별한 조합이 name 과 다르면 에러, 없거나 로드할 수
없는 경로는 경고하고 건너뜀 (모델이 하나도 없으면 그 방법을 건너뜀, 그 방법이 든 짝 비교도 건너뜀). 평가 seed 마다 학습 seed 평균을
그 방법의 값으로 쓴다 (mc_evaluation/compare.py aggregate).
평가: (정책 × 평가 seed) 작업을 한 워커 풀 (spawn, CPU, torch 스레드 1, eval_common/parallel.py) 에서 실행 — 같은 seed 는 모든 정책에서
같은 맵 · 생존자 · depot (초기 상태 지문 확인). 결과는 정책 · seed 순 정렬 — workers 수와 무관하게 같다 (결정 시간 열 제외).
설정: mc_evaluation/config/mc.yaml (CLI 인자가 우선). 평가 env = mc_evaluation/config/env_mc.yaml → role_mc.yaml → task_mc.yaml 병합
(training/config 와 같은 값으로 유지, tests/role/test_config.py) — 모든 방법에 같은 env. 맵 크기 · 조난자 슬롯 · 에피소드 길이 ·
S 노드 수 (FREE_KEYS = rows, cols, max_targets, max_episode_len, s_max) 는 모델이 있어도 평가 yaml 값을 쓴다.
결과: results/mc_evaluation/<YYYYMMDD_HHMMSS>_<tag>/  table_{main,factor,role_effect,pairs}.{csv,md} (mc_evaluation/tables.py),
      figures/ (mc_evaluation/plots.py), per_seed.csv · progress.csv (캐시 — --replot 입력), summary.csv, summary.txt, config.yaml,
      command.txt, meta.json (방법 · 정책, 실제 env, 결정 시간 측정 장치 · 스레드, git).
      --sweep: results/mc_evaluation/<YYYYMMDD_HHMMSS>_<tag>_sweep/  table_sweep_<param>.{csv,md}, figures/fig_sweep_<param>.*,
      sweep_<param>.csv (값 · 정책 · seed 원자료)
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
    for r in out:                                         # seed · bin · train_seed 는 정수
        for k in ("seed", "bin", "train_seed"):
            if k in r and r[k] == r[k]:
                r[k] = int(r[k])
    return out


def _metrics(cfg):
    from mc_evaluation.tables import TABLE_METRICS
    return list(dict.fromkeys(list(cfg.get("metrics") or []) + list(TABLE_METRICS)))


def _valid_pairs(cfg, names, warnings):
    pairs = []
    for pr in cfg.get("pairs") or []:
        a, b = (str(x) for x in pr)
        if a in names and b in names and a != b:
            pairs.append((a, b))
        else:
            warnings.append(f"pair {a} - {b}: 없는 방법이 있어 건너뜀")
    return pairs


def build_outputs(out, cfg, methods, policies, per, prog, boot, figures=True):
    """표 4 개 · 그림 · summary.csv / summary.txt (시뮬레이션 없이 per · prog 만으로 — --replot 도 같은 함수). 반환 (요약 글, 파일)."""
    from eval_common.io import write_csv
    from mc_evaluation import compare, plots, tables
    names = [m["name"] for m in methods]
    metrics = _metrics(cfg)
    warnings = []
    rows = compare.aggregate(per, policies, metrics)
    summary = compare.summarize(rows, names, metrics, boot)
    pairs = _valid_pairs(cfg, names, warnings)
    key = [n for n in cfg.get("key_methods") or [] if n in names]
    warnings += [f"key_methods {n}: 없는 방법이라 그림에서 뺌" for n in cfg.get("key_methods") or [] if n not in names]
    files = [write_csv(os.path.join(out, "summary.csv"), summary)]
    files += tables.table_main(rows, methods, compare.train_seed_stats(per, policies, list(tables.TABLE_METRICS)), out)
    tf, cells = tables.table_factor(rows, out)
    files += tf
    files += tables.table_role_effect(rows, out)
    files += tables.table_pairs(compare.pair_stats(rows, pairs, "rescue_rate", boot), out, boot["n"])
    if figures:
        pstats = compare.progress_stats(compare.aggregate_progress(prog, policies), names, boot)
        files += plots.make_all(rows, summary, pstats, cells, methods, key, out, cfg.get("figures") or {})
    n_seeds = len({r["seed"] for r in rows})
    text = [f"methods ({n_seeds} evaluation seeds; training seeds per method in n_models)"]
    for m in methods:
        text.append(f"  {m['name']:<24} label {m['label']}  group {m['group']}  models {', '.join(m['models'])}")
    for name in ("table_main", "table_factor", "table_role_effect", "table_pairs"):
        with open(os.path.join(out, name + ".md")) as f:
            text += ["", f"## {name}", f.read().rstrip()]
    if warnings:
        text += ["", "warnings:"] + [f"  {w}" for w in warnings]
    text = "\n".join(text) + "\n"
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(text)
    return text, files


def _methods_from_saved(cfg, per):
    """--replot: config.yaml 의 methods_resolved + per_seed.csv 의 정책 열로 방법 · 정책 목록 (모델은 읽지 않음)."""
    from eval_common.model_loader import combo_of_name
    pols = {}
    for r in per:
        pols.setdefault(r["policy"], {"label": r["policy"], "method": r["method"], "train_seed": r["train_seed"]})
    policies = list(pols.values())
    methods = []
    for m in cfg["methods_resolved"]:
        n = sum(1 for p in policies if p["method"] == m["name"])
        methods.append(dict(m, modes=combo_of_name(m["name"]), n_models=n))
    return methods, policies


def run_sweep(cfg, methods, policies, args, workers, boot):
    """mc.yaml sweep: param 마다 값을 하나씩 넣은 평가 env 로 sweep methods 를 실행 -> table_sweep_<param>, fig_sweep_<param>."""
    from eval_common.io import make_run_dir, write_csv
    from eval_common.stats import mean_std
    from mc_evaluation import compare, plots, tables
    sw = cfg.get("sweep") or {}
    want = cfg.get("key_methods") if sw.get("methods", "key_methods") == "key_methods" else sw.get("methods")
    sel = [m for m in methods if m["name"] in (want or [])]
    pols = [p for p in policies if p["method"] in {m["name"] for m in sel}]
    params = {k: list(v or []) for k, v in (sw.get("params") or {}).items()}
    if not sel or not any(params.values()):
        raise SystemExit("[mc] sweep: 실행할 방법 또는 값이 없음 — mc.yaml sweep.methods / sweep.params")
    seeds = list(range(int(sw.get("n_seeds", 50))))
    out = make_run_dir("mc_evaluation", f"{cfg.get('tag') or 'mc'}_sweep")
    base = compare.eval_env_config()
    print(f"[mc] sweep: {', '.join(m['name'] for m in sel)}  seeds {len(seeds)}  -> {os.path.relpath(out, ROOT)}")
    figs, warn = [], []
    for param, values in params.items():
        if not values:
            continue
        if param not in compare.SWEEP_PARAMS:
            warn.append(f"{param}: 알 수 없는 스윕 param — 건너뜀 ({list(compare.SWEEP_PARAMS)})")
            continue
        results, raw = {}, []
        for v in values:
            results[v] = {}
            try:
                env = compare.sweep_env(base, param, v)
                per, _, _, _ = compare.run_parallel(pols, seeds, workers, cfg.get("mode", "greedy"), env_config=env,
                                                    label=f"{param}={v}")
            except (compare.SkipValue, ValueError, RuntimeError) as e:
                warn.append(f"{param}={v}: 건너뜀 — {str(e).splitlines()[0]}")
                print(f"[mc] warning: {warn[-1]}")
                continue
            rows = compare.aggregate(per, pols, ["rescue_rate"])
            for m in sel:
                x = [r["rescue_rate"] for r in rows if r["policy"] == m["name"]]
                results[v][m["name"]] = mean_std(x) if x else None
            raw += [dict(r, **{param: v}) for r in per]
        write_csv(os.path.join(out, f"sweep_{param}.csv"), raw)
        tables.sweep_table(param, values, results, [m["name"] for m in sel], out)
        figs += plots.fig_sweep(param, values, results, sel, os.path.join(out, "figures"),
                                dpi=int((cfg.get("figures") or {}).get("dpi", 300)))
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    if warn:
        with open(os.path.join(out, "warnings.txt"), "w") as f:
            f.write("\n".join(warn) + "\n")
    print(f"[mc] sweep saved {os.path.relpath(out, ROOT)}" + (f"  ({len(warn)} warnings)" if warn else ""))


def main():
    ap = argparse.ArgumentParser(description="Monte Carlo comparison of methods (mc_evaluation/config/mc.yaml)",
                                 epilog="examples:\n"
                                        "  python main_mc.py                      # mc.yaml methods, n_seeds\n"
                                        "  python main_mc.py --n_seeds 3 --tag quick\n"
                                        "  python main_mc.py --sweep\n"
                                        "  python main_mc.py --replot results/mc_evaluation/<folder>",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--n_seeds", type=int, default=None, help="평가 seed 수 (mc.yaml n_seeds)")
    ap.add_argument("--mode", default=None, choices=["greedy", "sample"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--n_boot", type=int, default=None, help="bootstrap 횟수 (mc.yaml bootstrap.n)")
    ap.add_argument("--workers", type=int, default=None, help="병렬 워커 수 (mc.yaml workers, null = CPU 코어 수 - 2)")
    ap.add_argument("--no-figs", action="store_true")
    ap.add_argument("--sweep", action="store_true", help="mc.yaml sweep 만 실행")
    ap.add_argument("--replot", default=None, help="결과 폴더 — 저장된 per_seed.csv · progress.csv 로 표 · 그림만 다시")
    args = ap.parse_args()

    from eval_common.io import git_info, make_run_dir, write_csv, write_json
    from eval_common.parallel import default_workers
    from mc_evaluation import compare
    from training.config_loader import MC_FILES

    if args.replot:
        out = args.replot if os.path.isabs(args.replot) else os.path.join(_CALLER_CWD, args.replot)
        with open(os.path.join(out, "config.yaml")) as f:
            cfg = yaml.safe_load(f)
        per, prog = _read_rows(os.path.join(out, "per_seed.csv")), _read_rows(os.path.join(out, "progress.csv"))
        methods, policies = _methods_from_saved(cfg, per)
        boot = dict(cfg["bootstrap"], **({"n": args.n_boot} if args.n_boot else {}))
        text, _ = build_outputs(out, cfg, methods, policies, per, prog, boot, not args.no_figs)
        print(text)
        print(f"[mc] replot {os.path.relpath(out, ROOT)} (no simulation)")
        return

    with open(os.path.join(_CALLER_CWD, args.config) if not os.path.isabs(args.config) else args.config) as f:
        cfg = yaml.safe_load(f) or {}
    for k in ("n_seeds", "mode", "tag", "workers"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    boot = dict(cfg.get("bootstrap") or {})
    if args.n_boot:
        boot["n"] = args.n_boot
    cfg["bootstrap"] = boot
    workers = int(cfg.get("workers") or default_workers())
    try:
        methods, policies, warnings = compare.resolve_methods(cfg.get("methods") or [])
    except ValueError as e:
        raise SystemExit(f"[mc] {e}")
    for w in warnings:
        print(f"[mc] warning: {w}")
    if not methods:
        raise SystemExit("[mc] 실행할 방법이 없음 — mc.yaml methods")
    if args.sweep:
        run_sweep(cfg, methods, policies, args, workers, boot)
        return
    seeds = list(range(int(cfg["n_seeds"])))
    t0 = time.time()
    try:
        env_cfg, forced = compare.run_env_config(policies)
    except ValueError as e:
        raise SystemExit(f"[mc] {e}")
    run_env = compare.run_env_summary(env_cfg, policies)
    out = make_run_dir("mc_evaluation", cfg.get("tag") or "mc")
    print(f"[mc] {len(methods)} methods / {len(policies)} policies  seeds {len(seeds)}  mode {cfg['mode']}  workers {workers}  -> "
          f"{os.path.relpath(out, ROOT)}")
    for p in policies:
        print(f"       {p['label']:<26} {p['describe']}  {p['model']}"
              + (f"  iteration {p['iteration']}" if p["iteration"] is not None else ""))
    print("       env: " + "  ".join(f"{k} {v}" for k, v in run_env.items()))
    if forced:
        print(f"       모델 값으로 고정한 키: {'; '.join(forced)}")
    try:
        per, ts, env_cfg, forced = compare.run_parallel(policies, seeds, workers, cfg.get("mode", "greedy"))
    except ValueError as e:
        raise SystemExit(f"[mc] {e}")
    info = {p["label"]: p for p in policies}
    metrics = _metrics(cfg)
    order = {p["label"]: k for k, p in enumerate(policies)}
    per_seed = sorted(({"seed": r["seed"], "policy": r["policy"], "method": info[r["policy"]]["method"],
                        "train_seed": info[r["policy"]]["train_seed"], **{k: r[k] for k in PER_SEED_KEYS + tuple(metrics)}}
                       for r in per), key=lambda r: (r["seed"], order[r["policy"]]))
    prog = compare.progress_bins(ts)
    write_csv(os.path.join(out, "per_seed.csv"), per_seed)
    write_csv(os.path.join(out, "progress.csv"), sorted(prog, key=lambda r: (r["seed"], order[r["policy"]], r["bin"])))
    cfg["methods_resolved"] = [{k: m[k] for k in ("name", "label", "group", "models")} for m in methods]
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    text, files = build_outputs(out, cfg, methods, policies, per_seed, prog, boot,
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
                          "definition": "decision_ms = 재결정 이벤트 step 마다 (모델 act: 관측 + forward + 순서) + env _decide "
                                        "(그리디 규칙 · CBBA 합의 · 행동 적용) 벽시계 시간 평균, 워커 프로세스 단위 측정"},
        "statistics": f"mean ± std over evaluation seeds (training-seed mean per seed); paired difference A - B on the same seeds, "
                      f"95% bootstrap CI ({boot['n']} resamples, seed {boot['seed']}), Wilcoxon signed-rank (n/a if all "
                      f"differences are 0)",
        "files": [os.path.relpath(f, out) for f in files], "elapsed_s": time.time() - t0})
    print("\n" + text)
    print(f"[mc] saved {os.path.relpath(out, ROOT)}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

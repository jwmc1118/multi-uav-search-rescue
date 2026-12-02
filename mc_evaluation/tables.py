"""main_mc 표 — mc_evaluation/compare.py 의 방법 · 평가 seed 행 (학습 seed 평균) 로 만든다. 지표 이름 = paper_style.LABEL, 좋은 방향 =
paper_style.BETTER.

비교마다 (mc.yaml comparisons, tables/):
    comparison_main    tables/<id>_main.{csv,md,tex} — 행 = 방법 (label), 열 = 그 비교의 table 지표: 평균 [95% bootstrap CI] (평가 seed
                       기준, 학습 seed 평균) + 지표마다 학습 seed 간 표준편차 열 (학습 seed 별 평균의 std, ddof 1 — 모델 없는 방법 ·
                       모델 1 개 방법은 —). tex 는 지표마다 가장 좋은 평균을 굵게 (방향이 없는 지표는 굵게 안 함)
    comparison_pairs   tables/<id>_pairs.{csv,md,tex} — 짝 (A, B) x table 지표: 평가 seed 짝 차이 A − B 평균 · 95% bootstrap CI ·
                       승 / 무 / 패 (A 가 좋은 쪽) · Wilcoxon p, 학습 seed 단위 Welch t 95% CI (학습 seed 별 평균끼리, 모델 없는 방법
                       = 상수) · A 의 가장 나쁜 seed 가 B 의 가장 좋은 seed 보다 좋은가 (모델 1 개 방법이 든 짝은 —)
부록 (확인용):
    table_all          table_all.{csv,md} — 모든 방법 x TABLE_METRICS: 평균 ± 표준편차 (평가 seed 기준) + 학습 seed 가 2 개 이상인 방법이
                       있으면 지표마다 "학습 seed 평균의 평균 ± 학습 seed 간 표준편차" 열 (해당 없는 방법은 —). 결정 시간 각주 (병렬
                       실행 중 측정 — 계산 비용 비교는 --timing)
    sweep_table        스윕 param 값 x (sweep.params metrics 지표 x 방법) 평균 [95% CI]
--scale (main_mc.py run_scale, 면적 배율 k — mc.yaml scale):
    scale_table        table_scale.{csv,md,tex} — 행 = 방법, 열 = 배율 x 지표: 평균 [95% CI] (평가 seed, 학습 seed 평균) + 학습 seed 간
                       표준편차 (모델 2 개 이상인 방법이 있을 때 — 없는 방법은 —)
    scale_pairs        table_scale_pairs.{csv,md,tex} — 배율 x 짝 x 지표: comparison_pairs 와 같은 열 (평가 seed 짝 차이 · CI · 승무패 ·
                       Wilcoxon p, 학습 seed Welch CI · 분리 판정)
--timing (main_mc.py run_timing):
    compute_table      tables/compute.{csv,md,tex} — 행 = 방법, 열 = 파라미터 수 (learn 인 actor 네트워크별 + 합계, 모델 없는 방법 —),
                       추론 ms / UAV 결정, 단계별 ms / 이벤트 (env/role/stage_timer.py STAGES), decision_ms, 이벤트 수 / 에피소드:
                       평균 [95% bootstrap CI] (평가 seed 기준, 학습 seed 평균)
"""
import os

import numpy as np

from eval_common.io import latex_escape, latex_table, write_table
from eval_common.paper_style import BETTER, LABEL, STAGE_NAMES
from eval_common.stats import bootstrap_ci, mean_std
from mc_evaluation.compare import train_pair_stats, train_seed_means, train_seed_std

TABLE_METRICS = ("rescue_rate", "expired", "discover_to_rescue_mean", "discover_time_mean", "conflict_concurrent",
                 "decision_ms", "cbba_rounds", "cbba_rounds_max", "cbba_cap_hits", "rescue_fallback", "rescue_fallback_explore",
                 "rescue_fallback_return", "rule_unassigned", "rule_unassigned_explore", "rule_unassigned_return",
                 *(f"t_{k}_ms" for k in STAGE_NAMES))
COMPUTE_METRICS = ("infer_ms_per_uav", *(f"t_{k}_ms" for k in STAGE_NAMES), "decision_ms", "decision_events")   # compute_table 열
CBBA_ONLY = ("cbba_rounds", "cbba_rounds_max", "cbba_cap_hits")        # rescue cbba 조합만 (그 밖은 —)
FALLBACK_ONLY = ("rescue_fallback", "rescue_fallback_explore", "rescue_fallback_return")   # role learn + rescue llf / cbba 조합만
RULE_ONLY = ("rule_unassigned", "rule_unassigned_explore", "rule_unassigned_return")       # 규칙 role (llf / cbba) 조합만
DASH = "—"
NOTE_CONST = ("Training-seed columns: methods without a learned component (no model) have no training seeds; their value is "
              "treated as a constant (zero variance, Welch df = n_A − 1). '—' = a method with a single trained model.")
NOTE_DECISION = ("decision_ms and t_*_ms: measured during the parallel evaluation (workers share the CPU); use the --timing "
                 "results (one worker, one torch thread) for the compute-cost comparison. Decision time per re-decision event = "
                 "preparation (belief merge, BFS distances, frontier clustering, segment rebalance, events) + model act + env "
                 "decision, without simulation and reward bookkeeping. Methods without a model build only the assignment and "
                 "exploration inputs (no GNN observation: t_obs_gnn_ms = 0).")


def lab(metric):
    return LABEL.get(metric, metric)


def pm(mu, sd):
    return DASH if mu is None or mu != mu else f"{mu:.3f} ± {sd:.3f}"


def mci(mu, lo, hi):
    return DASH if mu is None or mu != mu else f"{mu:.3f} [{lo:.3f}, {hi:.3f}]"


def _vals(rows, name, metric):
    x = np.array([r[metric] for r in rows if r["policy"] == name], float)
    return x[np.isfinite(x)]


def _stat(rows, name, metric):
    x = _vals(rows, name, metric)
    if not len(x):
        return None, None
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def ci_stat(rows, name, metric, boot):
    """(평균, 95% CI 하한, 상한) — 평가 seed 기준 bootstrap (값이 없으면 (None, None, None))."""
    x = _vals(rows, name, metric)
    if not len(x):
        return None, None, None
    lo, hi = bootstrap_ci(x, boot["n"], boot["alpha"], boot["seed"])
    return mean_std(x)[0], lo, hi


def _applies(method, metric):
    m = method["modes"]
    if metric in CBBA_ONLY:
        return m["rescue"] == "cbba"
    if metric in FALLBACK_ONLY:
        return m["role"] == "learn" and m["rescue"] in ("llf", "cbba")
    if metric in RULE_ONLY:
        return m["role"] != "learn"
    return True


def _mem(m):
    return DASH if m["memory"] is None else ("on" if m["memory"] else "off")      # None = 모델 없는 조합 (행동과 무관)


def table_all(rows, methods, per, policies, out):
    """부록: 모든 방법 x TABLE_METRICS (평균 ± 표준편차, 평가 seed), 학습 seed 가 2 개 이상인 방법이 있으면 학습 seed 열."""
    tmeans = {k: train_seed_means(per, policies, k) for k in TABLE_METRICS}
    multi = any(train_seed_std(tmeans["rescue_rate"][m["name"]], m) is not None for m in methods)
    header = ["method", "label", "memory", "n_models"]
    for k in TABLE_METRICS:
        header.append(lab(k))
        if multi:
            header.append(f"{lab(k)} (train seeds)")
    body = []
    for m in methods:
        line = [m["name"], m["label"], _mem(m), str(m["n_models"])]
        for k in TABLE_METRICS:
            line.append(pm(*_stat(rows, m["name"], k)) if _applies(m, k) else DASH)
            if multi:
                tm = tmeans[k][m["name"]]
                sd = train_seed_std(tm, m)
                line.append(pm(float(np.nanmean(tm)), sd) if sd is not None and _applies(m, k) else DASH)
        body.append(line)
    return write_table(os.path.join(out, "table_all"), header, body, notes=[f"Note: {NOTE_DECISION}"])


def _bold_best(cells, values, metric):
    """values = 방법별 평균 (None 가능). 좋은 방향 (BETTER) 의 최댓값 칸을 \\textbf (동률 모두)."""
    d = BETTER.get(metric)
    ok = [v for v in values if v is not None and v == v]
    if d is None or len(ok) < 2:
        return cells
    best = max(d * v for v in ok)
    return [f"\\textbf{{{c}}}" if v is not None and v == v and abs(d * v - best) < 1e-12 else c for c, v in zip(cells, values)]


def comparison_main(comp, rows, methods, per, policies, boot, out):
    """tables/<id>_main.{csv,md,tex}. 반환 파일 목록."""
    by = {m["name"]: m for m in methods}
    ms = [by[n] for n in comp["methods"]]
    header = ["Method"]
    for k in comp["table"]:
        header += [f"{lab(k)} (mean [95% CI])", f"{lab(k)} train-seed std"]
    tex_header = ["Method"] + [h for k in comp["table"] for h in (latex_escape(lab(k)), r"$\sigma_\mathrm{train}$")]
    body, tex_cols = [[m["label"]] for m in ms], [[latex_escape(m["label"])] for m in ms]
    for k in comp["table"]:
        st = [ci_stat(rows, m["name"], k, boot) for m in ms]
        sds = [train_seed_std(train_seed_means(per, policies, k)[m["name"]], m) for m in ms]
        txt = [mci(*s) for s in st]
        sd_txt = [DASH if sd is None else f"{sd:.3f}" for sd in sds]
        for line, t, sd in zip(body, txt, sd_txt):
            line += [t, sd]
        tx = ["--" if s[0] is None else f"{s[0]:.3f} [{s[1]:.3f}, {s[2]:.3f}]" for s in st]
        tx = _bold_best(tx, [s[0] for s in st], k)
        for line, t, sd in zip(tex_cols, tx, sd_txt):
            line += [t, latex_escape(sd)]
    base = os.path.join(out, "tables", f"{comp['id']}_main")
    os.makedirs(os.path.dirname(base), exist_ok=True)
    notes = [f"Mean over evaluation seeds (each seed = mean of the training seeds) with 95% bootstrap CI ({boot['n']} "
             f"resamples); train-seed std = std (ddof 1) of the per-training-seed means. '—' = no model or a single model."]
    files = write_table(base, header, body, notes=notes)
    files.append(latex_table(base + ".tex", tex_header, tex_cols, col_align="l" + "rr" * len(comp["table"]),
                             caption=latex_escape(comp["title"]), label=f"tab:{comp['id']}", notes=[latex_escape(n) for n in notes]))
    return files


def comparison_pairs(comp, pair_rows, rows, methods, per, policies, boot, out):
    """tables/<id>_pairs.{csv,md,tex} — pair_rows = compare.pair_stats (이 비교의 짝 x table 지표). 반환 파일 목록."""
    by = {m["name"]: m for m in methods}
    header = ["A", "B", "metric", "mean diff (A − B)", f"95% bootstrap CI ({boot['n']})", "win / tie / loss", "Wilcoxon p",
              "n eval seeds", "train-seed Welch 95% CI", "A worst > B best"]
    body, tex = [], []
    cache = {}
    for r in pair_rows:
        k = r["metric"]
        if k not in cache:
            cache[k] = train_seed_means(per, policies, k)
        ts = train_pair_stats(cache[k][r["a"]], cache[k][r["b"]], by[r["a"]], by[r["b"]], k, boot["alpha"])
        welch = DASH if ts is None else f"{ts['mean']:+.3f} [{ts['lo']:+.3f}, {ts['hi']:+.3f}]"
        sep = DASH if ts is None or ts["separated"] is None else ("yes" if ts["separated"] else "no")
        p = "n/a" if r["p_wilcoxon"] != r["p_wilcoxon"] else f"{r['p_wilcoxon']:.3f}"
        line = [by[r["a"]]["label"], by[r["b"]]["label"], lab(k), f"{r['mean']:+.3f}", f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]",
                f"{r['win']} / {r['tie']} / {r['loss']}", p, str(r["n"]), welch, sep]
        body.append(line)
        tex.append([latex_escape(c) for c in line])
    base = os.path.join(out, "tables", f"{comp['id']}_pairs")
    os.makedirs(os.path.dirname(base), exist_ok=True)
    notes = ["Evaluation-seed pairs: A − B on the same evaluation seeds (each seed = mean of the training seeds); win = A better "
             "(higher or lower by metric); Wilcoxon signed-rank (n/a if all differences are 0).", NOTE_CONST,
             "'A worst > B best': the worst training seed of A is better than the best training seed of B (by metric direction)."]
    files = write_table(base, header, body, notes=notes)
    files.append(latex_table(base + ".tex", [latex_escape(h) for h in header], tex, col_align="lll" + "r" * 7,
                             caption=latex_escape(comp["title"] + " (paired comparison)"), label=f"tab:{comp['id']}_pairs",
                             notes=[latex_escape(n) for n in notes]))
    return files


def sweep_table(param, values, results, methods, metrics, out):
    """table_sweep_<param>.{csv,md} — 행 = param 값, 열 = 지표 x 방법 (label): 평균 [95% CI].
    results = {값: {지표: {방법: (평균, CI 하한, 상한) | None}}} (건너뛴 값은 {})."""
    header = [param] + [f"{lab(k)} — {m['label']}" for k in metrics for m in methods]
    body = [[str(v)] + [mci(*results[v][k][m["name"]]) if results[v].get(k, {}).get(m["name"]) else DASH
                        for k in metrics for m in methods] for v in values]
    return write_table(os.path.join(out, f"table_sweep_{param}"), header, body,
                       notes=["Mean [95% bootstrap CI] over evaluation seeds (each seed = mean over the training seeds); "
                              "'—' = value skipped or no result."])


def compute_table(rows, methods, params, boot, out):
    """tables/compute.{csv,md,tex} — params = {방법: {네트워크: 수, total} | None (모델 없음)}. 반환 파일 목록."""
    nets = [k for k in ("role", "rescue", "explore") if any((params.get(m["name"]) or {}).get(k) for m in methods)]
    header = ["Method"] + [f"params {k}" for k in nets] + ["params total"] + [lab(k) for k in COMPUTE_METRICS]
    body, tex = [], []
    for m in methods:
        pc = params.get(m["name"])
        cells = [DASH if not pc or k not in pc else f"{pc[k]:,}" for k in nets] + [DASH if not pc else f"{pc['total']:,}"]
        st = [ci_stat(rows, m["name"], k, boot) for k in COMPUTE_METRICS]
        vals = [mci(*x) if k != "decision_events" else (DASH if x[0] is None else f"{x[0]:.1f} [{x[1]:.1f}, {x[2]:.1f}]")
                for k, x in zip(COMPUTE_METRICS, st)]
        body.append([m["label"]] + cells + vals)
        tex.append([latex_escape(c) for c in body[-1]])
    base = os.path.join(out, "tables", "compute")
    os.makedirs(os.path.dirname(base), exist_ok=True)
    notes = [f"Mean [95% bootstrap CI, {boot['n']} resamples] over evaluation seeds (each seed = mean over the training seeds; "
             "per-episode values are means per re-decision event). One worker process, one torch thread (CPU). Parameters = "
             "actor networks of the learned components (critics are not used at evaluation). Inference ms / UAV decision = "
             "network inference time / number of deciding UAVs. Stages: " + "; ".join(f"{v} (t_{k}_ms)" for k, v in
                                                                                       STAGE_NAMES.items()) + ".",
             "decision_ms = sum of the stages = preparation of the decision (belief merge, BFS, frontier clustering, segment "
             "rebalance, events) + model act + env decision, without simulation and reward bookkeeping."]
    files = write_table(base, header, body, notes=notes)
    files.append(latex_table(base + ".tex", [latex_escape(h) for h in header], tex, col_align="l" + "r" * (len(header) - 1),
                             caption="Computation cost per re-decision event", label="tab:compute",
                             notes=[latex_escape(n) for n in notes]))
    return files


def scale_table(by_k, methods, policies, metrics, boot, out):
    """by_k = {배율: (방법 · 평가 seed 행 (compare.aggregate), 정책 행 (per))}. 반환 파일 목록."""
    ks = list(by_k)
    multi = any(m["n_models"] >= 2 and not m["no_model"] for m in methods)
    header, tex_header = ["Method"], ["Method"]
    for k in ks:
        for x in metrics:
            header.append(f"k={k:g} {lab(x)} (mean [95% CI])")
            tex_header.append(latex_escape(f"k={k:g} {lab(x)}"))
            if multi:
                header.append(f"k={k:g} {lab(x)} train-seed std")
                tex_header.append(r"$\sigma_\mathrm{train}$")
    body, tex = [], []
    for m in methods:
        line = [m["label"]]
        for k in ks:
            rows, per = by_k[k]
            for x in metrics:
                line.append(mci(*ci_stat(rows, m["name"], x, boot)))
                if multi:
                    sd = train_seed_std(train_seed_means(per, policies, x)[m["name"]], m)
                    line.append(DASH if sd is None else f"{sd:.3f}")
        body.append(line)
        tex.append([latex_escape(c) for c in line])
    notes = [f"k = area scale (zero-shot; items scaled by mc.yaml scale.rules — values per k in scale_values.md / config.yaml). "
             f"Mean [95% bootstrap CI, {boot['n']} resamples] "
             "over evaluation seeds (each seed = mean of the training seeds); train-seed std = std (ddof 1) of the per-training-seed "
             "means. '—' = no model, a single model, or not applicable."]
    files = write_table(os.path.join(out, "table_scale"), header, body, notes=notes)
    files.append(latex_table(os.path.join(out, "table_scale.tex"), tex_header, tex, col_align="l" + "r" * (len(header) - 1),
                             caption="Zero-shot scaling", label="tab:scale", notes=[latex_escape(n) for n in notes]))
    return files


def scale_pairs(by_k, pairs, methods, policies, metrics, boot, out):
    """table_scale_pairs.{csv,md,tex} — 배율마다 pairs x metrics (compare.pair_stats + 학습 seed Welch, comparison_pairs 와 같은 열)."""
    from mc_evaluation.compare import pair_stats
    by = {m["name"]: m for m in methods}
    header = ["k", "A", "B", "metric", "mean diff (A − B)", f"95% bootstrap CI ({boot['n']})", "win / tie / loss", "Wilcoxon p",
              "n eval seeds", "train-seed Welch 95% CI", "A worst > B best"]
    body = []
    for k, (rows, per) in by_k.items():
        cache = {}
        for r in pair_stats(rows, pairs, metrics, boot):
            x = r["metric"]
            if x not in cache:
                cache[x] = train_seed_means(per, policies, x)
            ts = train_pair_stats(cache[x][r["a"]], cache[x][r["b"]], by[r["a"]], by[r["b"]], x, boot["alpha"])
            welch = DASH if ts is None else f"{ts['mean']:+.3f} [{ts['lo']:+.3f}, {ts['hi']:+.3f}]"
            sep = DASH if ts is None or ts["separated"] is None else ("yes" if ts["separated"] else "no")
            p = "n/a" if r["p_wilcoxon"] != r["p_wilcoxon"] else f"{r['p_wilcoxon']:.3f}"
            body.append([f"{k:g}", by[r["a"]]["label"], by[r["b"]]["label"], lab(x), f"{r['mean']:+.3f}",
                         f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]", f"{r['win']} / {r['tie']} / {r['loss']}", p, str(r["n"]), welch,
                         sep])
    notes = ["Per scale k: A − B on the same evaluation seeds (each seed = mean of the training seeds); win = A better (by metric "
             "direction); Wilcoxon signed-rank (n/a if all differences are 0).", NOTE_CONST,
             "'A worst > B best': the worst training seed of A is better than the best training seed of B (by metric direction)."]
    files = write_table(os.path.join(out, "table_scale_pairs"), header, body, notes=notes)
    files.append(latex_table(os.path.join(out, "table_scale_pairs.tex"), [latex_escape(h) for h in header],
                             [[latex_escape(c) for c in line] for line in body], col_align="rlll" + "r" * 7,
                             caption="Zero-shot scaling (paired comparison)", label="tab:scale_pairs",
                             notes=[latex_escape(n) for n in notes]))
    return files

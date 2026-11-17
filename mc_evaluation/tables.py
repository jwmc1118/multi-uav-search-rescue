"""main_mc 표 (CSV + Markdown, 소수 셋째 자리) — mc_evaluation/compare.py 의 방법 · 평가 seed 행 (학습 seed 평균) 로 만든다.

    table_main         모든 방법 x TABLE_METRICS: 평균 ± 표준편차 (평가 seed 기준), group 순서로 묶음. 학습 seed 가 2 개 이상인
                       방법이 있으면 지표마다 "학습 seed 평균의 평균 ± 학습 seed 간 표준편차" 열을 추가 (해당 없는 방법은 —)
    table_factor       role learn 조합: 행 rescue {greedy, cbba, learn}, 열 explore {greedy, learn} 의 구조율 평균 ± 표준편차,
                       마지막 열 = 탐색 학습 효과 (learn − greedy 평균 차이). 없는 칸 —
    table_role_effect  (greedy_greedy_greedy, learn_greedy_greedy), (cbba_cbba_greedy, learn_cbba_greedy): 구조율 둘과 차이
                       (같은 평가 seed 의 학습 − 기준선 차이 평균 ± 표준편차)
    table_pairs        mc.yaml pairs 마다 구조율 차이 A − B 평균, seed 별 차이의 95% bootstrap CI, 승 / 무 / 패 seed 수 (A 가 큼 / 같음 /
                       작음), Wilcoxon signed-rank p (차이가 모두 0 이거나 scipy 가 없으면 n/a)
    sweep_table        스윕 param 값 x 방법의 구조율 평균 ± 표준편차
"""
import os

import numpy as np

from eval_common.io import write_table
from eval_common.paper_style import LABEL
from mc_evaluation.compare import FACTOR_EXPLORE, FACTOR_RESCUE, factor_cells

TABLE_METRICS = ("rescue_rate", "expired", "discover_to_rescue_mean", "discover_time_mean", "conflict_concurrent",
                 "decision_ms", "cbba_rounds", "cbba_rounds_max", "cbba_cap_hits", "rescue_fallback")
CBBA_ONLY = ("cbba_rounds", "cbba_rounds_max", "cbba_cap_hits")        # rescue cbba 조합만 (그 밖은 —)
FALLBACK_ONLY = ("rescue_fallback",)                                  # role learn · rescue cbba 조합만
ROLE_EFFECT = (("greedy_greedy_greedy", "learn_greedy_greedy"), ("cbba_cbba_greedy", "learn_cbba_greedy"))
DASH = "—"


def pm(mu, sd):
    return DASH if mu is None or mu != mu else f"{mu:.3f} ± {sd:.3f}"


def _stat(rows, name, metric):
    x = np.array([r[metric] for r in rows if r["policy"] == name], float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None, None
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def _applies(method, metric):
    m = method["modes"]
    if metric in CBBA_ONLY:
        return m["rescue"] == "cbba"
    if metric in FALLBACK_ONLY:
        return m["rescue"] == "cbba" and m["role"] == "learn"
    return True


def grouped(methods):
    """group 순서 (처음 나온 순) 로 묶은 방법 목록 (같은 group 안은 config 순서)."""
    order = list(dict.fromkeys(m["group"] for m in methods))
    return sorted(methods, key=lambda m: order.index(m["group"]))


def table_main(rows, methods, train_stats, out):
    multi = bool(train_stats)
    header = ["method", "label", "group", "n_models"]
    for k in TABLE_METRICS:
        header.append(LABEL.get(k, k))
        if multi:
            header.append(f"{LABEL.get(k, k)} (train seeds)")
    body = []
    for m in grouped(methods):
        line = [m["name"], m["label"], m["group"], str(m["n_models"])]
        for k in TABLE_METRICS:
            line.append(pm(*_stat(rows, m["name"], k)) if _applies(m, k) else DASH)
            if multi:
                ts = train_stats.get(m["name"], {}).get(k)
                line.append(pm(*ts) if ts and _applies(m, k) else DASH)
        body.append(line)
    return write_table(os.path.join(out, "table_main"), header, body)


def table_factor(rows, out):
    cells = factor_cells(rows)
    header = ["rescue \\ explore"] + list(FACTOR_EXPLORE) + ["explore learning effect (learn − greedy)"]
    body = []
    for rs in FACTOR_RESCUE:
        g, l = cells[(rs, "greedy")], cells[(rs, "learn")]
        eff = f"{l[0] - g[0]:+.3f}" if g and l else DASH
        body.append([rs, pm(*g) if g else DASH, pm(*l) if l else DASH, eff])
    return write_table(os.path.join(out, "table_factor"), header, body), cells


def table_role_effect(rows, out):
    header = ["baseline", "learned role", "rescue rate (baseline)", "rescue rate (learned role)", "difference (learned − baseline)"]
    body = []
    for a, b in ROLE_EFFECT:
        ra = {r["seed"]: r["rescue_rate"] for r in rows if r["policy"] == a}
        rb = {r["seed"]: r["rescue_rate"] for r in rows if r["policy"] == b}
        if not ra or not rb:
            body.append([a, b, pm(*_stat(rows, a, "rescue_rate")), pm(*_stat(rows, b, "rescue_rate")), DASH])
            continue
        d = np.array([rb[s] - ra[s] for s in sorted(set(ra) & set(rb))], float)
        body.append([a, b, pm(*_stat(rows, a, "rescue_rate")), pm(*_stat(rows, b, "rescue_rate")),
                     f"{d.mean():+.3f} ± {d.std(ddof=1) if len(d) > 1 else 0.0:.3f}"])
    return write_table(os.path.join(out, "table_role_effect"), header, body)


def table_pairs(pairs, out, n_boot):
    header = ["A", "B", "mean difference (A − B)", f"95% bootstrap CI ({n_boot})", "win / tie / loss", "Wilcoxon p", "n seeds"]
    body = [[r["a"], r["b"], f"{r['mean']:+.3f}", f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]",
             f"{r['win']} / {r['tie']} / {r['loss']}", "n/a" if r["p_wilcoxon"] != r["p_wilcoxon"] else f"{r['p_wilcoxon']:.3f}",
             str(r["n"])] for r in pairs]
    return write_table(os.path.join(out, "table_pairs"), header, body)


def sweep_table(param, values, results, names, out):
    """results = {값: {방법: (평균, 표준편차) | None (건너뜀)}}."""
    header = [param] + names
    body = [[str(v)] + [pm(*results[v][n]) if results[v].get(n) else DASH for n in names] for v in values]
    return write_table(os.path.join(out, f"table_sweep_{param}"), header, body)

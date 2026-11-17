"""main_mc 그림 (eval_common/paper_style.py 스타일, 그림마다 PDF + PNG + 원자료 CSV). 방법 색 · 마커는 조합 이름 별 고정
(paper_style.policy_styles), 범례 · 눈금은 mc.yaml label.

    fig_rescue_all       모든 방법의 구조율 box plot (평가 seed 분포, 학습 seed 평균), group 사이 세로 구분선
    fig_factor           table_factor heatmap (role learn: rescue x explore 구조율, 값 표기, 없는 칸 회색)
    fig_cumulative       key_methods: 에피소드 진행률 (%) 에 따른 누적 구조 비율 (실선) · 누적 발견 비율 (점선), 평균 ± 표준편차 음영
    fig_rescue_time      key_methods: 평균 구조 시간 (발견 -> 구조 step) box plot
    fig_sweep_<param>    스윕: x = param 값, y = 구조율 평균 ± 표준편차, 방법별 곡선
    보조 (key_methods): fig_compare_roles (진행률별 역할 비율), fig_compare_conflict (할당 충돌 (a) 동시 추격 (b) 헛걸음 (c) 낭비 step
                       (d) 구조 결정당 동시 추격, 평균 + 95% CI), fig_compare_conflict_time (진행률 10 % 구간별 동시 추격 수)
    (진행률 = step / 그 에피소드 길이, 10 % 구간 — mc_evaluation/compare.py progress_bins)
"""
import os

import numpy as np

from eval_common import paper_style as ps
from eval_common.paper_style import LABEL
from mc_evaluation.compare import FACTOR_EXPLORE, FACTOR_RESCUE


def _rows(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def _labels(methods):
    return {m["name"]: m["label"] for m in methods}


def _box(ax, rows, methods, metric, sty):
    data = [np.array([r[metric] for r in rows if r["policy"] == m["name"]], float) for m in methods]
    data = [d[np.isfinite(d)] for d in data]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=True,
                    medianprops={"color": "black", "linewidth": 0.8}, flierprops={"markersize": 2})
    for patch, m in zip(bp["boxes"], methods):
        patch.set_facecolor(sty[m["name"]]["color"])
        patch.set_alpha(0.75)
    ax.set_xticks(range(1, len(methods) + 1))
    ax.set_xticklabels([m["label"] for m in methods], rotation=30, ha="right")
    ax.grid(axis="x", visible=False)
    return [{"method": m["name"], "label": m["label"], "seed": r["seed"], metric: r[metric]}
            for m in methods for r in rows if r["policy"] == m["name"]]


def fig_rescue_all(rows, methods, out, width="double", dpi=300):
    sty = ps.policy_styles([m["name"] for m in methods])
    fig, ax = ps.figure(width, 2.6)
    data = _box(ax, rows, methods, "rescue_rate", sty)
    for k in range(1, len(methods)):                              # group 이 바뀌는 곳에 구분선 + group 이름
        if methods[k]["group"] != methods[k - 1]["group"]:
            ax.axvline(k + 0.5, color="0.4", ls="--", lw=0.7)
    starts = [k for k in range(len(methods)) if k == 0 or methods[k]["group"] != methods[k - 1]["group"]]
    for a, b in zip(starts, starts[1:] + [len(methods)]):
        ax.text((a + b + 1) / 2, 1.02, methods[a]["group"], transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7)
    ax.set_ylabel(LABEL["rescue_rate"])
    return ps.save(fig, os.path.join(out, "fig_rescue_all"), data, dpi)


def fig_factor(cells, out, width="single", dpi=300):
    fig, ax = ps.figure(width, 2.4)
    mat = np.array([[cells[(rs, ex)][0] if cells[(rs, ex)] else np.nan for ex in FACTOR_EXPLORE] for rs in FACTOR_RESCUE])
    cmap = __import__("matplotlib").cm.get_cmap("viridis").copy()
    cmap.set_bad("0.8")                                            # 없는 칸 = 회색
    im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, aspect="auto")
    for i, rs in enumerate(FACTOR_RESCUE):
        for j, ex in enumerate(FACTOR_EXPLORE):
            c = cells[(rs, ex)]
            ax.text(j, i, f"{c[0]:.3f}\n± {c[1]:.3f}" if c else "—", ha="center", va="center", fontsize=7,
                    color="white" if c and c[0] < np.nanmean(mat) else "black")
    ax.set_xticks(range(len(FACTOR_EXPLORE)))
    ax.set_xticklabels([f"explore {e}" for e in FACTOR_EXPLORE])
    ax.set_yticks(range(len(FACTOR_RESCUE)))
    ax.set_yticklabels([f"rescue {r}" for r in FACTOR_RESCUE])
    ax.grid(False)
    fig.colorbar(im, ax=ax, label=LABEL["rescue_rate"])
    data = [{"rescue": rs, "explore": ex, "mean": cells[(rs, ex)][0] if cells[(rs, ex)] else None,
             "std": cells[(rs, ex)][1] if cells[(rs, ex)] else None} for rs in FACTOR_RESCUE for ex in FACTOR_EXPLORE]
    return ps.save(fig, os.path.join(out, "fig_factor"), data, dpi)


def fig_cumulative(pstats, methods, out, width="single", dpi=300):
    sty = ps.policy_styles([m["name"] for m in methods])
    fig, ax = ps.figure(width, 2.5)
    for m in methods:
        rows = [r for r in pstats if r["policy"] == m["name"]]
        x = [r["progress"] for r in rows]
        c = sty[m["name"]]["color"]
        for key, ls in (("cum_rescue_rate", "-"), ("cum_discover_rate", "--")):
            mu = np.array([r[f"{key}_mean"] for r in rows])
            sd = np.array([r[f"{key}_std"] for r in rows])
            ax.plot(x, mu, color=c, ls=ls, marker=sty[m["name"]]["marker"] if ls == "-" else None, ms=2.5)
            ax.fill_between(x, mu - sd, mu + sd, color=c, alpha=0.12 if ls == "-" else 0.06, linewidth=0)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=sty[m["name"]]["color"], marker=sty[m["name"]]["marker"], ms=3, label=m["label"])
               for m in methods]
    handles += [Line2D([], [], color="0.3", ls="-", label="rescued"), Line2D([], [], color="0.3", ls="--", label="discovered")]
    ax.legend(handles=handles, loc="lower right", fontsize=6)
    ax.set_xlabel("Episode progress (%)")
    ax.set_ylabel("Cumulative ratio of survivors")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1.02)
    return ps.save(fig, os.path.join(out, "fig_cumulative"),
                   [{k: v for k, v in r.items() if k in ("policy", "bin", "progress", "n") or k.startswith("cum_")}
                    for r in pstats if r["policy"] in {m["name"] for m in methods}], dpi)


def fig_rescue_time(rows, methods, out, width="single", dpi=300):
    sty = ps.policy_styles([m["name"] for m in methods])
    fig, ax = ps.figure(width, 2.4)
    data = _box(ax, rows, methods, "discover_to_rescue_mean", sty)
    ax.set_ylabel("Mean rescue time (steps, discovery → rescue)")
    return ps.save(fig, os.path.join(out, "fig_rescue_time"), data, dpi)


def fig_sweep(param, values, results, methods, out, width="single", dpi=300):
    """results = {값: {방법: (평균, 표준편차) | None}}."""
    sty = ps.policy_styles([m["name"] for m in methods])
    fig, ax = ps.figure(width, 2.4)
    data = []
    for m in methods:
        pts = [(v, *results[v][m["name"]]) for v in values if results[v].get(m["name"])]
        if not pts:
            continue
        x, mu, sd = (np.array(c, float) for c in zip(*pts))
        c = sty[m["name"]]["color"]
        ax.plot(x, mu, color=c, marker=sty[m["name"]]["marker"], ms=3, label=m["label"])
        ax.fill_between(x, mu - sd, mu + sd, color=c, alpha=0.12, linewidth=0)
        data += [{"method": m["name"], param: v, "mean": a, "std": b} for v, a, b in pts]
    ax.set_xlabel(param)
    ax.set_ylabel(LABEL["rescue_rate"])
    ax.legend(loc="best", fontsize=6)
    return ps.save(fig, os.path.join(out, f"fig_sweep_{param}"), data, dpi)


def fig_compare_roles(pstats, labels, out, width="double", dpi=300):
    keys = ("explore", "rescue", "return")
    fig, axes = ps.figure(width, 2.0, ncols=len(labels), squeeze=False, sharey=True)
    for ax, lab in zip(axes[0], labels):
        rows = [r for r in pstats if r["policy"] == lab]
        x = [0.0] + [r["progress"] for r in rows]                 # 구간 평균을 구간 오른쪽 끝에 두고 0 % 는 첫 구간 값
        ys = [[rows[0][f"role_{k}_mean"]] + [r[f"role_{k}_mean"] for r in rows] for k in keys]
        ax.stackplot(x, *ys, colors=[ps.ROLE_COLORS[k] for k in keys], labels=["EXPLORE", "RESCUE", "RETURN"], alpha=0.85,
                     linewidth=0, step="pre")
        ax.set_title(lab, fontsize=7.5)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Episode progress (%)")
        ax.grid(False)
    axes[0][0].set_ylabel("Role share of UAVs")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    return ps.save(fig, os.path.join(out, "fig_compare_roles"),
                   [{k: v for k, v in r.items() if k in ("policy", "bin", "progress", "n") or k.startswith("role_")}
                    for r in pstats], dpi)


def fig_compare_conflict(summary, labels, out, width="double", dpi=300):
    """(a) 동시 추격, (b) 헛걸음, (c) 낭비 step, (d) 구조 결정당 동시 추격 — 에피소드당 평균 + CI."""
    sty = ps.policy_styles(labels)
    fig, axes = ps.figure(width, 2.1, ncols=4)
    data = []
    g = lambda lab, m: _rows(summary, policy=lab, metric=m)[0]
    for p, ax, m, ylab in zip("abcd", axes, ("conflict_concurrent", "wasted_trips", "wasted_steps", "conflict_concurrent_per_dec"),
                              ("Concurrent chases / episode", "Wasted trips / episode", "Wasted steps / episode",
                               "Concurrent chases / rescue decision")):
        for k, lab in enumerate(labels):
            r = g(lab, m)
            ax.bar([k], [r["mean"]], width=0.7, color=sty[lab]["color"], alpha=0.85, label=lab,
                   yerr=[[r["mean"] - r["ci_lo"]], [r["ci_hi"] - r["mean"]]], error_kw={"elinewidth": 0.8, "capsize": 2})
            data.append({"panel": p, "metric": m, "policy": lab, "mean": r["mean"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"]})
        ax.set_ylabel(ylab)
    for k, ax in enumerate(axes):
        ax.set_xticks([])
        ax.grid(axis="x", visible=False)
        ax.set_title(f"({'abcd'[k]})", fontsize=7.5, loc="left")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=len(labels))
    return ps.save(fig, os.path.join(out, "fig_compare_conflict"), data, dpi)


def fig_compare_conflict_time(pstats, labels, out, width="single", dpi=300):
    sty = ps.policy_styles(labels)
    fig, ax = ps.figure(width, 2.3)
    for lab in labels:
        rows = [r for r in pstats if r["policy"] == lab]
        x = [r["progress"] for r in rows]
        ax.plot(x, [r["conflict_concurrent_mean"] for r in rows], color=sty[lab]["color"], marker=sty[lab]["marker"], ms=2.5,
                label=lab)
        ax.fill_between(x, [r["conflict_concurrent_lo"] for r in rows], [r["conflict_concurrent_hi"] for r in rows],
                        color=sty[lab]["color"], alpha=0.15, linewidth=0)
    ax.set_xlabel("Episode progress (%)")
    ax.set_ylabel("Concurrent chases per 10% bin")
    ax.set_xlim(0, 100)
    ax.legend(loc="upper right", fontsize=6)
    return ps.save(fig, os.path.join(out, "fig_compare_conflict_time"),
                   [{k: v for k, v in r.items() if k in ("policy", "bin", "progress", "n") or k.startswith("conflict_")}
                    for r in pstats], dpi)


def make_all(rows, summary, pstats, cells, methods, key_methods, out_dir, fig_cfg):
    """2-4 그림 4 개 + 보조 그림 (key_methods). 반환 저장 파일 목록."""
    fdir = os.path.join(out_dir, "figures")
    width, dpi = fig_cfg.get("width", "double"), int(fig_cfg.get("dpi", 300))
    keys = [m for m in methods if m["name"] in key_methods]
    files = fig_rescue_all(rows, methods, fdir, width, dpi)
    files += fig_factor(cells, fdir, dpi=dpi)
    if keys:
        names = [m["name"] for m in keys]
        files += fig_cumulative(pstats, keys, fdir, dpi=dpi)
        files += fig_rescue_time(rows, keys, fdir, dpi=dpi)
        files += fig_compare_roles([r for r in pstats if r["policy"] in names], names, fdir, width=width, dpi=dpi)
        if _rows(summary, metric="conflict_concurrent"):
            files += fig_compare_conflict([r for r in summary if r["policy"] in names], names, fdir, width, dpi)
            files += fig_compare_conflict_time([r for r in pstats if r["policy"] in names], names, fdir, dpi=dpi)
    return files

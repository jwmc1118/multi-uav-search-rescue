"""main_mc 그림 (eval_common/paper_style.py 스타일 — IEEE 2 단 폭, 그림마다 PDF + PNG + 원자료 CSV). 비교 (mc.yaml comparisons) 마다
figures/<비교 id>/ 에 그 비교의 figures 를 그린다. 방법 색 · 선 · 빗금은 mc.yaml style (paper_style.method_styles — 모든 그림에서 같은
방법은 같은 스타일), 범례 · 눈금은 mc.yaml label. 진행률 = step / 그 에피소드 길이, 10 % 구간 (mc_evaluation/compare.py progress_bins).

    paired_bar     구조율 막대 (fig_paired_bar), explored_bar = 같은 형식의 탐색 비율 (explored, fig_explored_bar) — 평균 ± 95%
                   bootstrap CI (평가 seed), 막대 위에 학습 seed 별 평균을 작은 점으로 (모델 없는 방법은 점 없음). 짝이 방법을 겹치지
                   않게 나누고 짝이 2 개 이상이면 (C1) 짝마다 막대 2 개 (B, A) 와 그 위에 차이 A − B, x 눈금 = B 의 label (범례 =
                   방법). 아니면 (C2 — 짝이 한 방법을 공유, C3 — 짝 하나) 방법마다 막대 하나 (methods 순서, x 눈금 = label) 와 B
                   막대 위에 Δ = A − B. 비율 지표는 1 을 넘는 눈금을 숨긴다
    roles          진행률 구간별 EXPLORE / RESCUE / RETURN 비율 (실제 실행된 역할) 누적 영역, 방법마다 패널 하나. 짝이 방법을 겹치지 않게
                   나누면 (C1) 행 = 짝, 열 = (B, A), 아니면 한 줄
    cumulative     누적 발견 (점선) · 누적 구조 (실선) 비율, 평균 ± 95% bootstrap CI 음영, 방법당 색 하나
    conflict       구조 할당 충돌 (CONFLICT_METRICS — 동시 추격 · 헛걸음 · 낭비 step · 보상 기준 중복 추격 step, 에피소드당 횟수) 패널 한 줄,
                   패널마다 방법별 막대 평균 ± 95% bootstrap CI + 학습 seed 별 평균 점, 범례 하나 (fig_conflict)
    expire_cause   방법마다 가로 누적 막대: 미발견 만료 / 발견 후 미배정 만료 / 배정 후 만료 (N_T 대비 %). 모든 방법에서 0 인 원인은
                   범례 · 막대에서 빼고 그림 아래 각주 ("... = 0 for all methods")
    fig_sweep      스윕: param 마다 sweep.params metrics 지표별 패널 (한 줄), x = param 값, y = 평균 ± 95% bootstrap CI 음영, 방법별
                   곡선, 학습 조건 값 (모델 메타데이터 env) = 세로 점선 / 범위면 옅은 음영 (figures/fig_sweep_<param>) — sweep.conflict_metrics
                   가 있으면 같은 형식의 충돌 그림 figures/fig_sweep_<param>_conflict
    fig_sweep_combined   sweep.combined: 지정 param 들의 같은 지표를 한 줄 패널로 (y 축 공유, 범례 하나 — 논문용, figures/<name>)
    fig_scale      --scale: mc.yaml scale.figures 의 그림마다 (figures/<name>) 패널 = 그 그림의 metrics (한 줄), x = 면적 배율 k
                   (범주 축 — 배율 순서), 평균 ± 95% CI 음영, 색 = style, 학습 조건 k = 1 은 세로 점선
    fig_compute_breakdown   --timing: 방법마다 가로 누적 막대 = 단계별 결정 시간 (ms / 이벤트, env/role/stage_timer.py STAGES —
                   평가 seed 평균), 막대 끝에 합 (decision_ms)
"""
import os

import numpy as np

from eval_common import paper_style as ps
from eval_common.paper_style import LABEL

EXPIRE_CAUSES = ("expire_undiscovered_rate", "expire_unassigned_rate", "expire_assigned_rate")
CAUSE_COLORS = {"expire_undiscovered_rate": "#4D4D4D", "expire_unassigned_rate": "#A6A6A6", "expire_assigned_rate": "#D9D9D9"}
ROLE_KEYS = ("explore", "rescue", "return")
STAGE_COLORS = {"belief": "#BDBDBD", "dist": "#4292C6", "frontier": "#9ECAE1", "obs_gnn": "#FD8D3C", "infer": "#E6550D",
                "assign": "#31A354", "explore": "#A1D99B"}       # 결정 시간 단계 (관측 = 주황 계열, 할당 · 탐색 = 초록 계열)
BAR_FIGURES = {"paired_bar": ("rescue_rate", "fig_paired_bar"), "explored_bar": ("explored", "fig_explored_bar")}   # 막대 그림 -> (지표, 파일)
CONFLICT_METRICS = ("conflict_concurrent", "wasted_trips", "wasted_steps", "conflict_reward")   # conflict 그림 패널 (에피소드당 횟수)


def _by(methods):
    return {m["name"]: m for m in methods}


def _partition(comp):
    """짝이 비교의 방법을 겹치지 않게 모두 나누는가 (C1 · C3)."""
    flat = [x for pr in comp["pairs"] for x in pr]
    return bool(comp["pairs"]) and len(flat) == len(set(flat)) and set(flat) == set(comp["methods"])


def fig_bar(comp, summary, tmeans, methods, sty, out, metric, fname, width="single", dpi=300):
    """metric 막대 (paired_bar = rescue_rate, explored_bar = explored). summary = compare.summarize 행, tmeans = {방법: 학습 seed 별
    평균} (metric)."""
    by = _by(methods)
    get = {r["policy"]: r for r in summary if r["metric"] == metric}
    fig, ax = ps.figure(width, 2.4)
    data, top = [], {}
    paired = _partition(comp) and len(comp["pairs"]) >= 2      # 짝 하나 (C3) 는 방법마다 막대 하나가 더 읽기 쉬움
    w = 0.36 if paired else 0.6
    if paired:
        pos = {name: i + off for i, (a, b) in enumerate(comp["pairs"]) for off, name in ((-w / 2, b), (w / 2, a))}
        ticks = [(i, by[b]["label"]) for i, (_, b) in enumerate(comp["pairs"])]
    else:
        pos = {n: float(i) for i, n in enumerate(comp["methods"])}
        ticks = [(i, by[n]["label"]) for i, n in enumerate(comp["methods"])]
    for name, x in pos.items():
        r, st = get[name], sty[name]
        ax.bar([x], [r["mean"]], width=w * 0.95, color=st["color"], hatch=st["hatch"], edgecolor="0.25", linewidth=0.5,
               yerr=[[r["mean"] - r["ci_lo"]], [r["ci_hi"] - r["mean"]]], error_kw={"elinewidth": 0.8, "capsize": 2},
               label=by[name]["label"])
        pts = [] if by[name]["no_model"] else [v for v in tmeans[name] if v == v]
        if pts:
            jit = np.linspace(-w * 0.18, w * 0.18, len(pts)) if len(pts) > 1 else [0.0]
            ax.scatter(np.asarray(jit) + x, pts, s=6, color="black", zorder=3, linewidths=0)
        top[name] = max([r["ci_hi"]] + pts)
        data.append({"method": name, "label": by[name]["label"], "mean": r["mean"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                     "train_seed_means": ";".join(f"{v:.6f}" for v in pts)})
    span = max(top.values()) - min(get[n]["ci_lo"] for n in pos)
    for i, (a, b) in enumerate(comp["pairs"]):
        d = get[a]["mean"] - get[b]["mean"]
        if paired:
            ax.text(i, max(top[a], top[b]) + 0.04 * span, f"{d:+.3f}", ha="center", va="bottom", fontsize=7)
        else:
            ax.text(pos[b], top[b] + 0.04 * span, f"Δ {d:+.3f}", ha="center", va="bottom", fontsize=6.5)
        data.append({"method": f"diff {a} - {b}", "mean": d})
    ax.set_xticks([t for t, _ in ticks])
    ax.set_xticklabels([l for _, l in ticks], rotation=0 if paired else 15, ha="center" if paired else "right")
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(LABEL[metric])
    lo = min(get[n]["ci_lo"] for n in pos)
    pad = max(0.02, 0.35 * span)
    ax.set_ylim(max(0.0, lo - pad), max(top.values()) + pad)
    if max(top.values()) <= 1.0 + 1e-9:                             # 비율 지표: 1 을 넘는 눈금은 숨김 (차이 표기 공간만)
        ax.set_yticks([t for t in ax.get_yticks() if lo - pad <= t <= 1.0 + 1e-9])
    if paired:
        fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=2, fontsize=6)
    return ps.save(fig, os.path.join(out, fname), data, dpi)


def _role_layout(comp):
    """짝이 비교의 방법을 겹치지 않게 모두 나누면 [[B, A], ...] (행 = 짝), 아니면 [methods] (한 줄)."""
    if _partition(comp):
        return [[b, a] for a, b in comp["pairs"]]
    return [list(comp["methods"])]


def fig_roles(comp, pstats, methods, out, width="double", dpi=300):
    by = _by(methods)
    grid = _role_layout(comp)
    nr, nc = len(grid), max(len(r) for r in grid)
    fig, axes = ps.figure(width, 1.7 * nr + 0.3, ncols=nc, nrows=nr, squeeze=False, sharey=True, sharex=True)
    data = []
    for i, row in enumerate(grid):
        for j in range(nc):
            ax = axes[i][j]
            if j >= len(row):
                ax.set_visible(False)
                continue
            name = row[j]
            rs = [r for r in pstats if r["policy"] == name]
            x = [0.0] + [r["progress"] for r in rs]                   # 구간 평균을 구간 오른쪽 끝에, 0 % 는 첫 구간 값
            ys = [[rs[0][f"role_{k}_mean"]] + [r[f"role_{k}_mean"] for r in rs] for k in ROLE_KEYS]
            ax.stackplot(x, *ys, colors=[ps.ROLE_COLORS[k] for k in ROLE_KEYS], labels=["EXPLORE", "RESCUE", "RETURN"],
                         alpha=0.85, linewidth=0, step="pre")
            ax.set_title(by[name]["label"], fontsize=7.5)
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 1)
            ax.grid(False)
            if i == nr - 1:
                ax.set_xlabel("Episode progress (%)")
            if j == 0:
                ax.set_ylabel("Role share of UAVs")
            data += [{"method": name, "label": by[name]["label"], "bin": r["bin"], "progress": r["progress"],
                      **{f"role_{k}": r[f"role_{k}_mean"] for k in ROLE_KEYS}} for r in rs]
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    return ps.save(fig, os.path.join(out, "fig_roles"), data, dpi)


def fig_cumulative(comp, pstats, methods, sty, out, width="single", dpi=300):
    by = _by(methods)
    fig, ax = ps.figure(width, 2.5)
    data = []
    for name in comp["methods"]:
        rs = [r for r in pstats if r["policy"] == name]
        x = [r["progress"] for r in rs]
        c = sty[name]["color"]
        for key, ls in (("cum_rescue_rate", "-"), ("cum_discover_rate", "--")):
            mu = np.array([r[f"{key}_mean"] for r in rs])
            ax.plot(x, mu, color=c, ls=ls, marker=sty[name]["marker"] if ls == "-" else None, ms=2.5)
            ax.fill_between(x, [r[f"{key}_lo"] for r in rs], [r[f"{key}_hi"] for r in rs], color=c,
                            alpha=0.15 if ls == "-" else 0.08, linewidth=0)
        data += [{"method": name, "label": by[name]["label"], "bin": r["bin"], "progress": r["progress"],
                  **{f"{k}_{s}": r[f"{k}_{s}"] for k in ("cum_rescue_rate", "cum_discover_rate") for s in ("mean", "lo", "hi")}}
                 for r in rs]
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=sty[n]["color"], marker=sty[n]["marker"], ms=3, label=by[n]["label"]) for n in comp["methods"]]
    handles += [Line2D([], [], color="0.3", ls="-", label="rescued"), Line2D([], [], color="0.3", ls="--", label="discovered")]
    ax.legend(handles=handles, loc="lower right", fontsize=6)
    ax.set_xlabel("Episode progress (%)")
    ax.set_ylabel("Cumulative ratio of survivors")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1.02)
    return ps.save(fig, os.path.join(out, "fig_cumulative"), data, dpi)


def fig_expire_cause(comp, summary, methods, sty, out, width="single", dpi=300):
    by = _by(methods)
    get = {(r["policy"], r["metric"]): r["mean"] for r in summary}
    names = comp["methods"]
    vals = {k: [100.0 * (get.get((n, k)) or 0.0) for n in names] for k in EXPIRE_CAUSES}
    shown = [k for k in EXPIRE_CAUSES if any(v > 0 for v in vals[k])]
    zero = [k for k in EXPIRE_CAUSES if k not in shown]
    fig, ax = ps.figure(width, 0.45 * len(names) + 0.9)
    y = np.arange(len(names))[::-1]
    left = np.zeros(len(names))
    for k in shown:
        ax.barh(y, vals[k], left=left, height=0.6, color=CAUSE_COLORS[k], edgecolor=[sty[n]["color"] for n in names],
                linewidth=1.0, label=LABEL.get(k, k))
        left += np.asarray(vals[k])
    for yy, tot in zip(y, left):                                    # 합계 (0 % 도 보이게)
        ax.text(tot, yy, f" {tot:.1f}%", va="center", ha="left", fontsize=6.5)
    ax.set_yticks(y)
    ax.set_yticklabels([by[n]["label"] for n in names])
    ax.set_xlabel("Expired survivors (% of $N_T$)")
    ax.set_xlim(0, max(1.0, float(left.max()) * 1.18))
    ax.grid(axis="y", visible=False)
    if shown:
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(facecolor=CAUSE_COLORS[k], edgecolor="0.3", linewidth=0.5, label=LABEL.get(k, k)) for k in shown],
                   loc="outside upper center", ncol=len(shown), fontsize=6)
    if zero:
        fig.text(0.01, -0.02, "; ".join(f"{LABEL.get(k, k)} = 0 for all methods" for k in zero), fontsize=6, ha="left",
                 va="top")
    data = [{"method": n, "label": by[n]["label"], **{k: vals[k][i] for k in EXPIRE_CAUSES}} for i, n in enumerate(names)]
    return ps.save(fig, os.path.join(out, "fig_expire_cause"), data, dpi)


def fig_conflict(comp, summary, tmeans, methods, sty, out, dpi=300):
    """figures/<비교 id>/fig_conflict — CONFLICT_METRICS 마다 패널 (한 줄), 패널마다 비교의 방법별 막대 평균 ± 95% bootstrap CI (평가
    seed) + 학습 seed 별 평균 점 (모델 없는 방법은 점 없음), 범례 하나. tmeans = {지표: {방법: 학습 seed 별 평균}}."""
    by = _by(methods)
    names = comp["methods"]
    get = {(r["policy"], r["metric"]): r for r in summary}
    fig, axes = ps.figure("double", 2.2, ncols=len(CONFLICT_METRICS), squeeze=False)
    data = []
    for ax, k in zip(axes[0], CONFLICT_METRICS):
        top = 0.0
        for x, n in enumerate(names):
            r, st = get.get((n, k)), sty[n]
            if r is None:
                continue
            ax.bar([x], [r["mean"]], width=0.7, color=st["color"], hatch=st["hatch"], edgecolor="0.25", linewidth=0.5,
                   yerr=[[r["mean"] - r["ci_lo"]], [r["ci_hi"] - r["mean"]]], error_kw={"elinewidth": 0.8, "capsize": 2},
                   label=by[n]["label"])
            pts = [] if by[n]["no_model"] else [v for v in tmeans[k].get(n, []) if v == v]
            if pts:
                jit = np.linspace(-0.15, 0.15, len(pts)) if len(pts) > 1 else [0.0]
                ax.scatter(np.asarray(jit) + x, pts, s=6, color="black", zorder=3, linewidths=0)
            top = max([top, r["ci_hi"]] + pts)
            data.append({"metric": k, "method": n, "label": by[n]["label"], "mean": r["mean"], "ci_lo": r["ci_lo"],
                         "ci_hi": r["ci_hi"], "train_seed_means": ";".join(f"{v:.6f}" for v in pts)})
        ax.set_title(LABEL.get(k, k), fontsize=7)
        ax.set_xticks([])
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(1.0, top * 1.15))
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside upper center", ncol=len(names), fontsize=6)
    return ps.save(fig, os.path.join(out, "fig_conflict"), data, dpi)


def make_comparison(comp, summary, pstats, tmeans, methods, sty, out_dir, fig_cfg):
    """비교 하나의 그림 (comp["figures"]) -> figures/<id>/. tmeans = {지표: {방법: 학습 seed 별 평균}}. 반환 저장 파일 목록."""
    fdir = os.path.join(out_dir, "figures", comp["id"])
    width, dpi = fig_cfg.get("width", "double"), int(fig_cfg.get("dpi", 300))
    files = []
    for f in comp["figures"]:
        if f in BAR_FIGURES:
            metric, fname = BAR_FIGURES[f]
            files += fig_bar(comp, summary, tmeans[metric], methods, sty, fdir, metric, fname, dpi=dpi)
        elif f == "roles":
            files += fig_roles(comp, pstats, methods, fdir, width, dpi)
        elif f == "cumulative":
            files += fig_cumulative(comp, pstats, methods, sty, fdir, dpi=dpi)
        elif f == "expire_cause":
            files += fig_expire_cause(comp, summary, methods, sty, fdir, dpi=dpi)
        elif f == "conflict":
            files += fig_conflict(comp, summary, tmeans, methods, sty, fdir, dpi=dpi)
    return files


SWEEP_LABEL = {"n_uav": "Number of UAVs", "n_survivors": "Number of survivors", "golden_time_scale": "Golden-time scale",
               "comm_range": "Communication range",
               "cluster_bg": r"Background ratio $\rho_{bg}$ (1 = uniform)"}   # 스윕 param x 축 이름
INT_PARAMS = ("n_uav", "n_survivors")                            # 정수 눈금


def _train_marks(ax, train, xs):
    """학습 조건 값: 숫자 = 세로 점선, 범위 (lo, hi) = 옅은 음영 (+ 경계 점선). x 축은 스윕 값 범위 그대로 (범위가 밖으로 나가면
    보이는 부분만 — 오른쪽 아래에 'train lo–hi' 글)."""
    lo_x, hi_x = min(xs), max(xs)
    pad = 0.05 * (hi_x - lo_x or 1.0)
    notes = []
    for v in train:
        if isinstance(v, tuple):
            ax.axvspan(v[0], v[1], color="#808080", alpha=0.12, linewidth=0, zorder=0)
            for e in v:
                ax.axvline(e, color="#808080", ls=":", lw=0.8, zorder=0)
            if v[0] < lo_x - pad or v[1] > hi_x + pad:
                notes.append(f"train {v[0]:g}–{v[1]:g}")
        else:
            ax.axvline(v, color="#808080", ls=":", lw=0.9, zorder=0)
            if not lo_x - pad <= v <= hi_x + pad:
                notes.append(f"train {v:g}")
    ax.set_xlim(lo_x - pad, hi_x + pad)
    if notes:
        ax.text(0.98, 0.02, ", ".join(notes), transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color="#606060")


def _sweep_panel(ax, param, values, results, metric, methods, sty, train):
    """한 패널: x = param 값, y = metric 평균 ± 95% CI 음영 (방법별 곡선, style). 반환 원자료 행."""
    data = []
    for m in methods:
        pts = [(float(v), *results[v][metric][m["name"]]) for v in values if results[v].get(metric, {}).get(m["name"])]
        if not pts:
            continue
        x, mu, lo, hi = (np.array(c, float) for c in zip(*pts))
        st = sty[m["name"]]
        ax.plot(x, mu, color=st["color"], ls=st["linestyle"], marker=st["marker"], ms=3, label=m["label"])
        ax.fill_between(x, lo, hi, color=st["color"], alpha=0.12, linewidth=0)
        data += [{"param": param, "metric": metric, "method": m["name"], "value": a, "mean": b, "ci_lo": c, "ci_hi": d}
                 for a, b, c, d in pts]
    _train_marks(ax, train, [float(v) for v in values])
    if param in INT_PARAMS:
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel(SWEEP_LABEL.get(param, param))
    ax.set_ylabel(LABEL.get(metric, metric))
    if metric.endswith("_rate") or metric in ("explored", "rescue_over_ub"):
        top = ax.get_ylim()[1]
        if top > 1:
            ax.set_yticks([t for t in ax.get_yticks() if t <= 1 + 1e-9])
    return data


def _legend(fig, axes):
    seen = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    if seen:
        fig.legend(list(seen.values()), list(seen), loc="outside upper center", ncol=min(len(seen), 4), fontsize=6)


def fig_sweep(param, values, results, methods, metrics, sty, train, out, dpi=300, fname=None):
    """figures/<fname> (기본 fig_sweep_<param>) — metrics 마다 패널 하나 (한 줄), 범례 하나, 학습 조건 값 표시 (train)."""
    fig, axes = ps.figure("single" if len(metrics) == 1 else "double", 2.4, ncols=len(metrics), squeeze=False)
    data = []
    for ax, k in zip(axes[0], metrics):
        data += _sweep_panel(ax, param, values, results, k, methods, sty, train)
    _legend(fig, axes[0])
    return ps.save(fig, os.path.join(out, fname or f"fig_sweep_{param}"), data, dpi)


def fig_sweep_combined(name, items, metric, methods, sty, out, dpi=300):
    """figures/<name> (sweep.combined) — items = [(param, 값 목록, results, 학습 조건 값)] 를 한 줄 패널로 (같은 지표, 범례 하나,
    색 = style). methods = 패널들의 방법을 합친 목록 (mc.yaml methods 순서)."""
    fig, axes = ps.figure("double", 2.4, ncols=len(items), squeeze=False, sharey=True)
    data = []
    for ax, (param, values, results, train) in zip(axes[0], items):
        data += _sweep_panel(ax, param, values, results, metric, methods, sty, train)
    for ax in axes[0][1:]:
        ax.set_ylabel("")
    _legend(fig, axes[0])
    return ps.save(fig, os.path.join(out, name), data, dpi)


def fig_compute_breakdown(rows, methods, out, width="single", dpi=300):
    """rows = compare.aggregate (방법 · 평가 seed 행, t_<단계>_ms). 단계 평균의 가로 누적 막대 (위 = methods 첫 방법)."""
    from env.role.stage_timer import STAGES
    names = [m["name"] for m in methods]
    mean = {n: {k: float(np.nanmean([r[f"t_{k}_ms"] for r in rows if r["policy"] == n])) for k in STAGES} for n in names}
    fig, ax = ps.figure(width, 0.45 * len(names) + 1.0)
    y = np.arange(len(names))[::-1]
    left = np.zeros(len(names))
    data = []
    for k in STAGES:
        v = np.array([mean[n][k] for n in names])
        ax.barh(y, v, left=left, color=STAGE_COLORS[k], edgecolor="black", linewidth=0.3, height=0.6,
                label=ps.STAGE_NAMES[k])
        left += v
    for yy, tot in zip(y, left):
        ax.text(tot, yy, f" {tot:.2f}", va="center", ha="left", fontsize=6.5)
    data = [{"method": n, **{f"t_{k}_ms": mean[n][k] for k in STAGES}, "decision_ms": sum(mean[n].values())} for n in names]
    ax.set_yticks(y)
    ax.set_yticklabels([m["label"] for m in methods])
    ax.set_xlabel("Decision time (ms / event)")
    ax.set_xlim(0, float(left.max()) * 1.18 if len(left) and left.max() > 0 else 1)
    ax.grid(axis="y", visible=False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=6)
    return ps.save(fig, os.path.join(out, "fig_compute_breakdown"), data, dpi)


def fig_scale(by_k, methods, metrics, sty, out, fname, boot, dpi=300):
    """figures/<fname> — by_k = {배율: (방법 · 평가 seed 행, 정책 행)}, 패널 = metrics (한 줄), 곡선 = methods."""
    from eval_common.stats import bootstrap_ci
    ks = sorted(by_k)
    fig, axes = ps.figure("double", 2.4, ncols=len(metrics), squeeze=False)
    data = []
    for ax, x in zip(axes[0], metrics):
        for m in methods:
            pts = []
            for k in ks:
                v = np.array([r[x] for r in by_k[k][0] if r["policy"] == m["name"]], float)
                v = v[np.isfinite(v)]
                if len(v):
                    lo, hi = bootstrap_ci(v, boot["n"], boot["alpha"], boot["seed"])
                    pts.append((k, float(v.mean()), lo, hi))
            if not pts:
                continue
            kk, mu, lo, hi = (np.array(c, float) for c in zip(*pts))
            kk = np.array([ks.index(k) for k in kk], float)                   # 범주 축 (배율 순서)
            st = sty[m["name"]]
            ax.plot(kk, mu, color=st["color"], ls=st["linestyle"], marker=st["marker"], ms=3, label=m["label"])
            ax.fill_between(kk, lo, hi, color=st["color"], alpha=0.12, linewidth=0)
            data += [{"metric": x, "method": m["name"], "k": a, "mean": b, "ci_lo": c, "ci_hi": d} for a, b, c, d in pts]
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([f"{k:g}" for k in ks])
        ax.set_xlim(-0.3, len(ks) - 0.7)
        if 1.0 in ks:
            ax.axvline(ks.index(1.0), color="#808080", ls=":", lw=0.9, zorder=0)   # 학습 조건 (k = 1)
        ax.set_xlabel("Area scale k")
        ax.set_ylabel(LABEL.get(x, x))
    _legend(fig, axes[0])
    return ps.save(fig, os.path.join(out, fname), data, dpi)


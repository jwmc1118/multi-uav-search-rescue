"""논문용 그림 스타일 (IEEE) — main_mc 평가 그림 (mc_evaluation/plots.py).

    apply_style()                 serif (Times 계열 -> Nimbus Roman -> STIX), mathtext stix, 축 라벨 8.5 pt, 눈금 7.5 pt,
                                  위 · 오른쪽 테두리 없음, 얇은 격자
    figure(width="single"|"double", height)   단단 3.5 in / 양단 7.16 in
    method_styles(names, style)   방법별 고정 스타일 {color, linestyle, hatch, marker} — mc.yaml style (방법 이름 -> 설정), 없는 키 ·
                                  없는 방법은 기본값 (남은 색 순서, 실선, 빗금 없음) — 모든 그림에서 같은 방법은 같은 스타일
    COMBO_STYLE                   학습 로그 기준선 색 (training/behavior.py BASELINES)
    LABEL, BETTER, fmt(x, digits) 지표 키 -> 논문 표기, 좋은 방향 (+1 높을수록 / -1 낮을수록 — 표 굵게 · 학습 seed 분리 판정), 표 숫자
                                  형식 (nan -> --)
    save(fig, path_no_ext, data_rows)   PDF (벡터) + PNG (300 dpi) + 원자료 CSV (같은 이름)
그림 안에는 제목을 넣지 않는다 (캡션은 논문에서).
"""
import itertools
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from eval_common.io import write_csv  # noqa: E402

WIDTH = {"single": 3.5, "double": 7.16}
OKABE_ITO = {"black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73",
             "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "gray": "#7F7F7F"}
COMBO_STYLE = {                # 모델 조합 learn_<rescue>_<explore>: 색 = 조합, 마커 = explore (learn o, utility ^, minpos s)
    "learn_learn_learn": (OKABE_ITO["blue"], "o"), "learn_llf_minpos": (OKABE_ITO["vermillion"], "s"),
    "learn_cbba_utility": (OKABE_ITO["green"], "^")}
_EXTRA = [OKABE_ITO[c] for c in ("black", "purple", "vermillion", "skyblue", "yellow", "gray")]   # style 이 없는 방법 (순서대로)
STAGE_NAMES = {"belief": "Belief / events", "dist": "BFS distances", "frontier": "Frontier clustering",   # 결정 시간 단계
               "obs_gnn": "GNN observation", "infer": "Network inference", "assign": "Rescue assignment",  # (env/role/stage_timer.py)
               "explore": "Exploration assignment"}
LABEL = {"rescue_rate": "Rescue rate", "expire_rate": "Expire rate", "discover_rate": "Discover rate",
         "explored": "Explored ratio", "episode_len": "Episode length", "rescue_time_mean": "Mean rescue time",
         "discover_to_rescue_mean": "Mean rescue time (discovery → rescue)", "undiscovered": "Undiscovered survivors",
         "golden_slack_mean": "Golden-time slack", "same_cell": "Same-cell overlaps", "conflict_cross": "Cross-group conflicts",
         "escalations": "Escalations", "rescued_per_uav": "Rescued per UAV", "infer_ms_per_uav": "Inference (ms / UAV decision)",
         "trunc_decisions_S": "Truncated decisions (S)", "trunc_frac_S": "Truncated-decision ratio (S)",
         "dropped_S": "Dropped candidates (S)", "dropped_S_per_dec": "Dropped per decision (S)",
         "dropped_urgent_S": "Dropped urgent (S)", "best_dropped_S": "Least-slack choice dropped (S)",
         "trunc_decisions_K": "Truncated decisions (K)", "trunc_frac_K": "Truncated-decision ratio (K)",
         "dropped_K": "Dropped blobs (K)", "dropped_K_cells": "Dropped frontier cells (K)",
         "s_nodes_overflow": "S-node overflow", "ub_loose": r"Upper bound $UB_\mathrm{loose}$",
         "ub_edf": r"$UB_\mathrm{EDF}$", "rescue_over_ub": r"Rescue rate / $UB_\mathrm{loose}$",
         "group_size_mean": "Mean comm. group size", "n_groups_mean": "Mean number of groups",
         "isolated_frac": "Isolated-UAV ratio", "expire_undiscovered_rate": "Expired (undiscovered)",
         "expire_unassigned_rate": "Expired (discovered, unassigned)", "expire_assigned_rate": "Expired (assigned)",
         "conflict_concurrent": "Concurrent chases", "conflict_concurrent_same_group": "Concurrent chases (same group)",
         "conflict_concurrent_cross_group": "Concurrent chases (cross-group)", "wasted_trips": "Wasted trips",
         "wasted_steps": "Wasted steps", "conflict_reward": "Duplicate-chase steps (reward)", "rescue_decisions": "Rescue decisions",
         "conflict_concurrent_per_dec": "Concurrent chases / decision",
         "conflict_concurrent_same_group_per_dec": "Same-group chases / decision",
         "conflict_concurrent_cross_group_per_dec": "Cross-group chases / decision",
         "wasted_trips_per_dec": "Wasted trips / decision", "wasted_steps_per_dec": "Wasted steps / decision",
         "conflict_reward_per_dec": "Duplicate-chase steps (reward) / decision",
         "cbba_rounds": "CBBA rounds / call", "cbba_cap_hits": "CBBA round-cap hits", "rescue_fallback": "Rescue fallbacks",
         "rescue_fallback_explore": "Rescue fallbacks → explore", "rescue_fallback_return": "Rescue fallbacks → return",
         "rule_unassigned": "Unassigned (rule role)", "rule_unassigned_explore": "Unassigned → explore",
         "rule_unassigned_return": "Unassigned → return",
         "cbba_rounds_max": "CBBA rounds (max)", "expired": "Expired survivors", "discover_time_mean": "Discovery time",
         "decision_ms": "Decision time (ms / event)", "dist_clip_frac": "Clipped distance ratio", "decision_events": "Decision events / episode",
         "ret_supply_frac": "Return: supply", "ret_energy_frac": "Return: forced (energy)",
         "ret_voluntary_energy_frac": "Return: voluntary (energy)", "ret_no_candidate_frac": "Return: no candidate",
         "ret_partial_frac": "Return: partial", "n_returns": "Returns / episode", "forced_return": "Forced returns (E5)",
         "charges_per_uav": "Charges / UAV", "energy_depleted": "Energy depleted (UAV-steps)", "energy_mean": "Mean energy / B",
         "e5_rescue_enroute": "E5 while rescuing", "e5_search": "E5 while exploring", "e5_other": "E5 (other role)",
         "rescue_wasted_rate": "Rescue targets lost to E5", "e5_fallback_depot_dist": "E5 depot_dist fallbacks",
         "expire_found_rate": "Expired after discovery", "dec_role_explore": "Role decisions: explore",
         "dec_role_rescue": "Role decisions: rescue", "dec_role_return": "Role decisions: return",
         "layout_rho_bg": r"$\rho_{bg}$", "layout_K": "Clusters K", "layout_sigma": r"Cluster spread $\sigma$",
         **{f"t_{k}_ms": f"{v} (ms / event)" for k, v in STAGE_NAMES.items()}}
_HIGHER = ("rescue_rate", "discover_rate", "explored", "rescued_per_uav", "golden_slack_mean", "rescue_over_ub")
_LOWER = ("expire_rate", "expire_undiscovered_rate", "expire_unassigned_rate", "expire_assigned_rate", "expired", "undiscovered",
          "discover_time_mean", "discover_to_rescue_mean", "rescue_time_mean", "episode_len", "conflict_concurrent",
          "conflict_concurrent_same_group", "conflict_concurrent_cross_group", "wasted_trips", "wasted_steps", "conflict_reward",
          "conflict_concurrent_per_dec", "conflict_concurrent_same_group_per_dec", "conflict_concurrent_cross_group_per_dec",
          "wasted_trips_per_dec", "wasted_steps_per_dec", "conflict_reward_per_dec", "same_cell", "conflict_cross",
          "decision_ms", "infer_ms_per_uav", "unresolved_end_rate", "expire_found_rate", "energy_depleted", "forced_return",
          "e5_rescue_enroute", "e5_search", "e5_other", "rescue_wasted_rate", "e5_fallback_depot_dist",
          *(f"t_{k}_ms" for k in STAGE_NAMES))
BETTER = {**{k: 1 for k in _HIGHER}, **{k: -1 for k in _LOWER}}   # 지표의 좋은 방향 (없는 지표 = 방향 없음: 굵게 · 분리 판정 안 함)
ROLE_COLORS = {"explore": OKABE_ITO["skyblue"], "rescue": OKABE_ITO["orange"], "return": OKABE_ITO["gray"]}


STYLE_KEYS = {"color": None, "linestyle": "-", "hatch": None, "marker": "o"}   # mc.yaml style 의 키와 기본값


def method_styles(names, style=None):
    """{방법 이름: {color, linestyle, hatch, marker}} — style (mc.yaml style: 방법 이름 -> 일부 키) 위에 기본값 (색은 style 이 없는
    방법만 _EXTRA 순서). 모르는 키는 ValueError."""
    style = style or {}
    extra = itertools.cycle(_EXTRA)
    out = {}
    for n in names:
        given = dict(style.get(n) or {})
        bad = set(given) - set(STYLE_KEYS)
        if bad:
            raise ValueError(f"style.{n}: 모르는 키 {sorted(bad)} — {list(STYLE_KEYS)}")
        st = dict(STYLE_KEYS, **given)
        st["color"] = st["color"] or next(extra)
        out[n] = st
    return out


def fmt(x, digits=3):
    return "--" if x is None or x != x else f"{x:.{digits}f}"


def apply_style():
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.grid": True, "grid.linewidth": 0.4, "grid.alpha": 0.4, "grid.linestyle": "-",
        "lines.linewidth": 1.2, "lines.markersize": 4, "errorbar.capsize": 2,
        "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def figure(width="single", height=2.3, ncols=1, nrows=1, **kw):
    apply_style()
    kw.setdefault("constrained_layout", True)                # 패널 라벨 · 눈금이 겹치지 않게
    return plt.subplots(nrows, ncols, figsize=(WIDTH[width], height), **kw)


def save(fig, path_no_ext, data_rows=None, dpi=300):
    """PDF + PNG + (원자료가 있으면) 같은 이름의 CSV. 반환: 저장한 파일 목록."""
    os.makedirs(os.path.dirname(path_no_ext), exist_ok=True)
    out = [path_no_ext + ".pdf", path_no_ext + ".png"]
    fig.savefig(out[0])
    fig.savefig(out[1], dpi=dpi)
    plt.close(fig)
    if data_rows is not None:
        out.append(write_csv(path_no_ext + ".csv", data_rows))
    return out

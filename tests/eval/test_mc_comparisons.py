"""main_mc 비교 구성 점검 (시뮬레이션 없음).

    python -m tests.eval.test_mc_comparisons

[1] welch_ci = scipy Welch t 구간 (두 표본), 한쪽 상수 (분산 0) = 한 표본 t 구간 (자유도 n - 1), 둘 다 분산 0 이면 (차이, 차이)
[2] train_pair_stats: 모델 1 개 방법이 있으면 None, 둘 다 모델 없음 None, 모델 없는 B = 상수, 분리 판정은 지표 방향 (높을수록 /
    낮을수록), train_seed_std 는 모델 2 개 이상만
[3] resolve_comparisons: methods 에 없는 이름 · 비교 밖 짝 · 모르는 그림 · id 중복은 ValueError, 실행하지 않은 방법은 경고하고 뺌
[4] --replot: comparisons 구성 이전의 config.yaml (key_methods · group) 은 SystemExit ("구성이 바뀌어 replot 할 수 없다")
[5] method_styles: mc.yaml style 키만 (모르는 키 ValueError), 없는 방법은 기본값
[6] --timing 설정: timing.workers · torch_threads · CLI --workers 가 1 이 아니면 ValueError (무시하지 않음), 모르는 키 · methods 에 없는
    이름 ValueError, 기본 = n_seeds 20 · methods 전부
[7] scale: scale_settings (모르는 키 · rules 빠짐 / 모르는 항목 / 모르는 규칙 / n_hop 밖의 max · 0 이하 / 중복 배율 · methods 에
    없는 이름 · 지표 사전에 없는 지표 · 짝이 scale.methods 밖 · scale.figures 항목 오류 -> ValueError, 실행하지 않은 방법은 경고하고
    뺌 (그림 methods 에서도), per_seed 지표 = metrics ∪ 그림 지표, figures 없으면 그림 없음), scale_env (k = 1 은
    평가 env 값 그대로, k = 4 는 mc.yaml rules 대로 — n_hop max = n_uav - 1, 메모리 노드 상한 max_nodes = round(3 √k) 자연수 (검사도 학습 값 x 규칙),
    capacity · sensor_range · comm_range sqrt 도 적용)
[8] 학습 seed: env_seed (워커 · env 번호끼리 겹치지 않음, env 0 = seed + 워커 = RLlib 규칙), seed_text (기록 / null / 미기록)
[9] 평가 seed: eval_seeds = seed_start .. seed_start + n - 1 (기본 0, mc.yaml seed_start 10 이면 학습 best 선택 seed 0 .. eval.n_seeds - 1
    과 겹치지 않음, 0 이상 정수가 아니면 ValueError). 충돌 그림: comparisons figures 에 conflict 허용 · 세 비교 모두 conflict 포함,
    per_seed 지표에 CONFLICT_METRICS 포함, fig_conflict 가 PDF · PNG · CSV 를 저장, sweep.conflict_metrics (mc.yaml 값 · 지표 사전에
    없으면 ValueError)
"""
import os

import numpy as np


def _raises(fn, exc, text=""):
    try:
        fn()
    except exc as e:
        assert text in str(e), e
        return str(e)
    raise AssertionError(f"{exc.__name__} 가 나지 않음")


def main():
    from scipy import stats as sst
    from eval_common.paper_style import method_styles
    from eval_common.stats import welch_ci
    from mc_evaluation import compare
    rng = np.random.RandomState(0)
    a, b = rng.normal(0.9, 0.02, 5), rng.normal(0.85, 0.03, 5)
    d, lo, hi = welch_ci(a, a, b, b)
    r = sst.ttest_ind(a, b, equal_var=False)
    se = abs(d / r.statistic)
    va, vb = a.var(ddof=1) / 5, b.var(ddof=1) / 5
    df = (va + vb) ** 2 / (va ** 2 / 4 + vb ** 2 / 4)
    q = sst.t.ppf(0.975, df)
    assert np.allclose([lo, hi], [d - q * se, d + q * se]), (lo, hi)
    d1, lo1, hi1 = welch_ci(a, a, [0.8], None)
    h = sst.t.ppf(0.975, 4) * a.std(ddof=1) / np.sqrt(5)
    assert np.allclose([d1, lo1, hi1], [a.mean() - 0.8, a.mean() - 0.8 - h, a.mean() - 0.8 + h])
    assert welch_ci([1.0, 1.0], [1.0, 1.0], [0.5], None) == (0.5, 0.5, 0.5)
    print(f"[1] welch_ci == scipy Welch (diff {d:+.4f} [{lo:+.4f}, {hi:+.4f}], df {df:.2f}); constant B -> one-sample t (df 4)")

    M = lambda nm: {"no_model": nm}
    assert compare.train_pair_stats(a, [0.8], M(False), M(True), "rescue_rate") is not None
    assert compare.train_pair_stats(a[:1], [0.8], M(False), M(True), "rescue_rate") is None       # 모델 1 개
    assert compare.train_pair_stats([0.8], [0.7], M(True), M(True), "rescue_rate") is None         # 둘 다 모델 없음
    s_hi = compare.train_pair_stats([0.9, 0.95], [0.8], M(False), M(True), "rescue_rate")
    s_lo = compare.train_pair_stats([0.9, 0.95], [0.8], M(False), M(True), "expire_rate")
    s_none = compare.train_pair_stats([0.9, 0.95], [0.8], M(False), M(True), "escalations")
    assert s_hi["separated"] is True and s_lo["separated"] is False and s_none["separated"] is None
    assert compare.train_pair_stats([0.9, 0.95], [0.92, 0.99], M(False), M(False), "rescue_rate")["separated"] is False
    assert compare.train_seed_std([0.9, 0.95], M(False)) is not None and compare.train_seed_std([0.9], M(False)) is None
    assert compare.train_seed_std([0.9], M(True)) is None
    print("[2] train_pair_stats: single model / both no-model -> None; no-model B = constant; separation follows metric "
          "direction (rescue higher, expire lower, no direction -> None)")

    methods = [{"name": n} for n in ("x", "y", "z")]
    declared = ["x", "y", "z", "w"]
    ok, warn = compare.resolve_comparisons([{"id": "c", "methods": ["x", "y", "w"], "pairs": [["x", "y"], ["x", "w"]],
                                             "table": ["rescue_rate"], "figures": ["roles"]}], declared, methods)
    assert ok[0]["methods"] == ["x", "y"] and ok[0]["pairs"] == [("x", "y")] and warn, (ok, warn)
    _raises(lambda: compare.resolve_comparisons([{"id": "c", "methods": ["x", "q"]}], declared, methods), ValueError, "없는 이름")
    _raises(lambda: compare.resolve_comparisons([{"id": "c", "methods": ["x"], "pairs": [["x", "y"]]}], declared, methods),
            ValueError, "짝")
    _raises(lambda: compare.resolve_comparisons([{"id": "c", "methods": ["x"], "figures": ["fig_factor"]}], declared, methods),
            ValueError, "모르는 그림")
    _raises(lambda: compare.resolve_comparisons([{"id": "c"}, {"id": "c"}], declared, methods), ValueError, "중복")
    _raises(lambda: compare.resolve_methods([{"name": "cbba_utility", "group": "classical"}]), ValueError, "group")
    print("[3] resolve_comparisons: unknown name / pair outside the comparison / unknown figure / duplicate id -> ValueError; "
          "skipped method dropped with a warning; methods group key -> ValueError")

    import main_mc
    old = {"methods_resolved": [{"name": "learn_learn_learn", "label": "x", "group": "full", "memory": True, "models": []}],
           "key_methods": ["learn_learn_learn"]}
    e = _raises(lambda: main_mc._methods_from_saved(old, [], {}), SystemExit)
    assert main_mc.REPLOT_ERROR in e, e
    print(f"[4] replot of a pre-comparison result folder -> SystemExit ({e[:40]}...)")

    st = method_styles(["a", "b"], {"a": {"color": "#000000", "hatch": "//"}})
    assert st["a"]["hatch"] == "//" and st["a"]["linestyle"] == "-" and st["b"]["color"]
    _raises(lambda: method_styles(["a"], {"a": {"colour": "red"}}), ValueError, "모르는 키")
    print("[5] method_styles: yaml keys only (unknown -> ValueError), defaults for missing methods")

    ts = main_mc.timing_settings
    assert ts({}, ["x", "y"]) == (20, ["x", "y"]) and ts({"timing": {"n_seeds": 2, "methods": ["y"]}}, ["x", "y"]) == (2, ["y"])
    _raises(lambda: ts({"timing": {"workers": 4}}, ["x"]), ValueError, "1 만")
    _raises(lambda: ts({"timing": {"torch_threads": 2}}, ["x"]), ValueError, "1 만")
    _raises(lambda: ts({}, ["x"], cli_workers=8), ValueError, "워커 1")
    _raises(lambda: ts({"timing": {"seeds": 3}}, ["x"]), ValueError, "모르는 키")
    _raises(lambda: ts({"timing": {"methods": ["q"]}}, ["x"]), ValueError, "없는 이름")
    print("[6] timing settings: workers / torch_threads / --workers != 1 -> ValueError; unknown key / method -> ValueError")

    import yaml
    rules = yaml.safe_load(open(os.path.join(main_mc.ROOT, "mc_evaluation", "config", "mc.yaml")))["scale"]["rules"]
    ss = main_mc.scale_settings
    ms = [{"name": "x"}, {"name": "y"}]
    figs_in = [{"name": "f1", "metrics": ["discover_rate", "expired"]}, {"name": "f2", "metrics": ["trunc_frac_S"], "methods": "learned"},
               {"name": "f3", "metrics": ["rescue_rate"], "methods": ["y", "z"]}]
    n, vals, rl, names, mets, prs, figs, w = ss({"values": [1, 4], "rules": rules, "methods": ["x", "y", "z"],
                                                 "metrics": ["rescue_rate"], "pairs": [["x", "y"], ["x", "z"]],
                                                 "figures": figs_in}, ["x", "y", "z"], ms)
    assert (n, vals, names, prs) == (30, [1.0, 4.0], ["x", "y"], [("x", "y")]) and w, (n, vals, names, prs, w)
    assert [f["methods"] for f in figs] == [None, "learned", ["y"]] and figs[0]["metrics"] == ["discover_rate", "expired"], figs
    assert main_mc._scale_metrics(mets, figs) == ["rescue_rate", "discover_rate", "expired", "trunc_frac_S"]
    assert ss({"values": [1], "rules": rules, "methods": ["x"]}, ["x"], ms)[6] == []        # figures 없음 -> 그림 없음
    ok = {"values": [1], "rules": rules, "methods": ["x"]}
    for bad, text in ((dict(ok, seeds=2), "모르는 키"), (dict(ok, values=[0, 1]), "양수"), (dict(ok, values=[1, 1]), "양수"),
                      (dict(ok, methods=["q"]), "없는 이름"), (dict(ok, metrics=["foo"]), "지표 사전"),
                      (dict(ok, methods=["x"], pairs=[["x", "y"]]), "scale.pairs"),
                      (dict(ok, rules={k: v for k, v in rules.items() if k != "d_max"}), "빠진 항목"),
                      (dict(ok, rules=dict(rules, foo="k")), "모르는 항목"), (dict(ok, rules=dict(rules, rows="cube")), "모르는 규칙"),
                      (dict(ok, rules=dict(rules, s_max="max")), "n_hop 전용"),
                      (dict(ok, figures=[{"name": "a", "metrics": ["foo"]}]), "지표 사전"),
                      (dict(ok, figures=[{"name": "a", "metrics": []}]), "metrics 가 비었"),
                      (dict(ok, figures=[{"name": "a", "metrics": ["expired"]}, {"name": "a", "metrics": ["expired"]}]), "중복"),
                      (dict(ok, figures=[{"name": "a/b", "metrics": ["expired"]}]), "파일 이름"),
                      (dict(ok, figures=[{"name": "a", "metrics": ["expired"], "methods": ["q"]}]), "methods"),
                      (dict(ok, figures=[{"name": "a", "metrics": ["expired"], "panel": 1}]), "모르는 키"),
                      (dict(ok, figures=["fig_scale"]), "항목은")):
        _raises(lambda: ss(bad, ["x", "y", "z"], ms), ValueError, text)
    base = compare.eval_env_config()
    bases = {"d_max": 100, "T_age": 400}
    e1, v1 = compare.scale_env(base, 1, rules, bases)
    for kk in ("rows", "cols", "num_targets", "max_targets", "target_golden_time", "max_episode_len", "capacity", "s_max",
               "n_hop", "memory"):
        assert e1[kk] == base[kk], (kk, e1[kk], base[kk])
    assert e1["agents"] == base["agents"] and e1["cluster"] == base["cluster"] and e1["d_max"] == 100
    e4, v4 = compare.scale_env(base, 4, rules, bases)
    assert (v4["rows"], v4["cols"], v4["n_uav"], v4["max_episode_len"], v4["s_max"], v4["k_max"], v4["T_age"], v4["d_max"],
            v4["n_hop"], v4["comm_range"], v4["capacity"]) == (2 * base["rows"], 2 * base["cols"], 4 * len(base["agents"]),
                                                               2 * base["max_episode_len"], 4 * base["s_max"],
                                                               4 * base["cluster"]["k_max"], 800, 200, 4 * len(base["agents"]) - 1,
                                                               base["agents"][0]["comm_range"], base["capacity"]), v4
    assert e4["num_targets"] == [4 * x for x in base["num_targets"]] and e4["cluster"]["k_max"] == v4["k_max"]
    n0 = base["memory"]["max_nodes"]                                                 # 메모리 노드 상한: 규칙 sqrt -> round(n0 √k) 자연수
    assert rules["max_nodes"] == "sqrt" and e1["memory"]["max_nodes"] == n0 and v4["max_nodes"] == e4["memory"]["max_nodes"] == 2 * n0
    for kk, want in ((2, 4), (3, 5), (9, 9), (0.01, 1)):                            # 3 √2 = 4.24 -> 4, 3 √3 = 5.20 -> 5, 최소 1
        ek, vk = compare.scale_env(base, kk, dict(rules, num_targets="none", max_targets="none", target_golden_time="none",
                                                  max_episode_len="none"), bases)
        assert vk["max_nodes"] == ek["memory"]["max_nodes"] == want and isinstance(vk["max_nodes"], int), (kk, vk["max_nodes"])
    pol = [{"label": "m#0", "model": "m", "memory": True, "t_age": 400.0, "max_nodes": n0}]
    m4 = lambda item, v: compare.scale_value(int(v), compare.scale_factor(rules[item], 4))
    compare.check_memory_cfg(pol, e4, m4)                                            # 학습 3 x √4 == 평가 6, T_age 400 x 2 == 800
    pol800 = [dict(pol[0], t_age=800.0)]                                            # T_age 는 맞추고 max_nodes 만 3 vs 6
    _raises(lambda: compare.check_memory_cfg(pol800, e4), ValueError, "max_nodes")   # 규칙 없이 비교하면 다름
    from env.role.simulation import t_age_of
    assert t_age_of(e4) == 800 and len(e4["agents"]) == v4["n_uav"]                 # 실제 T_age (null 이면 max_episode_len 800)
    e5, _ = compare.scale_env(base, 4, dict(rules, T_age="none"), bases)            # 규칙 none -> 400 (!= max_episode_len 800) 명시
    assert e5["memory"]["T_age"] == 400 and t_age_of(e5) == 400
    e9, v9 = compare.scale_env(base, 4, dict(rules, capacity="sqrt", sensor_range="sqrt", comm_range="sqrt"), bases)
    assert (v9["capacity"], v9["sensor_range"], v9["comm_range"]) == (2 * base["capacity"], 2 * base["agents"][0]["sensor_range"],
                                                                      2 * base["agents"][0]["comm_range"])
    assert e9["agents"][0]["sensor_range"] == v9["sensor_range"] and e9["capacity"] == v9["capacity"]
    print(f"[7] scale settings / rules / figures checked; k=1 == eval env; k=4: {v4}")

    from eval_common.model_loader import seed_text
    from training.seeding import env_seed
    seeds = {env_seed(0, wk, v) for wk in range(11) for v in range(4)}
    assert len(seeds) == 44 and env_seed(7, 3, 0) == 10 and env_seed(0, 1, 1) != env_seed(1, 1, 1)
    assert (seed_text(True, 0), seed_text(True, None), seed_text(False, None)) == ("seed 0", "seed null", "seed 미기록")
    print("[8] env_seed distinct over workers x envs (env 0 = seed + worker), seed_text recorded / null / missing")

    import tempfile
    import yaml
    from mc_evaluation import plots
    from training.config_loader import load_config
    mc = yaml.safe_load(open(os.path.join(main_mc.ROOT, "mc_evaluation", "config", "mc.yaml")))
    assert main_mc.eval_seeds({}, 3) == [0, 1, 2] and main_mc.eval_seeds({"seed_start": 10}, 3) == [10, 11, 12]
    for bad in (-1, 1.5, "10", True):
        _raises(lambda: main_mc.eval_seeds({"seed_start": bad}, 3), ValueError, "seed_start")
    n_train_eval = int(load_config()["eval"]["n_seeds"])
    seeds = main_mc.eval_seeds(mc, mc["n_seeds"])
    assert mc["seed_start"] == 10 and min(seeds) >= n_train_eval, (mc["seed_start"], n_train_eval)   # best 선택 seed 와 안 겹침
    assert all("conflict" in c["figures"] for c in mc["comparisons"]) and "conflict" in compare.FIGURES
    assert set(plots.CONFLICT_METRICS) <= set(main_mc._metrics(mc, []))
    ms2 = [{"name": "x", "label": "X", "no_model": True}, {"name": "y", "label": "Y", "no_model": False}]
    summ = [{"policy": n, "metric": k, "mean": 2.0 + i, "ci_lo": 1.5 + i, "ci_hi": 2.5 + i}
            for i, n in enumerate(("x", "y")) for k in plots.CONFLICT_METRICS]
    tm = {k: {"x": [2.0], "y": [2.8, 3.2]} for k in plots.CONFLICT_METRICS}
    from eval_common.paper_style import method_styles
    with tempfile.TemporaryDirectory() as d:
        files = plots.fig_conflict({"id": "c", "methods": ["x", "y"], "pairs": [("y", "x")]}, summ, tm, ms2,
                                   method_styles(["x", "y"], None), d, dpi=50)
        assert sorted(os.path.basename(f) for f in files) == ["fig_conflict.csv", "fig_conflict.pdf", "fig_conflict.png"], files
        assert all(os.path.getsize(f) > 0 for f in files)
    _, _, conflict, _ = main_mc.sweep_params(mc, [m["name"] for m in mc["methods"]], [])
    assert conflict == list(plots.CONFLICT_METRICS), conflict
    _raises(lambda: main_mc.sweep_params(dict(mc, sweep=dict(mc["sweep"], conflict_metrics=["foo"])), [], []), ValueError,
            "conflict_metrics")
    print(f"[9] eval seeds {seeds[0]}..{seeds[-1]} (seed_start 10, training best-selection seeds 0..{n_train_eval - 1} disjoint); "
          f"conflict figure in all comparisons + fig_conflict saved; sweep conflict_metrics {conflict}")
    print("test_mc_comparisons: all ok")


if __name__ == "__main__":
    main()

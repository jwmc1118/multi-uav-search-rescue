"""에너지 고갈 없음 (불변식) 점검 + 귀환 원인 비율 보고 — 학습 설정 env (training/config, 배터리 B = 150), ray 불필요.

    python -m tests.role.test_energy_invariant [n_episodes]      (기본 50, 병렬 프로세스)

[1] 무작위 정책 (learn_learn_learn 조합, 역할 · 구조 · 탐색을 마스크 안에서 균등 무작위 — policies/role_rules.py RandomDecider) 과
    규칙 파이프라인 (llf_minpos) 각 n 에피소드: 매 step 끝에 모든 UAV 가 e^i_t >= drain · d_kn(p^i_t) (귀환 거리 = 관측된 free 셀만
    지나는 depot BFS), 에피소드 energy_depleted = 0.
[2] llf_minpos 처음 30 에피소드의 RETURN 시작 원인 비율 (supply / energy (E5) / no_candidate / partial / voluntary_energy) 과
    (return_energy + return_no_candidate) / 전체 귀환 — 보고만 (30–50 % 범위 밖이어도 실패 아님).
"""
import copy
import sys
from multiprocessing import Pool

import numpy as np

COMBOS = {"random": {"role": "learn", "rescue": "learn", "explore": "learn"},
          "llf_minpos": {"role": "llf", "rescue": "llf", "explore": "minpos"}}


def run_episode(args):
    """(정책 이름, seed) -> 에피소드 요약 (불변식 위반 수 · 최소 여유 e - drain · d_kn · 귀환 원인)."""
    name, seed = args
    from env.role.simulation import RoleSimulation
    from policies.role_rules import RandomDecider, RuleDecider
    from training.config_loader import load_config
    ec = copy.deepcopy(load_config()["env_config"])
    ec["components"] = COMBOS[name]
    ec["events"] = dict(ec.get("events") or {}, log_dir=None)
    sim = RoleSimulation(ec)
    sim.random_state = np.random.RandomState(seed)
    sim.reset()
    dec = RandomDecider(seed) if name == "random" else RuleDecider()
    bad, slack, steps = 0, 10 ** 9, 0
    done, info = False, {}
    while not done:
        done, info = sim.step(dec)
        steps += 1
        for i, a in enumerate(sim.agents):
            d = sim.d_kn(i)
            s = a.energy - sim.drain * (d if d is not None else 10 ** 6)
            slack = min(slack, s)
            bad += int(s < 0)
    es = info["event_stats"]
    return {"name": name, "seed": seed, "bad": bad, "slack": slack, "depleted": es["energy_depleted"], "steps": steps,
            "causes": es["return_causes"], "forced": es["forced_return"], "charges": es["charges_per_uav"],
            "rescue": info["rescued_total"] / max(1, len(sim.targets))}


def main(n=50):
    jobs = [(name, s) for name in COMBOS for s in range(n)]
    with Pool(min(12, len(jobs))) as pool:
        out = pool.map(run_episode, jobs)
    for name in COMBOS:
        rs = [r for r in out if r["name"] == name]
        assert all(r["depleted"] == 0 for r in rs), [(r["seed"], r["depleted"]) for r in rs if r["depleted"]]
        assert all(r["bad"] == 0 for r in rs), [(r["seed"], r["bad"]) for r in rs if r["bad"]]
        print(f"[1] {name}: {len(rs)} episodes, {sum(r['steps'] for r in rs)} steps — energy_depleted 0, e >= d_kn every UAV-step "
              f"(min slack e - d_kn {min(r['slack'] for r in rs)}), forced returns {sum(r['forced'] for r in rs)}, "
              f"charges / UAV {np.mean([r['charges'] for r in rs]):.2f}, rescue rate {np.mean([r['rescue'] for r in rs]):.3f}")
    rs = [r for r in out if r["name"] == "llf_minpos"][:30]
    tot = {k: sum(r["causes"][k] for r in rs) for k in rs[0]["causes"]}
    n_ret = max(1, sum(tot.values()))
    frac = {k[len("return_"):]: v / n_ret for k, v in tot.items()}
    share = (tot["return_energy"] + tot["return_no_candidate"]) / n_ret
    print(f"[2] llf_minpos {len(rs)} episodes: returns {sum(tot.values())}, cause ratio "
          + ", ".join(f"{k} {v:.3f}" for k, v in frac.items())
          + f"; energy + no_candidate = {share:.3f} ({'inside' if 0.3 <= share <= 0.5 else 'outside'} 30–50 %, report only)")
    print("test_energy_invariant: all ok")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 50)

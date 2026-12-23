"""에피소드 실행 + 지표 계산 공용 함수 — main_mc (eval_common/parallel.py) · slot_analysis 가 같이 쓴다.

    run_episode_detailed(sim, policy, seed)   seed 로 맵 / 조난자 / 골든타임 / 시작 위치를 고정 생성하고 정책 샘플링도 같은
                                     seed 로 고정 (정책끼리 같은 상황에서 비교). 에피소드 끝 지표 · 시계열 · 초기 상태 지문.
    parse_seeds('0-99' / '0,3,7')    seed 목록
"""
import numpy as np

from env.core.modes import Mode

def parse_seeds(text):
    """'0-99' / '0,3,7' / '0-4,10' -> [int]."""
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


# ---------------------------------------------------------------- 상세 실행 (main_mc)

def init_signature(sim):
    """reset 직후 초기 상태 지문 — 맵 / depot / 조난자 (위치 · 골든타임 · 마감) / UAV (위치 · 용량 · 센서 · 통신).
    같은 seed 에서 두 정책의 초기 상태가 같은지 확인용."""
    import hashlib
    h = hashlib.md5()
    h.update(np.asarray(sim.obstacles, dtype=np.uint8).tobytes())
    h.update(repr(tuple(sim.depot)).encode())
    h.update(repr([(tuple(t.pos), t.golden_time, t.end_time) for t in sim.targets]).encode())
    h.update(repr([(tuple(a.pos), a.capacity, a.sensor_range, a.comm_range) for a in sim.agents]).encode())
    return h.hexdigest()


# ---------------------------------------------------------------- 슬롯 잘림 (읽기 전용 — env 동작에 영향 없음)

SLOT_KEYS_S = ("role_decisions", "trunc_decisions_S", "dropped_S", "dropped_reachable_S", "dropped_urgent_S", "best_dropped_S")
SLOT_KEYS_K = ("s1_decisions", "trunc_decisions_K", "dropped_K", "dropped_K_cells")


def slot_snapshot(sim):
    """결정 직전 (step 시작 전) UAV 별 S / K 슬롯 잘림. victim_slots / group_clusters 는 직전 step 끝에 만들어지고 결정 중에는
    바뀌지 않으므로 이 시점 값이 결정 때 값과 같다. 반환 [dict] (UAV 순):
      S  n_assignable        할당 가능 후보 수 (자르기 전 = sim.n_assignable)
         dropped        잘려서 victim_slots (rescue 행동 / S 노드 앞쪽) 에 못 들어간 후보 수 = max(0, n_assignable - s_max)
         reachable      잘린 후보 중 d <= τ - t (골든타임 안 도달) 인 수 — 후보 조건 (_assignable) 이 같은 조건이라 항상 = dropped
         urgent         잘린 후보 중 slack (τ - t - d) 이 남은 후보의 최소 slack 보다 작은 (더 급한) 수
         best_dropped   전체 후보에서 규칙 정책 기준 (rule_rescue 한 대 키: slack -> id) 으로 고를 생존자가 잘린 쪽에 있음
      K  n_blobs, dropped (슬롯 밖 덩어리 수), dropped_cells (그 셀 수 합)"""
    from env.core.targets import deadline
    out = []
    for i in range(sim.n_agents):
        held = sim.held_by_others(i, exclude=getattr(sim, "slot_exclude", ()))   # env 와 같은 기준 (재결정 UAV 의 목표는 풀림)
        ok = [ti for ti, t in enumerate(sim.targets)
              if t.discovered and sim.knowledge.known_free[i][t.pos] and ti not in held and sim._assignable(i, ti)]
        ok.sort(key=lambda ti: (deadline(sim.targets[ti]) - sim.time - sim._dist(i, sim.targets[ti].pos),
                                sim._dist(i, sim.targets[ti].pos), ti))          # env _build_victim_slots 와 같은 키
        assert len(ok) == sim.n_assignable[i] and ok[:sim.s_max] == list(sim.victim_slots[i]), "slot_snapshot != env victim_slots"
        kept, cut = ok[:sim.s_max], ok[sim.s_max:]
        slack = {ti: deadline(sim.targets[ti]) - sim.time - sim._dist(i, sim.targets[ti].pos) for ti in ok}
        min_kept = min((slack[ti] for ti in kept), default=None)
        best = min(ok, key=lambda ti: (slack[ti], ti)) if ok else None
        g = sim.comp[i]
        blobs = sim.blobs[g] if g < len(getattr(sim, "blobs", [])) else []
        slot_ids = {b.id for b in sim.group_clusters[g]}
        dk = [b for b in blobs if b.id not in slot_ids]
        out.append({"n_assignable": len(ok), "dropped": len(cut),
                    "reachable": sum(1 for ti in cut if 0 <= sim._dist(i, sim.targets[ti].pos) <= deadline(sim.targets[ti]) - sim.time),
                    "urgent": sum(1 for ti in cut if min_kept is not None and slack[ti] < min_kept),
                    "best_dropped": bool(cut) and best in cut,
                    "n_blobs": len(blobs), "k_dropped": len(dk), "k_dropped_cells": int(sum(b.size for b in dk))})
    return out


def _slot_accumulate(acc, snap, info, sim, decision_log, seed, policy_name):
    for i, sn in enumerate(snap):
        if info["role_valid"][i] > 0:
            acc["role_decisions"] += 1
            acc["trunc_decisions_S"] += int(sn["dropped"] > 0)
            acc["dropped_S"] += sn["dropped"]
            acc["dropped_reachable_S"] += sn["reachable"]
            acc["dropped_urgent_S"] += sn["urgent"]
            acc["best_dropped_S"] += int(sn["best_dropped"])
        if info["explore_valid"][i] > 0:
            acc["s1_decisions"] += 1
            acc["trunc_decisions_K"] += int(sn["k_dropped"] > 0)
            acc["dropped_K"] += sn["k_dropped"]
            acc["dropped_K_cells"] += sn["k_dropped_cells"]
        if decision_log is not None and (info["role_valid"][i] > 0 or info["explore_valid"][i] > 0):
            decision_log.append(dict(policy=policy_name, seed=seed, time=int(info["time"]) - 1, uav=i,
                                     n_targets=len(sim.targets), max_episode_len=int(sim.cfg["max_episode_len"]),
                                     role=bool(info["role_valid"][i] > 0), s1=bool(info["explore_valid"][i] > 0), **sn))


def _slot_metrics(acc):
    """에피소드 합계 + 결정 1 회당 평균 + 잘림이 있었던 결정 비율."""
    m = dict(acc)
    nr, nk = max(1, acc["role_decisions"]), max(1, acc["s1_decisions"])
    m.update({"trunc_frac_S": acc["trunc_decisions_S"] / nr if acc["role_decisions"] else float("nan"),
              "dropped_S_per_dec": acc["dropped_S"] / nr if acc["role_decisions"] else float("nan"),
              "dropped_urgent_S_per_dec": acc["dropped_urgent_S"] / nr if acc["role_decisions"] else float("nan"),
              "best_dropped_frac_S": acc["best_dropped_S"] / nr if acc["role_decisions"] else float("nan"),
              "trunc_frac_K": acc["trunc_decisions_K"] / nk if acc["s1_decisions"] else float("nan"),
              "dropped_K_per_dec": acc["dropped_K"] / nk if acc["s1_decisions"] else float("nan"),
              "dropped_K_cells_per_dec": acc["dropped_K_cells"] / nk if acc["s1_decisions"] else float("nan")})
    return m


# ---------------------------------------------------------------- 할당 충돌 (읽기 전용 — env 동작에 영향 없음)

CONFLICT_KEYS = ("conflict_concurrent", "conflict_concurrent_same_group", "conflict_concurrent_cross_group", "wasted_trips",
                 "wasted_steps", "conflict_reward")


class ConflictTracker:
    """구조 할당 충돌 (모든 정책에 같은 정의). step 마다 before(sim) -> sim.step... -> after(sim), 끝나면 metrics(sim).
      동시 추격   새 구조 목표 결정 시점에 다른 UAV 가 같은 생존자를 쫓는 중 (env/role/simulation.py _log_rescue_choice,
                  ev_stats concurrent_same / concurrent_cross, 결정 수 rescue_new_decisions = 같은 생존자 유지 제외)
      헛걸음      UAV i 의 추격 (같은 생존자 k 를 RESCUE 목표로 둔 연속 step, 그 step 에 실제로 향한 목표 = sim.last_ctx.chosen_target)
                  이 끝났을 때 (목표 변경 · 역할 변경 · 에피소드 끝) k 가 다른 UAV 에게 구조되어 있으면 1 회,
                  낭비 step = 그 추격 동안 실제로 움직인 step 수 (k 가 구조된 뒤 모르고 계속 간 step 포함)
      보상 기준   중복 추격 step 수 = 학습 보상 task_conflict 와 같은 판정 (env/role/simulation.py _dup_chase, rw_stats dup_steps —
                  매 step RESCUE UAV 가 향한 생존자가 (A) 이미 다른 UAV 에게 구조됨 / (B) 더 가까운 UAV 가 같은 생존자를 향함, 실제
                  지도 BFS, 그룹 무관). 모든 조합에 같은 판정"""

    def __init__(self, sim):
        self.chase = [None] * sim.n_agents                       # UAV 별 (생존자, 움직인 step 수)
        self.wasted_trips = self.wasted_steps = 0
        self._conc = 0

    @staticmethod
    def _concurrent(sim):
        return sim.ev_stats["concurrent_same"] + sim.ev_stats["concurrent_cross"]

    def before(self, sim):
        self.prev_pos = [a.pos for a in sim.agents]
        self._conc = self._concurrent(sim)

    def _end(self, sim, i):
        k, moved = self.chase[i]
        t = sim.targets[k]
        if t.rescued_at is not None and t.rescued_by != i:
            self.wasted_trips += 1
            self.wasted_steps += moved
        self.chase[i] = None

    def after(self, sim):
        """반환: 이번 step 동시 추격 수 (시계열)."""
        ctx = sim.last_ctx
        for i, a in enumerate(sim.agents):
            k = ctx.chosen_target[i] if ctx.chosen_mode[i] is Mode.RESCUE else None
            if self.chase[i] is not None and self.chase[i][0] != k:
                self._end(sim, i)
            if k is not None:
                c, moved = self.chase[i] or (k, 0)
                self.chase[i] = (c, moved + int(a.pos != self.prev_pos[i]))
        return self._concurrent(sim) - self._conc

    def metrics(self, sim):
        for i in range(sim.n_agents):
            if self.chase[i] is not None:
                self._end(sim, i)
        st = sim.ev_stats
        n = st["rescue_new_decisions"]
        m = {"conflict_concurrent": st["concurrent_same"] + st["concurrent_cross"],
             "conflict_concurrent_same_group": st["concurrent_same"],
             "conflict_concurrent_cross_group": st["concurrent_cross"],
             "wasted_trips": self.wasted_trips, "wasted_steps": self.wasted_steps,
             "conflict_reward": sim.rw_stats["dup_steps"], "rescue_decisions": n}
        m.update({f"{k}_per_dec": m[k] / n if n else float("nan") for k in CONFLICT_KEYS})
        return m


# ---------------------------------------------------------------- 진단 (상한 · 통신 그룹 · 만료 원인)

def upper_bounds(sim):
    """reset 직후 sim 의 이론적 상한 (mc_evaluation/upper_bound.py bounds — 같은 계산): ub_loose (depot 에서 골든타임 안에
    도달 가능한 조난자 비율), ub_edf (전지적 EDF 스케줄 구조 비율)."""
    from env.core.targets import deadline as _deadline
    from mc_evaluation.upper_bound import bounds
    inst = {"obstacles": np.array(sim.obstacles, bool), "depot": tuple(sim.depot),
            "targets": [(tuple(t.pos), int(_deadline(t)), int(t.golden_time)) for t in sim.targets],
            "capacity": int(sim.cfg["capacity"]), "n_agents": sim.n_agents, "t_max": int(sim.cfg["max_episode_len"]),
            "battery": int(sim.cfg["battery_capacity"])}
    b = bounds(inst)
    return {"ub_loose": b["ub_loose"], "ub_edf": b["ub_edf"]}


def _assigned_now(sim):
    return {a.assigned_target for a in sim.agents if a.mode is Mode.RESCUE and a.assigned_target is not None}


def event_shape(sim):
    """재결정 이벤트 (step 시작 전) 의 크기 — 결정 UAV 수, 그 UAV 들의 통신 그룹 중 가장 큰 크기, 그 그룹들이 아는 미구조 · 미만료
    생존자 수, 그 그룹들의 덩어리 슬롯 수 합 (캐시를 채우지 않는 읽기 — 결정 시간에 영향 없음)."""
    dec = [i for i in range(sim.n_agents) if sim.kind[i] is not None]
    gs = sorted({sim.comp[i] for i in dec})
    known = set()
    for g in gs:
        for j in sim.groups[g]:
            known |= sim._known_victims(j)
    return {"n_deciding": len(dec), "group_size": max((len(sim.groups[g]) for g in gs), default=0), "n_known": len(known),
            "n_blobs": sum(len(sim.group_clusters[g]) for g in gs)}


def run_episode_detailed(sim, policy, seed, timeseries=True, decision_log=None, event_log=None):
    """한 에피소드 (sim.random_state = RandomState(seed), sim.reset(), policy.seed(seed)). 반환 (지표 dict, 시계열 [dict] (step 마다), 초기 상태 지문).
    추가 지표: rescue_time_mean (구조 완료 시각 평균), discover_to_rescue_mean (구조된 조난자의 발견 -> 구조 step 평균),
    undiscovered (끝날 때 한 번도 발견되지 않은 조난자 수), golden_slack_mean ((마감 - 구조 시각) / 골든타임 평균, 구조된 조난자),
    rescued_per_uav, decisions (결정 수 = role + rescue + explore 1 단계).
    슬롯 잘림 (slot_snapshot, 결정 시점 UAV 기준): S = 역할 결정, K = explore 1 단계 결정에서 센다.
      role_decisions, trunc_decisions_S, dropped_S, dropped_reachable_S, dropped_urgent_S, best_dropped_S,
      s1_decisions, trunc_decisions_K, dropped_K, dropped_K_cells + 결정당 평균 (*_per_dec) · 잘림 결정 비율 (trunc_frac_*).
      s_nodes_overflow = env ev_stats survivor_truncated (그룹이 아는 미구조 생존자 전체 > s_max 인 역할 결정 수 — 맡겨짐 /
      도달 불가 생존자까지 포함한 S 노드 넘침, 할당 후보 잘림이 아님), blob_overflow_group_steps (덩어리 > k_max 인 그룹 · step 수).
    decision_log (list) 를 주면 결정마다 slot_snapshot 행을 덧붙인다 (시간대 / 조난자 수별 분석용).
    진단: ub_loose / ub_edf (upper_bounds), rescue_over_ub = rescue_rate / ub_loose,
      group_size_mean (step 마다 통신 그룹 평균 크기 = N / 그룹 수, 에피소드 평균), n_groups_mean, isolated_frac (혼자인 UAV 비율),
      만료 원인 (N_T 대비): expire_undiscovered_rate (미발견 상태로 만료), expire_unassigned_rate (발견했지만 아무도 맡지 않음),
      expire_assigned_rate (RESCUE UAV 가 맡고 있던 중 만료 — 만료 step 직전 배정 기준, env 가 만료 때 배정을 해제하므로),
      unresolved_end_rate (끝날 때 구조도 만료도 안 된 조난자).
    할당 충돌 (ConflictTracker): conflict_concurrent (_same_group / _cross_group), wasted_trips, wasted_steps, conflict_reward,
      rescue_decisions (새 구조 목표 결정 수) + 각 결정당 비율 *_per_dec.
    CBBA (rescue cbba 조합, 아니면 nan / 0): cbba_rounds (합의 1 회당 번들이 바뀐 라운드 수 평균), cbba_cap_hits (라운드 상한 도달
      수), cbba_rounds_max (에피소드 안 합의 1 회의 라운드 수 최댓값).
    rescue_fallback (role learn + rescue llf / cbba, 아니면 0): 구조 할당을 못 받은 RESCUE UAV 수 = rescue_fallback_explore
      (EXPLORE 로) + rescue_fallback_return (탐색 불가라 RETURN 으로).
    rule_unassigned (규칙 role llf / cbba, 아니면 0): 구조 할당에 참여했지만 배정받지 못한 UAV 수 = rule_unassigned_explore +
      rule_unassigned_return.
    expired (만료 수), discover_time_mean (발견된 생존자의 첫 발견 step 평균, 에피소드 시작 = 0).
    결정 시간 (env/role/stage_timer.py, 재결정 이벤트 step 마다 — 이벤트가 아닌 step 은 세지 않는다, CPU · 프로세스당 torch
      스레드 1): 이벤트 1 회 = 그 결정을 준비한 직전 step 끝 (t = 0 은 reset) 의 준비 (belief 병합 · BFS 장 · 덩어리 · 구간
      rebalance · 재결정 원인) + 모델 act (관측 · forward) + env _decide (역할 · 구조 할당 · 탐색 1 · 2 단계). 시뮬레이션 (구조 ·
      만료 처리) · 보상 재료 (중복 추격 · 목표 전환) · 통계는 뺀다. t_<단계>_ms (STAGES: belief, dist, frontier, obs_gnn, infer,
      assign, explore) = 이벤트당 평균 ms, decision_ms = 단계 합의 이벤트당 평균, decision_events = 이벤트 수,
      infer_ms_per_uav = t_infer 합 / 결정 UAV 수 합 (모델이 있는 정책만, 아니면 nan).
    dist_clip_frac: 관측 거리 특징 (d / d_max — U–S · U–F · S–S · S–F · F–F · depot, 도달 가능한 거리만) 중 1 을 넘어 1 로 잘린
      비율 (env/role/simulation.py _count_clip, 계산할 때 1 회씩 — 관측을 만들지 않는 모델 없는 조합은 nan).
    event_log (list) 를 주면 이벤트마다 {event, t_<단계>_ms, decision_ms, wall_ms (창 시간 - skip, 단계 합 점검용), event_shape}.
    에너지 · 귀환: ret_<원인>_frac (RETURN 시작 원인 비율 — supply / energy (E5) / voluntary_energy / no_candidate / partial,
      env/role/simulation.py RETURN_CAUSES, RETURN 이 없으면 nan), n_returns (RETURN 시작 수), forced_return (E5 수),
      charges_per_uav (UAV 당 충전 횟수), energy_depleted (e < 0 UAV-step, 0 이어야 함), energy_mean (step 평균 팀 에너지 / B),
      E5 진단 e5_rescue_enroute / e5_search / e5_other (E5 때 역할 RESCUE / EXPLORE / 그 외 수), rescue_wasted_rate (E5 로 해제된
      구조 목표 / 구조 목표 새 할당, 할당 없으면 nan), e5_fallback_depot_dist (d_kn 없어 depot_dist 대체값을 쓴 수, 0 이어야 함),
      expire_found_rate (발견 후 만료 / N_T = expire_unassigned_rate + expire_assigned_rate).
    역할 결정 비율: dec_role_explore / dec_role_rescue / dec_role_return (그 에피소드 역할 결정 중 각 역할 비율 — 실종자 수 sweep 으로
      실종자 수별 역할 비율). 배치: layout (uniform / cluster / file), layout_K, layout_sigma, layout_rho_bg.
    시계열: step, cum_rescue_rate, cum_discover_rate, explored, role_explore / role_rescue / role_return (UAV 비율),
      conflict_concurrent (그 step 의 동시 추격 수), energy_mean (팀 평균 에너지 / B)."""
    from env.core.targets import deadline
    from env.role.stage_timer import STAGES, add
    sim.random_state = np.random.RandomState(seed)
    sim.reset()
    policy.seed(seed)
    sig = init_signature(sim)
    n_t = max(1, len(sim.targets))
    conflict = esc = decisions = blob_trunc = 0
    acc = {k: 0 for k in SLOT_KEYS_S + SLOT_KEYS_K}
    pname = getattr(policy, "name", "")
    ub = upper_bounds(sim)
    exp_cause = {"undiscovered": 0, "unassigned": 0, "assigned": 0}
    grp = {"size": 0.0, "n": 0.0, "iso": 0.0, "steps": 0}
    st_sum = dict.fromkeys(STAGES, 0.0)                            # 이벤트 단계 시간 합 (초)
    dec_events = dec_uavs = 0
    tracker = ConflictTracker(sim)
    role_dec = np.zeros(3)                                         # 역할 결정 수 (EXPLORE, RESCUE, RETURN)
    done, info, ts = False, {}, []
    while not done:
        event = any(k is not None for k in sim.kind)               # 이번 step 재결정 이벤트 (결정 대상 UAV 있음)
        shape = event_shape(sim) if event else None
        pre = sim.tm_pre                                           # 이 결정을 준비한 직전 step 끝 (reset) 의 단계 시간
        snap = slot_snapshot(sim)
        tracker.before(sim)
        held_before = _assigned_now(sim)
        done, info = policy.step(sim)
        if event:
            tt = add(pre, sim.tm_dec)                              # 준비 + 이번 step 결정 (act + _decide)
            for k in STAGES:
                st_sum[k] += tt[k]
            dec_uavs += shape["n_deciding"]
            if event_log is not None:
                event_log.append({"event": dec_events, "step": int(info["time"]) - 1,
                                  **{f"t_{k}_ms": 1000.0 * tt[k] for k in STAGES},
                                  "decision_ms": 1000.0 * sum(tt[k] for k in STAGES),
                                  "wall_ms": 1000.0 * (tt["_window"] - tt["_skip"]), **shape})
            dec_events += 1
        n_conc = tracker.after(sim)
        for i, v in enumerate(info["role_valid"]):
            if v:
                role_dec[int(info["role"][i])] += 1
        n_dec = int(sum(info["role_valid"]) + sum(info["rescue_valid"]) + sum(info["explore_valid"]))
        decisions += n_dec
        conflict += int(info["rescue_conflict_cross"])
        esc += int(info["redecide"])
        _slot_accumulate(acc, snap, info, sim, decision_log, seed, pname)
        for ti, t in enumerate(sim.targets):
            if t.expired_at == sim.time:
                exp_cause["undiscovered" if not t.discovered else ("assigned" if ti in held_before else "unassigned")] += 1
        sizes = [len(g) for g in sim.groups]
        grp["size"] += sim.n_agents / max(1, len(sizes))
        grp["n"] += len(sizes)
        grp["iso"] += sum(1 for z in sizes if z == 1) / max(1, sim.n_agents)
        grp["steps"] += 1
        blob_trunc += sum(1 for bl in getattr(sim, "blobs", []) if len(bl) > sim.k_max)
        if timeseries:
            roles = np.bincount(np.asarray(info["role"], int), minlength=3) / max(1, len(info["role"]))
            ts.append({"step": int(info["time"]), "cum_rescue_rate": info["rescued_total"] / n_t,
                       "cum_discover_rate": info["discovered_total"] / n_t, "explored": float(info["explored"]),
                       "role_explore": float(roles[0]), "role_rescue": float(roles[1]), "role_return": float(roles[2]),
                       "conflict_concurrent": n_conc, "energy_mean": float(info.get("energy_mean", float("nan")))})
    rescued = [t for t in sim.targets if t.rescued_at is not None]
    m = {"rescue_rate": info["rescued_total"] / n_t, "expire_rate": info["expired_total"] / n_t,
         "discover_rate": info["discovered_total"] / n_t, "explored": info["explored"],
         "same_cell": info["same_cell_total"], "conflict_cross": conflict, "escalations": esc,
         "episode_len": info["time"], "n_targets": len(sim.targets), "n_agents": sim.n_agents,
         "rescue_time_mean": float(np.mean([t.rescued_at for t in rescued])) if rescued else float("nan"),
         "discover_to_rescue_mean": float(np.mean([t.rescued_at - t.discovered_at for t in rescued])) if rescued else float("nan"),
         "undiscovered": sum(1 for t in sim.targets if not t.discovered),
         "golden_slack_mean": float(np.mean([(deadline(t) - t.rescued_at) / max(1, t.golden_time) for t in rescued]))
         if rescued else float("nan"),
         "rescued_per_uav": info["rescued_total"] / max(1, sim.n_agents), "decisions": decisions,
         "infer_ms_per_uav": 1000.0 * st_sum["infer"] / dec_uavs if (hasattr(policy, "act") and dec_uavs) else float("nan"),
         "s_nodes_overflow": int(sim.ev_stats["survivor_truncated"]), "blob_overflow_group_steps": int(blob_trunc),
         **_slot_metrics(acc), **ub,
         "rescue_over_ub": (info["rescued_total"] / n_t) / ub["ub_loose"] if ub["ub_loose"] > 0 else float("nan"),
         "group_size_mean": grp["size"] / max(1, grp["steps"]), "n_groups_mean": grp["n"] / max(1, grp["steps"]),
         "isolated_frac": grp["iso"] / max(1, grp["steps"]),
         "expire_undiscovered_rate": exp_cause["undiscovered"] / n_t, "expire_unassigned_rate": exp_cause["unassigned"] / n_t,
         "expire_assigned_rate": exp_cause["assigned"] / n_t,
         "unresolved_end_rate": sum(1 for t in sim.targets if t.active) / n_t, **tracker.metrics(sim),
         "cbba_rounds": float(np.mean(sim.ev_stats["cbba_rounds"])) if sim.ev_stats["cbba_rounds"] else float("nan"),
         "cbba_cap_hits": int(sim.ev_stats["cbba_cap_hits"]), "rescue_fallback": int(sim.ev_stats["rescue_fallback"]),
         "rescue_fallback_explore": int(sim.ev_stats["rescue_fallback_explore"]),
         "rescue_fallback_return": int(sim.ev_stats["rescue_fallback_return"]),
         "rule_unassigned": int(sim.ev_stats["rule_unassigned"]),
         "rule_unassigned_explore": int(sim.ev_stats["rule_unassigned_explore"]),
         "rule_unassigned_return": int(sim.ev_stats["rule_unassigned_return"]),
         "cbba_rounds_max": int(max(sim.ev_stats["cbba_rounds"])) if sim.ev_stats["cbba_rounds"] else float("nan"),
         "expired": int(info["expired_total"]),
         "discover_time_mean": float(np.mean([t.discovered_at for t in sim.targets if t.discovered]))
         if any(t.discovered for t in sim.targets) else float("nan"),
         **{f"t_{k}_ms": 1000.0 * st_sum[k] / dec_events if dec_events else float("nan") for k in STAGES},
         "decision_ms": 1000.0 * sum(st_sum.values()) / dec_events if dec_events else float("nan"), "decision_events": dec_events,
         "dist_clip_frac": sim.dclip[0] / sim.dclip[1] if sim.dclip[1] else float("nan")}
    es = sim.event_summary()
    rc = es["return_causes"]
    n_ret = sum(rc.values())
    m.update({f"ret_{k[len('return_'):]}_frac": (v / n_ret if n_ret else float("nan")) for k, v in rc.items()})
    nd = role_dec.sum()
    m.update({"n_returns": int(n_ret), "forced_return": int(es["forced_return"]), "charges_per_uav": es["charges_per_uav"],
              "energy_depleted": int(es["energy_depleted"]), "energy_mean": es["energy_mean"],
              **{k: int(es[k]) for k in ("e5_rescue_enroute", "e5_search", "e5_other", "e5_fallback_depot_dist")},
              "rescue_wasted_rate": es["rescue_wasted_rate"],
              "expire_found_rate": (exp_cause["unassigned"] + exp_cause["assigned"]) / n_t,
              **{f"dec_role_{r}": (float(role_dec[j] / nd) if nd else float("nan"))
                 for j, r in enumerate(("explore", "rescue", "return"))},
              "layout": sim.layout_info["layout"],
              **{f"layout_{k}": (float("nan") if sim.layout_info[k] is None else float(sim.layout_info[k]))
                 for k in ("K", "sigma", "rho_bg")}})
    return m, ts, sig

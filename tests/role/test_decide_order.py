"""결정 순서 (policies/decision_order.py id_front) + utility 탐색 1 단계 + 재결정 + 학습 모델 일치 점검.

    python -m tests.role.test_decide_order

역할 단계
 [1] 그룹 안 번호 오름차순 (그룹끼리는 동시에 한 대씩) — 역할 · 생존자와 무관
utility 탐색 1 단계 (점수 (N_m / (n_m + 1)) / (d + 1)^α 최대 덩어리, α = 1, 번호 순 — 단위 점검은 tests/role/test_explore_order.py)
 [8] 덩어리 (10, 9, 8) · UAV 5 대 / (50, 6, 4) · 5 대 / 4 개 · 2 대 / 먼 2 셀 덩어리: env 의 1 단계 차례 · 덩어리 = 점수 규칙을 따로
     계산한 결과 (번호 순, 한 대마다 n 갱신) — n 갱신이 다음 UAV 의 선택을 바꾸는 장면 포함
 [9] 기존 배정자가 있는 덩어리는 n 에 포함 (재결정하지 않는 기존 배정자)
[10] 학습 경로: 앞 UAV 가 점수 최대 대신 다른 덩어리를 고르면 실제 선택으로 n_m 이 갱신되어 뒤 UAV 의 선택이 바뀜
재결정 (EXPLORE 를 고른 재결정 UAV 는 전원 1 단계, 같은 덩어리 재선택 = 새 표본 아님)
[12] 이벤트 "1" 에서 R1 -> RESCUE (|A_g| = 1 이라 R2 / R3 는 RESCUE 마스크) -> R2 / R3 EXPLORE: 1 단계에 참여해 같은 덩어리를 다시
     고름 -> explore_valid 0 (표본 아님), explore keep 2 / 2
[13] R1 이 빠진 영역은 rebalance 로 다시 나뉘고 남은 UAV 는 자기 goal 쪽 구간 유지
[14] 구조를 마치고 EXPLORE 로 돌아온 UAV 는 1 단계 참여
[15] 새 UAV 가 R1~R3 의 덩어리에 합류하고 R1~R3 도 같은 step 에 재결정 -> 넷 다 1 단계 · 2 단계, 새 표본은 R0 만
학습 모델 (검증: env 와 모델의 결정 순서 · 결과 일치)
[11] 9 조합 learn_<rescue>_<explore> + 규칙 role 학습 조합 llf_learn · cbba_learn 각각 정책 rollout (무작위 초기화, seed 0 · 1, 100 step 넘게): 모델이 디코딩한 차례 (역할 /
     1 단계) == env 의 차례, 모델의 할당 (rescue learn = 고른 생존자, rescue llf / cbba · explore learn = 모델 안 할당 재현 —
     배정 생존자 · fallback) == env 실제 할당, explore learn 의 1 단계는 모델 행동 그대로 (대체 규칙 0), 마스크 위반 0.
     규칙 role: 모델의 역할 (용량 0 = RETURN, 나머지 RESCUE 후보) == env 의 할당 참여 / RETURN
"""
import numpy as np

from env.core.modes import Mode
from policies.role_rules import RuleDecider
from tests.role.test_events_targeted import add_victim, fresh as _fresh
from tests.role.test_explore import connect, line, place, set_front, tick, ROWS, COLS

E, R, D = Mode.EXPLORE.value, Mode.RESCUE.value, Mode.RETURN.value
LLFU = {"role": "learn", "rescue": "llf", "explore": "utility"}      # 장면 점검 (구조 LLF, 탐색 utility)


def fresh(n=3, **over):
    """장면 sim — learn_llf_utility (역할은 role_fn, 구조 LLF, 탐색 utility 점수)."""
    return _fresh(n, components=LLFU, **over)


def run_decide(sim, role=None, rescue=None, explore=None, ev="1", parties=None):
    """parties (기본 전원) 에 이벤트 ev, role / explore = {UAV: 값} 또는 None (None 이면 대체 규칙 RuleDecider — 역할 rule_role,
    탐색 utility 점수). 반환 (role 차례, s1 차례)."""
    g = RuleDecider()
    parties = range(sim.n_agents) if parties is None else parties
    sim.events = [{ev} if i in parties else set() for i in range(sim.n_agents)]
    sim._set_decide_order()
    sim.mask_violation_step = 0

    def role_fn(i, m):
        r = (role or {}).get(i)
        return r if r is not None and m[r] else g.role(sim, i, m)

    def rescue_fn(i, m):
        u = (rescue or {}).get(i)
        if u is not None and u in sim.victim_slots[i] and m[sim.victim_slots[i].index(u)]:
            return sim.victim_slots[i].index(u)
        return g.rescue(sim, i, m)

    def explore_fn(i, m):
        k = (explore or {}).get(i)
        return k if k is not None and m[k] else g.explore(sim, i, m)
    _, sv, _, viol = sim._decide(role_fn, rescue_fn, explore_fn, lambda i, m: g.explore_sub(sim, i, m))
    assert viol == 0 and sim.mask_violation_step == 0
    sim._last_sv = sv
    return [j for st, j in sim.decision_seq if st == "role"], [j for st, j in sim.decision_seq if st == "s1"]


def check_role_order():
    sim = fresh(5)
    sim.time = 0
    place(sim, [(15, 20), (5, 8), (5, 10), (20, 5), (25, 32)])
    connect(sim, [[0, 2, 4], [1, 3]])
    set_front(sim, line(28, 10, 30))
    add_victim(sim, (5, 5), deadline=20)
    add_victim(sim, (25, 35), deadline=100)
    tick(sim)
    order, _ = run_decide(sim)
    assert order == [0, 1, 2, 3, 4], order                            # 그룹 {0, 2, 4} · {1, 3} 각각 번호 순, 그룹끼리 한 대씩
    for g in ([0, 2, 4], [1, 3]):
        assert [j for j in order if j in g] == g
    print(f"[1] role stage: groups {{0, 2, 4}} / {{1, 3}} -> order {order} (ascending UAV id within each group)")


ALPHA = 1.0


def blob_scene(sizes, n_uav, uav_pos, far=None):
    """덩어리 = 서로 떨어진 가로 줄 (크기 sizes). 반환 sim, 줄 첫 셀 목록. 1 단계 차례 α = ALPHA."""
    sim = fresh(n_uav, explore={"order_dist_alpha": ALPHA})
    sim.time = 0
    place(sim, uav_pos)
    front = np.zeros((ROWS, COLS), bool)
    starts = []
    rows = [3, 9, 15, 21, 27]
    for k, s in enumerate(sizes):
        r = rows[k]
        c0 = 2 if far is None or k != far else COLS - 1 - s
        if s > 30:                                                    # 큰 덩어리는 두 줄
            front |= line(r, 2, 31) | line(r + 1, 2, 2 + s - 31)
        else:
            front |= line(r, c0, c0 + s - 1)
        starts.append((r, c0))
    set_front(sim, front)
    tick(sim)
    return sim, starts


def blob_of(sim, i, starts):
    cells = sim.blob_index[sim.comp[i]][sim.agents[i].blob].cell_set()
    return next(k for k, st in enumerate(starts) if st in cells)


def expected_turns(sim, uavs, forced=None, update=True):
    """점수 규칙을 따로 계산: UAV 번호 순으로 닿는 덩어리 중 (N / (n + 1)) / (d + 1)^α 최대 (동률 큰 덩어리 -> 슬롯 -> 거리), 고른 덩어리
    n += 1 (update False 면 갱신 안 함 — 비교용, n 초기값 = 재결정하지 않는 기존 배정자). forced = {차례 번호: 슬롯} (학습 경로처럼
    다른 덩어리를 고름). 반환 [(UAV, 슬롯)]."""
    g = sim.comp[uavs[0]]
    slots = sim.group_clusters[g]
    n = {b.id: sum(1 for j in sim.groups[g] if j not in uavs and sim.agents[j].mode is Mode.EXPLORE and sim.agents[j].blob == b.id)
         for b in slots}
    out = []
    for j in sorted(uavs):
        m = sim.explore_mask(j)
        best = None
        for k, b in enumerate(slots):
            if not m[k]:
                continue
            d = sim.blob_dist(j, b)
            size = len(b.cell_set())
            score = (size / (n[b.id] + 1)) / (d + 1) ** ALPHA
            key = (-score, -size, k, d)
            if best is None or key < best[0]:
                best = (key, k)
        k = (forced or {}).get(len(out), best[1])
        out.append((j, k))
        if update:
            n[slots[k].id] += 1
    return out


def actual_turns(sim):
    slots = {b.id: k for k, b in enumerate(sim.group_clusters[0])}
    return [(j, slots[sim.agents[j].blob]) for s, j in sim.decision_seq if s == "s1"]


def check_explore_order():
    pos5 = [(5, 20), (11, 20), (17, 20), (23, 20), (13, 30)]
    out = []
    for sizes, n_uav, pos, far in (([10, 9, 8], 5, pos5, None), ([50, 6, 4], 5, pos5, None),
                                   ([10, 9, 8, 7], 2, [(5, 20), (20, 20)], None), ([10, 2], 2, [(3, 5), (5, 6)], 1)):
        sim, st = blob_scene(sizes, n_uav, pos, far=far)
        want = expected_turns(sim, list(range(n_uav)))
        run_decide(sim, role={i: E for i in range(n_uav)}, ev="periodic")
        got = actual_turns(sim)
        assert got == want, (sizes, got, want)
        assert [j for j, _ in got] == sorted(range(n_uav)), got                 # 번호 순
        out.append((sizes, np.bincount([k for _, k in got], minlength=len(sizes)).tolist()))
        if sizes == [10, 9, 8]:
            stale = expected_turns(sim, list(range(n_uav)), update=False)       # n 을 갱신하지 않으면 선택이 달라지는 장면
            assert stale != got, (stale, got)
    print(f"[8] stage-1 in UAV id order, score rule (N/(n+1))/(d+1)^α (α {ALPHA}, n updated per pick — without the update the "
          f"picks differ) — UAVs per blob: " + "; ".join(f"{sz} -> {c}" for sz, c in out))


def check_existing_assignee():
    pos = [(5, 20), (11, 20), (17, 20), (23, 20)]
    sim, st = blob_scene([10, 9, 8], 4, pos)
    c1 = next(b.id for b in sim.clusters_of(0) if st[0] in b.cell_set())
    sim.agents[0].mode, sim.agents[0].blob = Mode.EXPLORE, c1          # R0 이 C1 의 기존 배정자 (재결정 안 함)
    tick(sim)
    want = expected_turns(sim, [1, 2, 3])
    run_decide(sim, role={1: E, 2: E, 3: E}, parties=[1, 2, 3])
    got = actual_turns(sim)
    assert got == want, (got, want)
    sim2, st2 = blob_scene([10, 9, 8], 4, pos)                         # 기존 배정자 없음 (비교)
    free = expected_turns(sim2, [1, 2, 3])
    assert want != free, "기존 배정자가 n 에 들어가면 차례가 달라져야 하는 장면"
    print(f"[9] existing assignee R0 on C1 counted in n_C1: turns {got} (without it {free})")


def check_explore_learned():
    pos5 = [(5, 20), (11, 20), (17, 20), (23, 20), (13, 30)]
    sim, st = blob_scene([10, 9, 8], 5, pos5)
    first_free = expected_turns(sim, list(range(5)))
    alt = next(k for k in range(3) if k != first_free[0][1])            # 첫 차례 UAV 는 점수 최대 대신 다른 덩어리
    want = expected_turns(sim, list(range(5)), forced={0: alt})
    first = None

    def pick(i, m):
        nonlocal first
        if first is None:
            first = i
            return alt
        return None
    g = RuleDecider()
    sim.events = [{"periodic"} for _ in range(5)]
    sim._set_decide_order()
    sim.mask_violation_step = 0
    sim._decide(lambda i, m: E, lambda i, m: g.rescue(sim, i, m),
                lambda i, m: pick(i, m) if first is None else g.explore(sim, i, m),
                lambda i, m: g.explore_sub(sim, i, m))
    got = actual_turns(sim)
    assert got == want and got[1:] != first_free[1:], (got, want, first_free)
    print(f"[10] learned path: first UAV picks slot {alt} instead of best-score {first_free[0][1]} -> n updated by the real choice, "
          f"later turns change: {got} (utility would be {first_free})")


def retain_scene():
    """R0 은 멀리 (RETURN), R1 / R2 / R3 가 한 줄 덩어리를 나눠 탐색 중, R1 바로 옆에 새 생존자."""
    sim = fresh(4)
    sim.time = 0
    place(sim, [(28, 2), (14, 5), (14, 20), (14, 34)])
    sim.agents[0].mode, sim.agents[0].capacity = Mode.RETURN, 0
    set_front(sim, line(15, 5, 34))
    tick(sim)
    bid = sim.clusters_of(1)[0].id
    for i in (1, 2, 3):
        sim.agents[i].mode, sim.agents[i].blob = Mode.EXPLORE, bid
    tick(sim)
    return sim, bid


def check_retain():
    sim, bid = retain_scene()
    v = add_victim(sim, (14, 2), deadline=200)
    tick(sim)
    order, s1 = run_decide(sim, parties=[1, 2, 3])                     # 이벤트 "1" (재결정 대상 R1~R3)
    assert sim.agents[1].mode is Mode.RESCUE and sim.agents[1].assigned_target == v, order   # |A_g| 1: R2 / R3 RESCUE 마스크
    sv = sim._last_sv
    assert sorted(s1) == [2, 3] and all(sim.agents[i].blob == bid for i in (2, 3)), (s1, [sim.agents[i].blob for i in (2, 3)])
    assert [sv["explore_s1"][i] for i in (2, 3)] == [False, False] and [sv["explore_s1_all"][i] for i in (2, 3)] == [True, True]
    assert sim.ev_stats["explore_keep"] == 2 and sim.ev_stats["explore_redecide"] == 2
    print(f"[12] event 1: R1 -> RESCUE T{v}, R2 / R3 re-decide EXPLORE: stage 1 (s1 {s1}), same blob again -> explore_valid 0 "
          f"(option continues), keep 2 / 2")
    g2, g3 = sim.agents[2].goal, sim.agents[3].goal
    n_before = (len(sim.agents[2].cluster), len(sim.agents[3].cluster))
    sim.agents[1].pos = (14, 3)
    tick(sim)                                                          # rebalance: 담당 2 대로 다시 나눔
    a2, a3 = sim.agents[2], sim.agents[3]
    near = lambda g, cells: min(max(abs(g[0] - c[0]), abs(g[1] - c[1])) for c in cells)
    assert a2.goal == g2 and a3.goal == g3                             # goal latch: 목표 셀 그대로
    assert max(c[1] for c in a2.cluster) < min(c[1] for c in a3.cluster), "R2 / R3 좌우가 바뀜"
    assert near(g2, a2.cluster) <= 1 and near(g3, a3.cluster) == 0, (g2, g3)   # 자기 goal 쪽 구간 (경계 1 칸 이내)
    assert not (a2.cluster & a3.cluster) and len(a2.cluster) + len(a3.cluster) == 30
    print(f"[13] R1 left: rebalance re-splits the blob into 2 ({n_before} -> {(len(a2.cluster), len(a3.cluster))} cells), "
          f"R2 / R3 keep their sides (goal-side segments, goals unchanged by latch)")
    return sim, bid


def check_back_to_explore():
    sim, bid = retain_scene()
    v = add_victim(sim, (14, 2), deadline=200)
    tick(sim)
    run_decide(sim, parties=[1, 2, 3])
    a1 = sim.agents[1]
    a1.pos = sim.targets[v].pos                                        # 구조 완료
    sim.targets[v].rescued_at = sim.time
    a1.assigned_target = None
    tick(sim)
    _, s1 = run_decide(sim, role={1: E}, ev="2", parties=[1])
    assert s1 == [1] and sim.agents[1].blob is not None, s1
    print(f"[14] R1 back to EXPLORE after its rescue (event 2) -> joins stage 1 (s1 {s1}), blob C{sim.agents[1].blob}")


def check_retained_join():
    sim, bid = retain_scene()
    sim.agents[0].capacity, sim.agents[0].mode = 3, Mode.RETURN       # R0 이 귀환을 마치고 EXPLORE 로 (신규)
    sim.agents[0].pos = (16, 10)
    tick(sim)
    order, s1 = run_decide(sim, role={0: E, 1: E, 2: E, 3: E}, parties=[0, 1, 2, 3], ev="1")   # R1~R3 도 같은 이벤트에 재결정
    s2 = [j for st, j in sim.decision_seq if st == "s2"]
    sv = sim._last_sv
    assert sorted(s1) == [0, 1, 2, 3] and all(sim.agents[i].blob == bid for i in range(4)), (s1, sim.agents[0].blob)
    assert sorted(s2) == [0, 1, 2, 3], s2                              # 넷 다 2 단계 참여
    assert sv["explore_s1"] == [True, False, False, False], sv["explore_s1"]   # 새 표본은 새로 EXPLORE 인 R0 만
    assert sim.ev_stats["reselect_uavs"] == 0                          # 1 단계를 안 한 기존 배정자 없음
    print(f"[15] new UAV R0 joins the blob of R1~R3 which re-decide in the same step -> all four in stage 1 and stage 2 "
          f"(order {s2}); only R0 is a new explore sample (R1~R3 same blob -> option continues)")


def check_model_order(steps=150, seeds=(0, 1)):
    """9 조합 + llf_learn · cbba_learn 정책 rollout (무작위 초기화): 모델이 디코딩한 차례 · 할당 == env 의 차례 · 할당, 마스크 위반 0."""
    from eval_common.model_loader import combo_name
    from tests.role.smoke_role_policy import COMBOS, base_config, make
    from training.catalog import register_all
    register_all()
    for mode in COMBOS:
        torch_seed(0)
        env, prep, policy = make(base_config(mode=mode))
        N, S = env.n_agents, env.s_max
        cnt = {"steps": 0, "order": 0, "assign": 0, "fallback": 0, "mismatch": 0}
        for seed in seeds:
            env.seed(seed)
            obs = env.reset()
            for t in range(steps):
                ob = prep.transform(obs)
                ids = np.stack([np.asarray(a["s_ids"]) for a in obs["agents"]])
                needed = [obs["agents"][i]["role_needed"][0] > 0.5 for i in range(N)]
                obs_cap = [int(round(float(c))) for c in np.asarray(obs["team_capn"])]
                actions, _, _ = policy.compute_actions(ob[None], explore=True)
                rank = {k: v[0].cpu().numpy() for k, v in policy.model.last_out["stage"]["rank"].items()}
                act = {k: [int(np.asarray(a)[0]) for a in v] for k, v in actions.items()}
                obs, _, done, info = env.step(act)
                sim = env.sim
                assert info["mask_violations"] == 0, (mode, seed, t, info["mask_violations"])
                for stage in ("role", "s1") if mode[2] == "learn" else ("role",):   # 2 단계 (와 learn 이 아닌 1 단계) 는 env
                    seq = [j for s_, j in sim.last_decision_seq if s_ == stage]
                    model = [j for j in range(N) if rank[stage][j] > 0]
                    ok = sorted(seq) == sorted(model) and [rank[stage][j] for j in seq] == sorted(rank[stage][j] for j in seq)
                    cnt["mismatch"] += int(not ok)
                    cnt["order"] += len(seq)
                ctx = sim.last_ctx                                     # 결정 직후 (이동 전) 역할 · 목표
                if mode[0] != "learn":                                 # 규칙 role: 용량 0 = RETURN, 나머지 RESCUE 후보 (= env 할당 참여)
                    for i in range(N):
                        if needed[i]:
                            want = R if obs_cap[i] > 0 else D
                            cnt["mismatch"] += int(act["role"][i] != want)
                            cnt["mismatch"] += int(want == D and ctx.chosen_mode[i] is not Mode.RETURN)
                check_assign = mode[1] == "learn" or mode[2] == "learn"   # 모델이 할당을 정하거나 재현하는 조합
                for i in range(N):
                    if not (needed[i] and act["role"][i] == R and check_assign):
                        continue
                    a = act["task"][i]
                    if a < S:                                          # 모델: 생존자 슬롯 a
                        cnt["assign"] += 1
                        cnt["mismatch"] += int(not (ctx.chosen_mode[i] is Mode.RESCUE and ctx.chosen_target[i] == int(ids[i, a])))
                    else:                                              # 모델: fallback (EXPLORE 면 고른 덩어리, RETURN 이면 S)
                        cnt["fallback"] += 1
                        cnt["mismatch"] += int(ctx.chosen_mode[i] is Mode.RESCUE)
                if mode[2] == "learn":                                 # 1 단계는 모델 행동 그대로 (대체 규칙 없음)
                    cnt["mismatch"] += int(bool(sim._ruled["explore"] | sim._replaced["explore"]))
                cnt["steps"] += 1
                if done:
                    break
        assert cnt["mismatch"] == 0 and cnt["order"] > 0 and cnt["steps"] >= 100, (mode, cnt)
        print(f"[11] {combo_name(dict(zip(('role', 'rescue', 'explore'), mode)))}: {cnt['steps']} steps, {cnt['order']} ordered decisions, assignments {cnt['assign']} "
              f"(fallback {cnt['fallback']}) — model == env, mismatches 0, mask violations 0")


def torch_seed(s):
    import torch
    torch.manual_seed(s)


if __name__ == "__main__":
    check_role_order()
    check_explore_order()
    check_existing_assignee()
    check_explore_learned()
    check_retain()
    check_back_to_explore()
    check_retained_join()
    check_model_order()
    print("test_decide_order: all ok")

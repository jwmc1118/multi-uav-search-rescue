"""구조 할당 (rescue llf | cbba) — 역할 단계가 끝난 뒤 이번에 RESCUE 를 고른 UAV 끼리 생존자를 정한다.

env (env/role/simulation.py _assign_pending) 와 모델 (models/role/net.py, 탐색 단계 그래프 · fallback 재현) 이 같은 관측 값
(view) 으로 같은 함수를 부른다 — 그래서 결과가 같다. 입력은 관측의 정수 원값 (거리 · 남은 시간은 step 수):

    view(ob) / make_view(get)  관측 한 행 -> {s_ids (N,S), rescue_mask (N,S), asg_d (N,S) UAV -> 자기 S 노드 BFS, asg_tau (N,S) τ - t,
              asg_pair (N,S,S) 자기 S 노드끼리 BFS (그룹 지도, rescue cbba 만), cap (N,) 남은 용량, role (N,) 지금 역할,
              target (N,) RESCUE 목표 (-1 없음), kappa (N,) 재결정 안 함, bundle (N,B) CBBA 번들 (-1 채움), ev2 (N,) 이벤트 "2",
              group (N,N), adj (N,N)}. env 는 결정 시점의 RoleSimulation.assign_view() (관측 rl_observation 과 같은 함수 · 같은
              값 — 관측 없이 직접 계산), 모델은 관측 배치의 한 행 (make_view).
    UAV i 의 후보 = 자기 생존자 슬롯 (rescue_mask — 그룹 belief 상 미구조 · 미만료, 재결정하지 않는 UAV 가 맡지 않음, i 가 마감 안에
    닿음, 여유 시간 -> BFS 거리 -> 번호 순 상위 s_max). 할당 결과의 생존자는 항상 그 UAV 의 슬롯 안 (모델이 슬롯 번호로 재현).

llf(V, R)          LLF 매칭: 그룹마다 남은 생존자 중 σ_k = max_{남은 RESCUE UAV i} (τ_k - t - d_ik) 최소 (동률 생존자 번호) 를 고르고,
                   그 생존자를 슬롯에 가진 (= 마감 안에 닿는) 남은 UAV 중 (거리, -용량, 번호) 최소에게 배정, 그 쌍을 빼고 반복.
                   닿는 UAV 가 없는 생존자는 후보가 아니다. UAV 가 남아도 생존자가 없으면 끝. 한 대면 (여유 시간, 생존자 번호) 최소.
                   반환 {UAV: 슬롯}.
cbba_assign(V, R, cfg)   cbba: 그룹마다 policies/cbba.py cbba.
                   참여 = R (이번에 RESCUE) ∪ 재결정하지 않는 RESCUE UAV (keepers, 실행 중인 첫 항목 = 목표 고정, 나머지는 다시 입찰).
                   R 의 고정 앞부분 = 직전 번들 (자기 슬롯에 남은 항목, 마감 불가 항목 제외) 의 앞쪽 len(b) - n_reset 개
                   (all_but_first = 첫 항목) — 단 이벤트 "2" (구조 완료) UAV 는 번들을 전부 내려놓는다 (고정 없음).
                   R 이 모두 이벤트 "2" UAV 면 (구조 완료 재결정) keepers 는 참여하지 않고 번들 그대로, 경매 대상에서 keepers 번들의
                   생존자를 뺀다. 입찰 대상 = 참여 UAV 슬롯의 합집합 - 고정 항목 (- keepers 번들). 라운드 상한 =
                   ceil(max_rounds_factor · 입찰 대상 수 · 그룹 통신 그래프 지름 (최소 1)).
                   반환 (assign {UAV: 슬롯 (R 중 번들이 빈 UAV 는 없음)}, runs [(그룹 참여 UAV, 경로 {UAV: [생존자]}, info)]).
"""
import math

import numpy as np

INF = float("inf")
RESCUE = 1                                               # Mode.RESCUE.value (env/core/modes.py)


def make_view(get):
    """get(키) -> (N, ...) numpy (UAV 별 키는 UAV 축으로 쌓은 값, 팀 키는 그대로) -> 할당 입력."""
    return {"s_ids": get("s_ids"), "rescue_mask": get("rescue_mask"), "asg_d": get("asg_d"), "asg_tau": get("asg_tau"),
            "asg_pair": get("asg_pair"), "cap": get("team_capn"), "role": get("team_ctx")[:, 0:3].argmax(-1),
            "target": get("team_target"), "kappa": get("team_kappa"), "bundle": get("team_bundle"), "ev2": get("team_ev2"),
            "group": get("group"), "adj": get("adj")}


def view(ob):
    """env 관측 (rl_observation dict, agents = UAV 별 dict 튜플) -> 할당 입력."""
    agent_keys = set(ob["agents"][0])
    return make_view(lambda k: np.stack([np.asarray(a[k]) for a in ob["agents"]]) if k in agent_keys else np.asarray(ob[k]))


def slots_of(V, i):
    """UAV i 의 후보 {생존자: (d, τ - t, 슬롯)} (rescue_mask 안)."""
    ids, m = V["s_ids"][i], V["rescue_mask"][i] > 0.5
    return {int(round(float(ids[s]))): (int(round(float(V["asg_d"][i][s]))), int(round(float(V["asg_tau"][i][s]))), s)
            for s in range(len(ids)) if ids[s] >= 0 and m[s]}


def _groups(V, R):
    """R 을 통신 그룹별로 [(그룹 멤버, 그 그룹의 R)] (그룹 첫 멤버 순)."""
    out, seen = [], set()
    for i in sorted(R):
        members = tuple(int(j) for j in np.flatnonzero(V["group"][i] > 0.5))
        if members in seen:
            continue
        seen.add(members)
        out.append((members, [j for j in sorted(R) if j in members]))
    return out


def llf(V, R):
    out = {}
    for _, P in _groups(V, R):
        slots = {i: slots_of(V, i) for i in P}
        left, used = list(P), set()
        while left:
            best = None
            for k in sorted(set().union(*[slots[i].keys() for i in left]) - used):
                reach = [i for i in left if k in slots[i]]
                if not reach:
                    continue
                sig = max(slots[i][k][1] - slots[i][k][0] for i in reach)
                if best is None or (sig, k) < best[0]:
                    best = ((sig, k), k, reach)
            if best is None:
                break
            _, k, reach = best
            i = min(reach, key=lambda j: (slots[j][k][0], -int(V["cap"][j]), j))
            out[i] = slots[i][k][2]
            left.remove(i)
            used.add(k)
    return out


def path_feasible(i, path, d0, dpair, deadline):
    """경로를 앞에서부터 따라가며 마감을 넘기는 생존자를 뺀 경로 (뺄 때마다 다시 계산, 시각은 지금 = 0 기준)."""
    path = list(path)
    while True:
        now, prev, bad = 0.0, None, None
        for j in path:
            now += d0(i, j) if prev is None else dpair(prev, j)
            if now > deadline(j):
                bad = j
                break
            prev = j
        if bad is None:
            return path
        path.remove(bad)


def diameter(V, members):
    """통신 그래프 (adj, 1-hop) 의 그룹 지름 (hop 수, 1 대면 0)."""
    adj = V["adj"] > 0.5
    best = 0
    for s in members:
        dist, frontier = {s: 0}, [s]
        while frontier:
            nxt = []
            for u in frontier:
                for v in members:
                    if adj[u, v] and v not in dist:
                        dist[v] = dist[u] + 1
                        nxt.append(v)
            frontier = nxt
        best = max(best, max(dist.values()))
    return best


def cbba_assign(V, R, cfg):
    from policies.cbba import cbba
    assign, runs = {}, []
    for members, P in _groups(V, R):
        keepers = [j for j in members if V["kappa"][j] > 0.5 and int(V["role"][j]) == RESCUE and V["target"][j] >= 0]
        e2 = all(V["ev2"][i] > 0.5 for i in P)
        agents = sorted(P) if e2 else sorted(set(P) | set(keepers))
        excl = {int(x) for j in keepers for x in V["bundle"][j] if x >= 0} if e2 else set()
        slots = {i: slots_of(V, i) for i in agents}
        pair, tau = {}, {}
        for i in agents:
            ids = [int(round(float(x))) for x in V["s_ids"][i]]
            for a, ja in enumerate(ids):
                if ja < 0:
                    continue
                tau[ja] = int(round(float(V["asg_tau"][i][a])))
                for b, jb in enumerate(ids):
                    if jb >= 0:
                        v = float(V["asg_pair"][i][a][b])
                        pair[(ja, jb)] = INF if v < 0 else v
        d0 = lambda i, j: float(slots[i][j][0]) if j in slots[i] else INF
        dpair = lambda j, k: pair.get((j, k), INF)
        deadline = lambda j: tau.get(j, -INF)
        fixed = {}
        for i in agents:
            cap = int(V["cap"][i])
            if i in keepers and i not in P:
                fixed[i] = [int(V["target"][i])][:cap]
                continue
            if V["ev2"][i] > 0.5:
                fixed[i] = []
                continue
            b = path_feasible(i, [int(x) for x in V["bundle"][i] if x >= 0 and int(x) in slots[i]], d0, dpair, deadline)
            nr = len(b) - 1 if cfg["n_reset"] == "all_but_first" else int(cfg["n_reset"])
            fixed[i] = b[:max(0, len(b) - nr)][:cap]
        held = {j for f in fixed.values() for j in f}
        cand = sorted(set().union(*[slots[i].keys() for i in agents]) - held - excl)
        max_rounds = max(1, int(math.ceil(float(cfg["max_rounds_factor"]) * len(cand) * max(1, diameter(V, members)))))
        paths, info = cbba(agents, fixed, {i: int(V["cap"][i]) for i in agents}, cand, d0, dpair, deadline, 0,
                           float(cfg["lambda"]), max_rounds)
        for i in P:
            if paths[i]:
                assign[i] = slots[i][paths[i][0]][2]
        runs.append((agents, paths, info))
    return assign, runs

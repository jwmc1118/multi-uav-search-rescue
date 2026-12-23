"""CBBA (Consensus-Based Bundle Algorithm) 구조 할당 — rescue cbba 조합 (policies/rescue_assign.py cbba_assign · env 의 번들 해제 /
그룹 합쳐짐 합의) 이 같은 함수를 쓴다 (참여 집합 · 고정 앞부분만 다름).

참고: Choi, Brunet, How (IEEE T-RO 2009) CBBA, Ponda et al. (ACC 2010) 시간 창 점수, Buckman et al. (CBBA-PR) 부분 재계획.

    cbba(agents, fixed, cap, cand, d0, dpair, deadline, t, lam, max_rounds, budget=None, ddep=None)
        agents      참여 UAV 번호 목록 (한 통신 그룹)
        fixed       {i: [생존자]} 재계획에서 유지하는 경로 앞부분 (입찰 대상 아님 — 실행 중인 첫 항목 등)
        cap         {i: L_i} 번들 최대 길이 (= 남은 용량, fixed 포함)
        cand        입찰 대상 생존자 목록 (fixed 에 든 생존자는 넣지 않는다)
        d0(i, j)    UAV i 의 현재 위치 -> 생존자 j BFS 거리 (도달 불가 inf, env sim._dist 와 같은 거리)
        dpair(j, k) 생존자 j -> k BFS 거리 (그룹 지도)
        deadline(j) 생존자 j 의 마감 τ_j,  t = 현재 시각,  lam = 시간 할인 λ
        budget      {i: e^i / drain} 남은 에너지로 갈 수 있는 칸 수 (None = 에너지 제약 없음)
        ddep(j)     생존자 j -> depot 귀환 거리 d_known (그룹 지도, 관측된 free 셀만 — budget 과 함께, 번들 끝 구간에만 씀)
        반환 (경로 {i: [생존자] (이동 순서, 첫 항목 = assigned_target)}, {"rounds", "cap_hit"})

경로 점수  S_i(p) = Σ_{j ∈ p} λ^(τ_ij(p) - t) 1[τ_ij(p) <= τ_j],  τ_ij = 현재 위치에서 p 순서대로 이동한 도착 시각 (1 칸 = 1 step).
           삽입 후 경로의 어느 생존자라도 마감을 넘기면 그 삽입은 불가 (그래서 남은 경로는 항상 모두 마감 안).
           에너지: 경로 이동 길이 L^i(p) (현재 위치 -> 경로 순서대로 BFS 거리 합) + d_known(마지막 생존자, depot) <= e^i / drain 이 아니면
           그 삽입도 불가 (한계 점수 0 — 입찰하지 않음).
           삽입 위치 = fixed 뒤의 모든 위치, 한계 점수 c_ij = max_pos S(p ⊕_pos j) - S(p).
1 단계     (번들 만들기) 경로 길이 < L_i 인 동안 이길 수 있는 (c_ij > y_j, 같으면 UAV 번호가 작은 쪽) 생존자 중 c_ij 최대
           (같으면 생존자 번호 작은 쪽) 를 최적 위치에 삽입. 번들 = 추가한 순서, 경로 = 이동 순서.
2 단계     (합의) 그룹 belief 공유 가정으로 단순화: 라운드마다 모든 UAV 가 같은 (y, z) 사본으로 동시에 1 단계를 하고, 생존자마다
           입찰값 최대 UAV 가 승자 (동률: 번호 작은 UAV). 진 UAV 는 그 생존자와 번들에서 그 뒤 항목을 모두 내려놓고, 함께 내려놓은
           항목 중 자기가 승자였던 것은 (y, z) 를 비운다.
반복       번들 변화가 없는 라운드가 나오면 끝 (rounds = 번들이 바뀐 라운드 수). 바뀐 라운드가 max_rounds 개인데 그다음 라운드도
           바뀌면 그 결과를 쓰고 멈춘다 (cap_hit). 합의 단계가 매 라운드 충돌을 풀므로 남는 충돌은 없지만, 있으면 번호 작은 UAV 에게.
"""
import math

EPS = 1e-12


def path_score(i, path, d0, dpair, deadline, t, lam, budget=None, ddep=None):
    """경로 점수 (모든 생존자가 마감 안이고 에너지 조건 L^i(p) + d(p_last, p_dep) <= budget_i 를 만족하면 Σ λ^(τ - t),
    아니면 None)."""
    s, now, prev = 0.0, float(t), None
    for j in path:
        now += d0(i, j) if prev is None else dpair(prev, j)
        if not math.isfinite(now) or now > deadline(j):
            return None
        s += lam ** (now - t)
        prev = j
    if budget is not None and prev is not None and (now - t) + ddep(prev) > budget[i]:
        return None
    return s


def best_insert(i, path, n_fixed, j, d0, dpair, deadline, t, lam, budget=None, ddep=None):
    """생존자 j 를 경로 (fixed 뒤) 에 넣을 때 최대 한계 점수와 위치 (불가능하면 (None, None))."""
    base = path_score(i, path, d0, dpair, deadline, t, lam, budget, ddep)
    if base is None:
        return None, None
    best, pos = None, None
    for k in range(n_fixed, len(path) + 1):
        s = path_score(i, path[:k] + [j] + path[k:], d0, dpair, deadline, t, lam, budget, ddep)
        if s is not None and (best is None or s - base > best + EPS):
            best, pos = s - base, k
    return best, pos


def cbba(agents, fixed, cap, cand, d0, dpair, deadline, t, lam=0.99, max_rounds=1, budget=None, ddep=None):
    agents = sorted(agents)
    path = {i: list(fixed.get(i, []))[:max(0, int(cap[i]))] for i in agents}
    n_fixed = {i: len(path[i]) for i in agents}
    bundle = {i: [] for i in agents}                          # 이번 합의에서 추가한 순서 (fixed 제외)
    bid = {i: {} for i in agents}                             # i 가 번들의 생존자에 낸 입찰값
    y, z = {}, {}                                             # 생존자 -> 이긴 입찰값 / 승자 (합의 결과 공유)
    cand = sorted(set(cand) - {j for i in agents for j in path[i]})
    rounds, cap_hit = 0, False
    while True:
        changed = False
        for i in agents:                                      # 1 단계 — 모두 지난 합의의 같은 (y, z) 로 (동시)
            while len(path[i]) < int(cap[i]):
                pick = None
                for j in cand:
                    if j in bundle[i]:
                        continue
                    c, pos = best_insert(i, path[i], n_fixed[i], j, d0, dpair, deadline, t, lam, budget, ddep)
                    if c is None or c <= EPS:
                        continue
                    yj, zj = y.get(j, 0.0), z.get(j)
                    if not (c > yj + EPS or (abs(c - yj) <= EPS and (zj is None or i < zj))):
                        continue
                    if pick is None or c > pick[0] + EPS:
                        pick = (c, j, pos)
                if pick is None:
                    break
                c, j, pos = pick
                path[i].insert(pos, j)
                bundle[i].append(j)
                bid[i][j] = c
                changed = True
        # 2 단계 — 생존자마다 승자 (입찰값 최대, 동률 번호 작은 UAV), 진 UAV 는 그 생존자와 번들에서 그 뒤 항목을 내려놓는다
        claims = {}
        for i in agents:
            for j in bundle[i]:
                claims.setdefault(j, []).append((bid[i][j], i))
        y, z = {}, {}
        for j, cs in claims.items():
            top = max(c for c, _ in cs)
            win = min(i for c, i in cs if abs(c - top) <= EPS)
            y[j], z[j] = top, win
        conflict = False
        for i in agents:
            lost = next((k for k, j in enumerate(bundle[i]) if z.get(j) != i), None)
            if lost is None:
                continue
            conflict = True
            drop = bundle[i][lost:]
            bundle[i] = bundle[i][:lost]
            for j in drop:
                path[i].remove(j)
                bid[i].pop(j, None)
                if z.get(j) == i:                             # 함께 내려놓은 항목 중 자기가 승자였던 것
                    y.pop(j, None)
                    z.pop(j, None)
        if not changed and not conflict:
            break
        if rounds >= max_rounds:                              # 상한 뒤에도 번들이 바뀜: 이 결과를 쓰고 멈춤
            cap_hit = True
            break
        rounds += 1
    owner = {}                                                # 남은 충돌 (있으면) = 번호 작은 UAV 에게
    for i in agents:
        for j in list(path[i][n_fixed[i]:]):
            if j in owner:
                path[i].remove(j)
            else:
                owner[j] = i
    return path, {"rounds": rounds, "cap_hit": cap_hit}

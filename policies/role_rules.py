"""계층 구조 env (env/role/simulation.py) 의 규칙 — utility / minpos 탐색 구성요소, 마스크 위반 대체, 모델 없는 env 단독 실행 (테스트 장면 ·
GUI 의 모델 없는 실행).

결정 순서는 env 가 policies/decision_order.py id_front (그룹 안 번호 오름차순) 로 정한다. 구조 할당 llf (LLF 매칭) · cbba 는
역할 단계 뒤 RESCUE 를 고른 UAV 끼리 한 번에 정하므로 여기가 아니라 policies/rescue_assign.py.

    rule_role    : 역할 대체 규칙 (모델 행동이 마스크 밖일 때 · 모델 없는 실행): 용량 0 -> RETURN, RESCUE 허용 -> RESCUE, 아니면 EXPLORE,
                   막히면 마스크 안의 다음 역할
    rule_rescue  : 생존자 대체 규칙 (rescue learn 의 마스크 위반 · 모델 없는 실행): 여유 시간 slack = τ - t - d 작은 순 -> 생존자 번호
    rule_explore : 탐색 1 단계 utility — 점수 (N_m / (n_m + 1)) / (d_im + 1)^α 최대 덩어리 (n_m = 그 덩어리를 맡은 그룹 UAV 수 =
                   재결정하지 않는 담당자 + 이번 이벤트 앞 차례). 동률: 큰 덩어리 -> 슬롯 번호 -> 거리
    rule_minpos  : 탐색 1 단계 MinPos (Bautin et al., ICIRA 2012) — rank_im = |{j ∈ 그룹의 EXPLORE UAV, j ≠ i : d_jm < d_im}|,
                   선택 = argmin_m (rank_im, d_im), 동률 슬롯 번호. 앞 차례의 선택은 순위에 영향 없음
    rule_explore_sub : 탐색 2 단계 — 덩어리 참여자 전원을 1:1 Hungarian (비용 = 구간까지 BFS 최소 거리, 합 최소, goal 우대 없음)
    RuleDecider  : 위 규칙 묶음 (모델 없는 env 단독 실행 — role / rescue / explore / explore_sub)
    RandomDecider: 마스크 안에서 균등 무작위 (비교 / 디버깅)

decider 인터페이스: role(sim, i, mask) / rescue(sim, i, mask) / explore(sim, i, mask) / explore_sub(sim, i, mask) -> 슬롯 인덱스.
RoleSimulation.step(decider) 는 learn 인 구성요소에만 decider 를 쓰고 (role learn 이면 role 도), utility / minpos / llf / cbba 구성요소와
규칙 role (role llf / cbba — 용량 0 = RETURN, 나머지는 할당 결과) 은 env 규칙.
"""
import numpy as np

from env.core.modes import Mode
from env.core.targets import deadline as _deadline


def rule_role(sim, i, mask):
    """용량 0 -> RETURN, RESCUE 허용 -> RESCUE, 아니면 EXPLORE, 막히면 마스크 안의 다음 역할."""
    a = sim.agents[i]
    if a.capacity == 0 and mask[Mode.RETURN.value]:
        return Mode.RETURN.value
    for m in (Mode.RESCUE, Mode.EXPLORE, Mode.RETURN):
        if mask[m.value]:
            return m.value
    return int(np.flatnonzero(mask)[0])


def rule_rescue(sim, i, mask):
    """마스크 안에서 여유 시간 slack_i(u) = τ_u - t - d_iu (d = BFS 거리, 한 대 LLF 매칭과 같은 순서) 작은 순 -> 생존자 번호."""
    best = None
    for s, ti in enumerate(sim.victim_slots[i]):
        if not mask[s]:
            continue
        key = (_deadline(sim.targets[ti]) - sim.time - sim._dist(i, sim.targets[ti].pos), ti)
        if best is None or key < best[0]:
            best = (key, s)
    return best[1]


def rule_explore(sim, i, mask):
    """utility 1 단계: 점수 (N_m / (n_m + 1)) / (d_im + 1)^α 최대 덩어리 (같으면 큰 덩어리 -> 슬롯 번호 -> 거리). α =
    explore.order_dist_alpha, N_m = 덩어리 셀 수 (추정 담당 셀 제외), n_m = 그룹의 다른 UAV 중 지금 그 덩어리를 맡은 수 (재결정하지 않는 기존 배정자 +
    이번 이벤트 앞 차례 — 이번 1 단계를 기다리는 UAV 는 아직 덩어리가 없다), d = BFS 칸 수 (blob_dist, 도달 불가 덩어리는 맨 뒤)."""
    alpha = float(getattr(sim, "explore_cfg", {}).get("order_dist_alpha", 1.0))
    group = sim.groups[sim.comp[i]]
    best = None
    for k, cl in enumerate(sim.clusters_of(i)):
        if k >= len(mask) or not mask[k]:
            continue
        d = sim.blob_dist(i, cl)
        size = len(sim._blob_cells_for_split(sim.comp[i], cl))           # N_m = 추정 담당 셀을 뺀 셀 수
        n = sum(1 for j in group if j != i and sim.agents[j].mode is Mode.EXPLORE and sim.agents[j].blob == cl.id)
        score = -1.0 if d is None else (size / (n + 1)) / (d + 1) ** alpha
        key = (-score, -size, k, 10 ** 9 if d is None else d)
        if best is None or key < best[0]:
            best = (key, k)
    return best[1]


def rule_minpos(sim, i, mask):
    """MinPos 1 단계: 덩어리 m 마다 rank_im = 같은 그룹에서 지금 EXPLORE 인 다른 UAV (이번에 재결정하지 않는 UAV 포함, 현재 위치 기준,
    메모리 노드 제외) 중 d_jm < d_im 인 수, argmin_m (rank_im, d_im), 동률 슬롯 번호. d = 덩어리의 가장 가까운 셀까지 BFS
    (blob_dist — U–F 간선과 같은 셀 · 같은 거리장, 도달 불가 = ∞)."""
    group = sim.groups[sim.comp[i]]
    others = [j for j in group if j != i and sim.agents[j].alive and sim.agents[j].mode is Mode.EXPLORE]
    inf = float("inf")
    best = None
    for k, cl in enumerate(sim.clusters_of(i)):
        if k >= len(mask) or not mask[k]:
            continue
        di = sim.blob_dist(i, cl)
        di = inf if di is None else di
        rank = 0
        for j in others:
            dj = sim.blob_dist(j, cl)
            rank += int(dj is not None and dj < di)
        key = (rank, di, k)
        if best is None or key < best[0]:
            best = (key, k)
    return best[1]


def seg_distance(sim, i, cells):
    """UAV i 에서 구간 셀까지 BFS 최소 거리 (UAV 지도 BFS, 도달 불가 None)."""
    f = sim.fields[i]
    reach = [int(f[c]) for c in cells if f[c] >= 0]
    return min(reach) if reach else None


def distance_hungarian(sim, members, segs, avail=None):
    """2 단계: 거리 합 최소 1:1 배정. 비용 = UAV i 에서 구간 S 셀까지 BFS 최소 거리 d_iS (seg_distance, goal 우대 없음),
    도달 불가 구간은 1e6. 구간보다 참여자가 많으면 남은 참여자끼리 전체 구간에서 한 번 더. 반환 {UAV: 구간 index}."""
    from scipy.optimize import linear_sum_assignment
    out, todo = {}, list(members)
    choices = list(range(len(segs))) if avail is None else list(avail)
    while todo:
        if not choices:
            choices = list(range(len(segs)))
        C = np.zeros((len(todo), len(choices)))
        for r, i in enumerate(todo):
            for c, s in enumerate(choices):
                d = seg_distance(sim, i, segs[s][0])
                C[r, c] = float(d) if d is not None else 1e6
        rows, cols = linear_sum_assignment(C)
        for r, c in zip(rows, cols):
            out[todo[r]] = int(choices[c])
        todo = [i for i in todo if i not in out]
        choices = list(range(len(segs)))
    return out


def rule_explore_sub(sim, i, mask):
    """2 단계 규칙. env 의 2 단계 (RoleSimulation._stage2_all) 가 sim._stage2_ctx = {members, segs, avail} 를 채운 뒤
    참여자 차례마다 호출한다 — 첫 호출에서 참여자 전원을 distance_hungarian (거리 합 최소) 으로 한 번 배정하고, 이후 그 배정을 돌려준다
    (순서와 무관). 배정 구간이 마스크되면 (구간보다 참여자가 많음) 가장 가까운 구간."""
    ctx = getattr(sim, "_stage2_ctx", None)
    if ctx is not None and i in ctx["members"]:
        if ctx["assign"] is None:
            ctx["assign"] = distance_hungarian(sim, ctx["members"], ctx["segs"], ctx.get("avail"))
        s = ctx["assign"].get(i)
        if s is not None and s < len(mask) and mask[s]:
            return s
        segs = ctx["segs"]
        best = None
        for s in np.flatnonzero(mask):
            if s >= len(segs):
                continue
            arr = np.asarray(segs[s][0])
            fd = sim.fields[i][arr[:, 0], arr[:, 1]]
            fd = fd[fd >= 0]
            d = int(fd.min()) if len(fd) else 10 ** 9
            if best is None or (d, s) < best:
                best = (d, int(s))
        if best is not None:
            return best[1]
    return int(np.flatnonzero(mask)[0])


class RuleDecider:
    """모델 없는 env 단독 실행용 규칙 묶음 (role: rule_role, rescue: rule_rescue, explore: rule_explore, 2 단계: 거리 Hungarian)."""

    def role(self, sim, i, mask):
        return rule_role(sim, i, mask)

    def rescue(self, sim, i, mask):
        return rule_rescue(sim, i, mask)

    def explore(self, sim, i, mask):
        return rule_explore(sim, i, mask)

    def explore_sub(self, sim, i, mask):
        return rule_explore_sub(sim, i, mask)


class RandomDecider:
    """마스크 안에서 균등 무작위 (디버깅 / 비교용)."""

    def __init__(self, seed=None):
        self.rng = np.random.RandomState(seed)

    def _pick(self, mask):
        return int(self.rng.choice(np.flatnonzero(mask)))

    def role(self, sim, i, mask):
        return self._pick(mask)

    def rescue(self, sim, i, mask):
        return self._pick(mask)

    def explore(self, sim, i, mask):
        return self._pick(mask)

    def explore_sub(self, sim, i, mask):
        return self._pick(mask)

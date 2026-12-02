"""결정 시간 단계별 측정 (항상 켜짐, time.perf_counter 만) — 재결정 이벤트 1 회의 결정 처리를 겹치지 않는 단계로 나눈다.

창 (window) 안에서만 잰다 — 창 밖에서 부르는 구간 (평가 기록 · GUI 등) 은 아무것도 하지 않는다:
    prep    직전 step 끝 (reset 이면 reset) 의 다음 결정 준비: belief 병합 -> BFS 장 · 통신 그룹 · 생존자 슬롯 -> 덩어리 ·
            구간 rebalance -> 재결정 원인 -> 결정 대상 (env/role/simulation.py _step_role / reset)
    act     모델의 행동 계산 (eval_common/light_policy.py LightPolicy.act — 관측 + 모델 forward)
    decide  env 결정 (_decide — 역할 · 구조 할당 · 탐색 1 · 2 단계)
구간은 배타 시간 (안쪽 구간 시간은 바깥 구간에서 뺀다), 창 안에서 어느 구간에도 들지 않은 시간은 창의 기본 단계로 간다.
skip 구간 (시뮬레이션 자체 — 구조 · 재보충 · 만료 처리, 보상 재료 — 할당 충돌 · 목표 전환, 통계 · 로그) 은 어느 단계에도 넣지
않는다. 그래서 단계 합 = 창 시간 합 - skip 시간 (test: tests/role/test_stage_timer.py).

단계 (STAGES, 이벤트 1 회의 ms):
    belief    센싱 · 통신 belief 병합 (knowledge / beliefs update), 통신 그룹, 재결정 원인 · 결정 대상
    dist      BFS 거리: UAV · depot BFS 장 (bfs_field), 그룹 지도 BFS (bfs_from — 생존자 · 덩어리 · 생존자끼리), 할당 가능 생존자
              슬롯 (여유 시간 · 거리 순), 구조 할당 입력 (assign_view)
    frontier  frontier DBSCAN, 덩어리 추적 (ghost · 이어 붙임), 덩어리 슬롯
    obs_gnn   GNN 관측 전용 (rl_observation 의 나머지 — 노드 · 간선 특징, 메모리 노드, 패딩, 마스크 · 모델 입력 텐서 · 모델 안의
              그래프 구성 (kNN · 간선 특징, models/role/net.py build) · 메모리 기록 갱신). 모델 없는 조합은 0
    infer     네트워크 forward (GNN · decoder, learn 조합만) + 모델 출력 적용 (role learn 이면 env 의 역할 단계)
    assign    LLF / CBBA 구조 할당 (+ 규칙 role 이면 역할 단계 — 할당기가 역할까지)
    explore   탐색 1 단계 (utility / minpos / 학습 출력 적용) + 2 단계 (구간 분할 k-medoids + Hungarian) + 매 step 구간 rebalance
"""
import time

STAGES = ("belief", "dist", "frontier", "obs_gnn", "infer", "assign", "explore")
_now = time.perf_counter


class _Null:
    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_NULL = _Null()


class _Sec:
    __slots__ = ("tm", "name", "t0", "child", "outer")

    def __init__(self, tm, name, outer):
        self.tm, self.name, self.outer = tm, name, outer

    def __enter__(self):
        self.child = 0.0
        self.tm.stack.append(self)
        self.t0 = _now()
        return self

    def __exit__(self, *exc):
        dt = _now() - self.t0
        tm = self.tm
        tm.stack.pop()
        own = dt - self.child
        if self.name == "skip":
            tm.skip += own
        else:
            tm.acc[self.name] += own
        if self.outer:
            tm.window += dt
        if tm.stack:
            tm.stack[-1].child += dt
        return False


class StageTimer:
    """acc = 단계별 누적 (cut 으로 꺼내고 비움), window = 창 시간 합, skip = skip 구간 합."""
    __slots__ = ("acc", "stack", "window", "skip")

    def __init__(self):
        self.stack = []
        self.cut()

    def cut(self):
        """지금까지의 단계 누적 {단계: 초} (+ "_window", "_skip") 을 꺼내고 비운다."""
        out = getattr(self, "acc", None)
        if out is not None:
            out = dict(out, _window=self.window, _skip=self.skip)
        self.acc = dict.fromkeys(STAGES, 0.0)
        self.window = self.skip = 0.0
        return out

    def window_(self, stage):
        """창 — 기본 단계 stage (창 안에서 다른 구간에 들지 않은 시간). 창 안에서 다시 열면 보통 구간."""
        return _Sec(self, stage, not self.stack)

    def section(self, stage):
        """구간 (창 밖이면 아무것도 안 함)."""
        return _Sec(self, stage, False) if self.stack else _NULL

    @property
    def armed(self):
        return bool(self.stack)


def timed(stage):
    """메서드 데코레이터: self.tm (StageTimer) 의 stage 구간 (창 밖이면 그냥 실행)."""
    def deco(fn):
        def w(self, *a, **k):
            if not self.tm.stack:
                return fn(self, *a, **k)
            with _Sec(self.tm, stage, False):
                return fn(self, *a, **k)
        w.__name__, w.__qualname__, w.__doc__, w.__wrapped__ = fn.__name__, fn.__qualname__, fn.__doc__, fn
        return w
    return deco


def add(a, b):
    """단계 dict 두 개 (cut 결과) 의 합."""
    return {k: a.get(k, 0.0) + b.get(k, 0.0) for k in set(a) | set(b)}

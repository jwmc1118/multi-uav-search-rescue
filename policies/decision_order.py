"""결정 순서 — 한 이벤트 안에서 그룹마다 '다음에 결정할 UAV' 를 정한다 (env / 학습 모델 공통).

두 함수 모두 torch 텐서 (B, N, ...) 를 받아 그룹마다 맨 앞 UAV 하나를 고른다. 학습 모델 (models/role/net.py) 은 한 대가 결정할
때마다 실제 선택을 반영해 다시 부르고, env (env/role/simulation.py _decide) 도 같은 함수를 부른다.

id_front            그룹마다 남은 UAV 중 번호가 가장 작은 UAV — 역할 단계 · 탐색 1 단계의 순서 (모든 조합).
seg_front (B-5)     탐색 2 단계: 덩어리마다 참여자 P, 남은 구간을 크기 내림차순 -> 구간 번호, 그 구간에 가장 가까운 참여자 (거리, 번호).
"""
import torch

INF = float("inf")


def _filter(C, key):
    """C (bool) 중 key 최소인 것만 남김 (마지막 축들 전체에서). key 는 C 로 broadcast."""
    k = torch.where(C, key.expand_as(C).float(), torch.full_like(C, INF, dtype=torch.float32))
    m = k.flatten(2).min(-1).values
    return C & (k == m.view(*m.shape, *([1] * (C.dim() - 2))))


def _lexmin(C, keys):
    for key in keys:
        C = _filter(C, key)
    return C


def _per_group(C, group, rem):
    """C [b,i,j,...] (i = 그룹 기준 UAV) -> sel (B,N): 그 그룹에서 고른 j, 고른 위치 C 의 j 행 (B,N,...)."""
    pick = C.flatten(3).any(-1) if C.dim() > 3 else C                 # [b,i,j]
    sel = (pick & group).any(1) & rem
    row = (C & group.view(*group.shape, *([1] * (C.dim() - 3)))).any(1)   # [b,j,...]
    return sel, row


def seg_front(same, rem, avail, d, size):
    """같은 덩어리 참여자 그룹 same (B,N,N), 남은 참여자 rem, 고를 수 있는 구간 avail (B,N,M) (참여자마다 같은 덩어리 기준),
    d / size (B,N,M). 반환 (sel, claim 구간)."""
    B, N, M = d.shape
    dev = d.device
    idx = torch.arange(N, device=dev, dtype=torch.float32)
    ss = torch.arange(M, device=dev, dtype=torch.float32)
    C = same[:, :, :, None] & (rem[:, :, None] & avail)[:, None, :, :]                  # [b,i,j,s]
    C = _lexmin(C, [-size[:, :, None, :], ss.view(1, 1, 1, M), d[:, None], idx.view(1, 1, N, 1)])
    sel, row = _per_group(C, same, rem)
    claim = torch.where(sel, row.float().argmax(-1), torch.full((B, N), -1, device=dev, dtype=torch.long))
    return sel, claim


def id_front(group, rem):
    """그룹마다 남은 UAV (rem) 중 번호가 가장 작은 UAV -> sel (B,N) bool."""
    B, N = rem.shape
    idx = torch.arange(N, device=rem.device, dtype=torch.float32)
    C = group & rem[:, None, :]                                                          # [b,i,j]
    C = _lexmin(C, [idx.view(1, 1, N)])
    return (C & group).any(1) & rem

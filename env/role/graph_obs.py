"""이종 그래프 관측 사양 — env (env/role/simulation.py rl_observation) 이 재료를 만들고 모델 (models/role/net.py) 이
결정 UAV 마다 그래프로 조립한다. 세 네트워크 (역할 선택 / rescue / explore) 가 같은 노드 · 관계 구성의 그래프를 각자 encoder · GNN 으로 계산.

정보 구조 (belief): UAV i 는 자기 n-hop 통신 그룹의 병합된 지식으로 그래프를 만들고 GNN 은 그 위에서 로컬로 계산한다
(GNN 층 = 통신 라운드가 아님). 그룹이 모르는 생존자는 그래프에 없다. 그룹 밖 UAV 는 그래프에 없다.
노드 특징의 좌표는 절대 정규화 (x / X, y / Y) (frame.normalized), 상대 위치는 간선 특징에만 넣는다.
BFS 거리는 모두 BFS / d_max (도달 불가 1). 같은 이벤트의 순차 결정 중 앞 차례 결정 (역할, 목표, κ) 은 모델이 결정마다 반영한다.
depot 은 노드가 아니다 (U 노드의 depot BFS 특징 · σ 의 depot 경유 ETA 로만 들어간다).

노드 (종류별 특징)
    U (UAV)   x, y, c / c_max, 역할 one-hot (3), 목표 위치 (x_g, y_g) (goal_point = 실제 이동 목표, 아래 "목표 지점"), depot 까지 BFS,
              확정 κ (UAV i 가 결정하는 그래프에서, role · rescue · explore 그래프 공통 — 그룹 안 번호 순):
                1 = 이번 이벤트에서 재결정하지 않음 (env 관측 team_kappa) 또는 i 보다 먼저 결정을 끝냄 (rescue learn 은 역할 + 생존자 /
                1 단계 덩어리까지, rescue llf / cbba 는 역할만 — RESCUE 는 목표 없음)
                i 자신은 0                                                                                    = 10
              U 노드 = i 의 현재 통신 그룹 멤버 (n-hop 연결 성분)
    S (생존자, s_max)  x, y, 골든타임 경과 비율 min(t / τ, 1), claim = 1 if κ = 1 인 그룹 팀원 (결정 UAV 자신 제외) 의 목표
              생존자 else 0 (모델이 순차 디코딩 중 차례마다 계산 — 앞 차례가 고른 생존자 반영)                               = 4
    F (frontier 덩어리, k_max)  r(C_m) 의 x, y (덩어리 대표 셀 = 추정 담당 셀을 뺀 셀의 측지 medoid, 관측 k_rep),
              size_feat(추정 담당 셀을 뺀 셀 수) (C_ref = H + W), claim_frac = (κ = 1 인 팀원 (자신 제외) 중 이 덩어리에 배정된 수)
              / (그룹 UAV 수)                                                                                            = 4
              관측 k_pos (덩어리에서 결정 UAV i 기준 가장 가까운 셀 c* = argmin_{c ∈ 도달 가능 셀} BFS(i → c), U–F 거리와 같은 장,
              동률이면 셀 인덱스가 작은 쪽, 도달 가능 셀이 없으면 r(C_m)) 은 노드 특징이 아니라 1 단계를 고른 UAV 의 목표 좌표에만 쓴다
그룹 context (노드 아님, 결정하는 UAV i 의 그룹 belief): c_i = [ρ_i, η_i, ν_i, ω_i, t / T_max]                      = 5
    ρ 미발견 비율 (N_T - |D_i|) / N_T (D_i = i 의 지도에 들어온 생존자 ∪ 구조됨을 아는 생존자 — 미발견 상태로 만료된 생존자도 칸을
    보면 셈, 전역 발견은 보지 않음), η 미관측 비율 1 - (|K_i^free| + |K_i^obs|) / (N_r · N_c) (그룹 지식이 관측한 free · 장애물 셀
    / 맵 전체 셀 수), ν 발견 · 미구조 비율 |N_i^s| / N_T, ω 그룹 연결도 ω^g = (|U_i| - 1) / (|U| - 1) (env 관측 team_omega 의 i 값),
    t / T_max 에피소드 경과 비율 (t = 결정 시점 step, T_max = max_episode_len, [0, 1] clip) — 같은 그룹이면 같은 값
    — 역할 / 할당 decoder 입력
간선 (엣지 텐서 E[a, b] 는 a 행 · b 열, 상대 위치 = pos_b - pos_a — 받는 노드 기준 보내는 노드의 위치)
    U–U  Δx, Δy                                                                                               = 2
    U–S  BFS(l, s), 골든타임 여유 σ = (τ - t - ETA) / τ ∈ [-1, 1] (ETA = BFS(l, s), 용량 0 이면 BFS(l, depot) + BFS(depot, s),
         v = 1 칸 / step), s 가 l 의 현재 목표                                                                         = 3
    U–F  덩어리의 가장 가까운 셀까지 BFS, l 이 지금 배정된 덩어리                                                   = 2
    아래 kNN 간선 3 종은 knn_edges true 일 때만 (model gnn.knn_edges = env_config.knn_edges, 기본 false — false 면 env 가 ss_dist ·
    kk_dist · sf_dist 를 계산하지 않고 1 로 채우며 (관측 키 · shape 는 그대로) 모델은 이 간선 · 관계를 만들지 않는다)
    S–S  kNN (knn_k, k 번째와 동률 포함) Δx, Δy, BFS                                                                = 3
    F–F  kNN Δx, Δy (두 덩어리의 r(C) 차이), 가장 가까운 셀끼리 BFS (ghost 제외)                                                  = 3
    S–F  생존자마다 가장 가까운 덩어리 kNN (같은 규칙) [r(C_m) - p_k^s (2), 생존자에서 덩어리의 가장 가까운 셀 (ghost 제외) 까지 BFS]  = 3
네트워크 (models/role/net.py) — 세 네트워크 모두 노드 U · S · F, 관계 S→U, U→S, F→U, U→F, U→U (knn_edges true 면 + S→S, F→F,
S→F, F→S) (gnn.edge_update true 면 U–S, U–F 간선 층마다 갱신, 기본 false), 파라미터는 네트워크마다 따로
    역할 선택   logits = ξ_dec(h_i ‖ ξ_ctx(c_i) ‖ s^S_i ‖ s^F_i) -> 3 (s^S · s^F = 후보 S · F 의 multi-head attention 요약, 후보 없으면 0)
    rescue      후보 = S pointer attention (key 에 U–S 간선 — edge_update false 면 encoder 임베딩)
    explore     후보 = F pointer attention (key 에 U–F 간선). 1 단계만 — 2 단계 구간 배정은 env 의 거리 Hungarian
대표 셀 (측지 medoid, env/role/clusters.py geodesic_medoid): r(S) = argmin_{p∈S} Σ_{p'∈S} d_S(p, p') (d_S = S 의 셀만 지나는 8-연결
BFS, 동률이면 셀 인덱스가 작은 쪽). 덩어리의 r(C_m) 은 추정 담당 셀을 뺀 셀 기준 (관측 k_rep).
목표 지점 g_l: RESCUE = 목표 생존자, RETURN = depot, EXPLORE = 지금 따라가는 이동 목표 셀 (latch 된 goal 셀 — 수색 영역에서
가장 가까운 셀), 없으면 고른 덩어리에서 l 기준 가장 가까운 셀 (k_pos 와 같은 규칙), 그것도 없으면 현재 위치
(env/role/simulation.py goal_point). (순차 디코딩 중 이번 이벤트에 1 단계를 고른 UAV 는 고른 덩어리의 k_pos (자기 관측 =
자기 기준 가장 가까운 셀), rescue cbba / llf 에서 RESCUE 를 고른 UAV 는 생존자가 아직 없으므로 "목표 없음" = 현재 위치 · 목표
생존자 -1 — claim 에도 들어가지 않는다).
S 노드 순서 (UAV 마다): i 의 할당 가능 후보 (아직 아무도 맡지 않음 · 시간 안에 닿음, 여유 시간 τ - t - d 작은 순 -> BFS 거리 -> 번호) 먼저 -> 나머지 아는 생존자
(그룹이 맡음 / i 는 못 닿음, BFS 순), 최대 s_max. 할당 행동 = S 인덱스 (0 .. s_max - 1) 또는 s_max + F 인덱스.
"""
import math

FS, FF, FC = 4, 4, 5
KNN_EDGES_DEFAULT = False        # S–S / F–F / S–F kNN 간선 (model gnn.knn_edges = env_config.knn_edges 기본값)
EUU, EUS, EUF, ESS, EFF, ESF = 2, 3, 2, 3, 3, 3


def size_feat(n, c_ref):
    """덩어리 / 구간 / frontier 셀 수 특징 = min(1, log(1 + n) / log(1 + C_ref)) — GNN F 노드 · critic largest_cluster_size
    공통 (작은 덩어리 차이는 살리고 큰 덩어리는 완만하게). C_ref = explore.size_ref (null 이면 H + W = rows + cols,
    env/role/simulation.py size_ref)."""
    return min(1.0, math.log1p(max(0.0, float(n))) / math.log1p(float(c_ref)))


# 특징 이름 (tests/role/print_obs_spec.py 와 모델 build 순서가 같다)
U_FEATURES = ("x", "y", "cap", "role_explore", "role_rescue", "role_return", "goal_x", "goal_y", "depot_bfs", "kappa")
FU = len(U_FEATURES)                         # U 노드 입력 차원 10

S_FEATURES = ("x", "y", "elapsed", "claim")
F_FEATURES = ("x_med", "y_med", "size", "claim_frac")
CONTEXT_FEATURES = ("rho_undiscovered", "eta_unobserved", "nu_found_unrescued", "omega_group", "time_elapsed")
EDGE_FEATURES = {"UU": ("dx", "dy"), "US": ("bfs", "sigma", "is_target"),
                 "UF": ("bfs", "assigned"), "SS": ("dx", "dy", "bfs"), "FF": ("dx", "dy", "bfs"),
                 "SF": ("dx", "dy", "bfs")}
EDGE_DIMS = {k: len(v) for k, v in EDGE_FEATURES.items()}
assert (FU, len(S_FEATURES), len(F_FEATURES), len(CONTEXT_FEATURES)) == (10, FS, FF, FC)
assert tuple(EDGE_DIMS[k] for k in ("UU", "US", "UF", "SS", "FF", "SF")) == (EUU, EUS, EUF, ESS, EFF, ESF)

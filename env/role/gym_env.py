"""RoleEnv — RoleSimulation 을 감싸는 gym.Env (학습용, 관측 / 행동 공간 고정).

행동  dict(role=(N,) ∈ {0 EXPLORE, 1 RESCUE, 2 RETURN}, task=(N,) ∈ [0, S + K) (task (하위 할당): S 노드 생존자 0 .. S - 1 /
           F 노드 덩어리 S .. S + K - 1, S = s_max, K = k_max)) — 2 단계 (같은 덩어리 안 구간 배정) 는 env 가 항상 거리 Hungarian.
      이번 step 결정이 필요 없는 UAV (role_needed = 0) 의 값과, 고른 역할과 무관한 항목은 무시된다.
      순차 디코딩 (그룹 안 번호 순 — 앞 차례 선택 -> 뒤 UAV 그래프 갱신 · 마스크) 은 모델이 하고 env 는 같은 순서로 재현한다.
      rescue llf / cbba 면 task 는 쓰지 않는다 (구조 할당 · 탐색은 env — policies/rescue_assign.py, policies/role_rules.py).
보상  스칼라 reward 는 로깅용 합. 네트워크별 보상 (reward_role / reward_rescue / reward_explore) 은 info 의 (N,) 배열.

관측 — 이종 그래프 재료 (사양 env/role/graph_obs.py, 모델이 결정 UAV 의 그룹 그래프로 조립), 명세는 tests/role/print_obs_spec.py
UAV 별 (agents 튜플, 좌표는 절대 정규화 (x / W, y / H), BFS 거리는 / d_max (도달 불가 1))
    local (S, S, C_l) / role_self (8) / role_group (12)   critic 입력
    role_mask (3) / role_needed (1)
    S: s_ids (S,) 생존자 번호 (패딩 -1) / s_pos (S, 2) / s_elapsed (S,) min(t / τ, 1) / s_tau (S,) (τ - t) / T /
       s_held (S,) 그룹의 다른 UAV 가 맡음 / rescue_mask (S,) 할당 가능 후보 / us_d (N, S) BFS(l, s) /
       us_sigma (N, S) (τ - t - ETA) / τ (ETA = BFS, 용량 0 또는 ε = 0 이면 depot 경유 d_kn(l) + BFS(depot, s)) / ss_dist (S, S) (S–S kNN 간선 거리 —
       ss_dist · sf_dist 는 env_config.knn_relations 에서 끈 관계면 계산하지 않고 1)
    구조 할당 입력 (정수 원값, GNN 입력 아님 · 모델은 쓰지 않음 — env 할당 입력 assign_view 와 같은 값): asg_d (S,) 자기 -> S 노드 BFS (-1 도달 불가) /
       asg_tau (S,) τ - t / asg_pair (S, S) S 노드끼리 BFS (그룹 지도, rescue cbba 만 — 아니면 -1) / asg_dep (S,) S -> depot d_kn
       (관측된 free 셀만, CBBA 에너지 제약, -1 도달 불가)
    F: k_pos (K, 2) 결정 UAV 에게 가장 가까운 덩어리 셀 (추정 담당 셀 제외, 도달 가능 셀 없으면 대표 셀 r(C_k)) /
       k_rep (K, 2) 대표 셀 r(C_k) (추정 담당 셀을 뺀 셀의 측지 medoid — 1 단계만 고른 UAV 의 목표 좌표) /
       k_size (K,) size_feat (추정 담당 셀을 뺀 셀 수) / uk_d (N, K) /
       explore_mask (K,) / explore_cur (1,) 지금 영역 슬롯 / explore_kcap (K,) /
       sf_dist (S, K) 생존자 -> 덩어리의 가장 가까운 셀 BFS
팀
    team_ctx (N, 8) [role one-hot, goal 셀 x, y, 결정 대상, 위치 x, y] / team_cap (N,) / team_comm (N,) R_c /
    team_target (N,) 목표 생존자 (-1) / team_slot (N,) 영역 슬롯 (-1) / team_gpos (N, 2) 목표 지점 g_l / team_has_goal (N,) /
    team_depot_d (N,) d_kn (관측된 free 셀만 지나는 depot BFS) / d_max / team_energy (N,) e / B / team_backlog (N,) c_bl (그룹 context) /
    team_demand (N,) c_dem = N_T / (N_T + |U| q_max) (그룹 context, 에피소드 상수 · 모든 UAV 같은 값) /
    team_budget (N,) e / drain (CBBA 에너지 제약) / uu_d (N, N) UAV a 의 BFS 장에서 b 위치 / d_max (U–U 간선) / team_rho (N,) 미발견 비율 / team_eta (N,) 미관측 비율 (그룹 지식이 관측하지 않은 셀 / 맵 전체 셀) / team_nu (N,) 발견 · 미구조 비율 / team_time (N,) 에피소드 경과 비율 t / T_max (그룹 context) /
    team_omega (N,) 그룹 연결도 ω^g = (|U_i| - 1) / (|U| - 1) (그룹 context) / team_kappa (N,) 재결정 안 함 (κ 시작값) /
    team_avail (N,) |A_g| (rescue llf / cbba RESCUE 마스크) / team_capn (N,) 남은 용량 (정수) / team_bundle (N, S) CBBA 번들
    (생존자 번호, -1 채움) / team_ev2 (N,) 재결정 원인에 이벤트 "2" (구조 완료) /
    depot_pos (2,) / geo (3,) [W, H, d_max] / adj (N, N) 현재 통신 링크 / group (N, N) / reach (N, N) /
    time (1,) / state (gh, gw, 6) (+ 목표 지점 채널) / critic_tasks (T, 9) / critic_task_present (T,) / critic_team (N, 12) /
    critic_global (7,) (+ 팀 평균 에너지, c_dem) / critic_task_global (5,) [|S \ F| / (N_T - |E \ F|), |F \ (R ∪ E)| / N_T, t / T_max,
    팀 평균 e / B, c_dem]
    ([0, 1] 로 자름, task critic 전용 —
    전역 실제 값, actor 는 읽지 않음)
"""
import numpy as np
import gym
from gym import spaces

from env.role.simulation import RoleSimulation, N_ROLES, ROLE_SELF_DIM, ROLE_GROUP_DIM, TASK_GLOBAL_DIM, TEAM_CTX_DIM, STATE_CHANNELS


class RoleEnv(gym.Env):
    def __init__(self, config=None):
        self.sim = RoleSimulation(config or {})
        sim = self.sim
        n, S, K, M = sim.n_agents, sim.s_max, sim.k_max, sim.n_sub_max
        T = sim.max_targets
        s = sim.cfg["state_size"]
        C_l = len(sim.local_ch_idx)
        big = float(sim.rows * sim.cols)
        box = lambda lo, hi, shape: spaces.Box(lo, hi, shape, np.float32)
        agent_space = spaces.Dict({
            "local": box(0.0, 1.0, (s, s, C_l)),
            "role_self": box(-1.0, 1.0, (ROLE_SELF_DIM,)),
            "role_group": box(0.0, 1.0, (ROLE_GROUP_DIM,)),
            "role_mask": box(0.0, 1.0, (N_ROLES,)),
            "role_needed": box(0.0, 1.0, (1,)),
            "s_ids": box(-1.0, np.inf, (S,)),
            "s_pos": box(-1.0, 1.0, (S, 2)),
            "s_tau": box(-1.0, 1.0, (S,)),
            "s_held": box(0.0, 1.0, (S,)),
            "s_elapsed": box(0.0, 1.0, (S,)),
            "rescue_mask": box(0.0, 1.0, (S,)),
            "us_d": box(0.0, 1.0, (n, S)),
            "us_sigma": box(-1.0, 1.0, (n, S)),
            "ss_dist": box(0.0, 1.0, (S, S)),
            "asg_d": box(-1.0, np.inf, (S,)),
            "asg_tau": box(-np.inf, np.inf, (S,)),
            "asg_pair": box(-1.0, np.inf, (S, S)),
            "k_pos": box(-1.0, 1.0, (K, 2)),
            "k_rep": box(-1.0, 1.0, (K, 2)),
            "k_size": box(0.0, 1.0, (K,)),
            "uk_d": box(0.0, 1.0, (n, K)),
            "explore_mask": box(0.0, 1.0, (K,)),
            "explore_cur": box(-1.0, float(K), (1,)),
            "explore_kcap": box(0.0, float(M), (K,)),
            "sf_dist": box(0.0, 1.0, (S, K)),
            "asg_dep": box(-1.0, np.inf, (S,)),
        })
        self.observation_space = spaces.Dict({
            "agents": spaces.Tuple(tuple(agent_space for _ in range(n))),
            "team_ctx": box(-1.0, 1.0, (n, TEAM_CTX_DIM)),
            "team_cap": box(0.0, 1.0, (n,)),
            "team_comm": box(0.0, big, (n,)),
            "team_target": box(-1.0, np.inf, (n,)),
            "team_slot": box(-1.0, float(K), (n,)),
            "team_gpos": box(-1.0, 1.0, (n, 2)),
            "team_has_goal": box(0.0, 1.0, (n,)),
            "team_depot_d": box(0.0, 1.0, (n,)),
            "team_energy": box(0.0, 1.0, (n,)),
            "team_backlog": box(0.0, 1.0, (n,)),
            "team_demand": box(0.0, 1.0, (n,)),
            "team_budget": box(0.0, np.inf, (n,)),
            "uu_d": box(0.0, 1.0, (n, n)),
            "team_omega": box(0.0, 1.0, (n,)),
            "team_kappa": box(0.0, 1.0, (n,)),
            "team_avail": box(0.0, np.inf, (n,)),
            "team_capn": box(0.0, np.inf, (n,)),
            "team_bundle": box(-1.0, np.inf, (n, S)),
            "team_ev2": box(0.0, 1.0, (n,)),
            "team_rho": box(0.0, 1.0, (n,)),
            "team_eta": box(0.0, 1.0, (n,)),
            "team_nu": box(0.0, 1.0, (n,)),
            "team_time": box(0.0, 1.0, (n,)),
            "depot_pos": box(-1.0, 1.0, (2,)),
            "geo": box(0.0, np.inf, (3,)),
            "adj": box(0.0, 1.0, (n, n)),
            "group": box(0.0, 1.0, (n, n)),
            "reach": box(0.0, 1.0, (n, n)),
            "time": box(0.0, 1.0, (1,)),
            "state": box(0.0, 1.0, (sim.gh, sim.gw, STATE_CHANNELS)),
            "critic_tasks": box(-1.0, 1.0, (T, RoleSimulation.CRITIC_TASK_DIM)),
            "critic_task_present": box(0.0, 1.0, (T,)),
            "critic_team": box(-1.0, 1.0, (n, RoleSimulation.CRITIC_TEAM_DIM)),
            "critic_global": box(0.0, 1.0, (RoleSimulation.CRITIC_GLOBAL_DIM,)),
            "critic_task_global": box(0.0, 1.0, (TASK_GLOBAL_DIM,)),
        })
        self.action_space = spaces.Dict({
            "role": spaces.Tuple(tuple(spaces.Discrete(N_ROLES) for _ in range(n))),
            "task": spaces.Tuple(tuple(spaces.Discrete(S + K) for _ in range(n))),   # S 노드 (0 .. S-1) / F 노드 (S ..)
        })
        self.n_agents, self.s_max, self.max_targets, self.k_max, self.n_sub_max = n, S, T, K, M

    def seed(self, seed=None):
        self.sim.random_state = np.random.RandomState(seed)
        return [seed]

    def reset(self):
        self.sim.reset()
        return self.sim.rl_observation()

    def step(self, action):
        done, info = self.sim.step_explicit({k: np.asarray(action[k]).reshape(-1) for k in ("role", "task")})
        scalar = float(np.sum(info["reward_role"]) + np.sum(info["reward_rescue"]) + np.sum(info["reward_explore"]))
        return self.sim.rl_observation(), scalar, done, info

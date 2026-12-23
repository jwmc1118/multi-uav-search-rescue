"""RoleSimulation — 계층 구조 env:  Role 선택 -> (Rescue 할당 | Explore 할당 2 단계 | Return) -> BFS 경로 추종.

맵 / 조난자 / 센싱·통신 병합 / 믿음 / 구조·재보충·마감 처리는 env/core/base_sim.py BaseSimulation 을 그대로 쓰고,
여기서는 결정 구조와 이동 · 보상 · 관측을 정한다.

이동    매 step 각 UAV 는 목표점까지 자기 (그룹 병합) 지도 BFS 최단경로의 다음 칸으로 1 칸. 알려진 장애물만 막고
        미탐색은 통과 가능으로 가정. 실제 장애물에 막히면 제자리. 목표 없으면 제자리. 같은 칸 허용 (info 에 횟수만).
        RETURN 은 귀환 거리장 d_kn (관측된 free 셀만 지나는 depot BFS, 매 step 다시 계산) 을 따라 내려간다.
에너지  e^i (최대 B = battery_capacity), 매 step battery_drain 소모 (이동 · 정지 모두), depot 에서 구호품과 함께 B 로 충전.
        d_kn(p) = 신념 지도에서 관측된 free 셀만 지나는 8-연결 BFS 거리 (미지 · 장애물 통과 불가) — 그룹 지도마다 step 당 1 회
        (지도 내용이 같으면 캐시). "어떤 지점 -> depot" 구간은 모두 d_kn: RETURN 이동 경로 · 강제 귀환 판단 · U 노드 depot_bfs ·
        ε 의 귀환 구간 · CBBA 번들 끝 -> depot · σ 의 depot 경유 첫 구간 · critic role_group depot_dist. (목표까지 d(p_i, p) 와
        σ 의 depot -> 생존자 구간은 미지 통과 BFS 그대로.)
        강제 귀환 (E5, 이벤트 "5"): 이동 전에 다음 셀 p' (계획 경로의 다음 셀, 정지면 현재 셀) 에 대해 e - drain < drain · d_kn(p')
        (p' 가 미관측이면 d_kn(p) + 1) 이면 그 UAV 는 p' 로 가지 않고 RETURN 으로 바꿔 d_kn 경로로 이동 (맡던 생존자 · CBBA 번들
        해제). 다음 step 재결정 원인 "5" (역할 마스크 RETURN 만), depot 도착 ("3") 까지 다른 재결정 원인 (periodic / "1" / "4") 에서 제외.
        불변식 e^i_t >= drain · d_kn(p^i_t) (d_kn 은 지도가 넓어질수록 줄기만 함) -> 고갈 없음 (energy_depleted = 0).
        에너지 실현 가능성 ε^i(p) = 1[e^i_t >= drain · (d(p^i_t, p) + d_kn(p, p_dep))] (d = 기존 BFS, 미지 통과, d_kn 도달 불가면
        ε = 0): 구조 후보 (할당 가능 판정 _assignable · victim_slots · |A_g|) 와 탐색 후보 (덩어리의 가장 가까운 셀 k_pos,
        explore_mask) 에서 ε = 0 인 후보를 뺀다 (모든 파이프라인 공통, 점수 · 효용은 그대로). CBBA 는 경로 이동 길이 + 마지막
        생존자 -> depot d_kn <= 에너지인 삽입만 (policies/cbba.py).
역할    EXPLORE / RESCUE / RETURN (env.core.modes.Mode). 역할 마스크 (부분 귀환 포함):
            cap = 0                                       RETURN, EXPLORE
            0 < cap < cap_max, 부족분 >= return_min_deficit  RESCUE, EXPLORE, RETURN
            그 외 (부족분 < return_min_deficit, cap = cap_max)  RESCUE, EXPLORE
            e / B <= return_energy_frac                   + RETURN (자발적 충전 귀환 — 규칙 파이프라인은 스스로 고르지 않음)
            재결정 원인에 "5" (E5)                          RETURN 만
        RESCUE 는 할당 가능한 (에너지 조건 포함) 생존자가 있을 때만, EXPLORE 는 에너지 조건을 만족하는 덩어리가 있을 때만.
        전부 막히면 RETURN. RETURN = 하위 할당 없이 depot 으로, 도착하면 재보급 + 충전.
Explore 2 단계 (env/role/explore.py)
        1 단계: 덩어리 (frontier DBSCAN, 도달 가능 셀만) 선택 — 그룹 순차, 중복 허용
        2 단계: 최종 담당자 m 대면 kk = min(m, kcap) 구간 (측지 k-medoids). 이번 step 결정하지 않는 담당자는 직전 구간과 헝가리안
                연속 매칭 (그 구간은 마스크), 결정하는 UAV 는 (용량, index) 순으로 남은 구간 선택 (후보 1 개 이하면 정책 생략)
        구간 안 목표점 = 내 구간 frontier 중 BFS 가장 가까운 셀 (규칙). 구간은 매 step rebalance (정책 결정 아님), 비면 소진.

Role 재결정 원인 — 대상 UAV 만 역할부터 다시 하고 하위 할당까지 다시 한다 (role -> EXPLORE 면 1 단계 덩어리 (지금 덩어리도 후보)
-> 구간 분할 + 2 단계 / RESCUE 면 생존자 (자기 현재 목표도 후보) / RETURN 이면 depot). 대상이 아닌 UAV 는 역할 · 목표 유지.
    periodic  t % events.period == 0 (t = 0 포함)          -> alive UAV 전원 (RETURN 중 · 용량 0 포함). 이벤트와 독립 (시계 리셋 없음)
    "1" 생존자 증가                                        -> 그 그룹 전원 (역할 무관).
        그룹 멤버 누구든 자기 직전 belief 보다 아는 생존자가 늘었고 (탐색 발견 / 통신 병합 모두), 늘어난 생존자 중 미구조 · 미만료 ·
        그룹의 누군가가 τ - t 안에 닿음 · 그룹 RESCUE UAV 가 맡지 않음 인 생존자가 있을 때. 같은 step 여러 명이어도 한 번.
        로그 ev1_explore (그룹 합집합 기준으로도 새로움) / ev1_merge (통신 병합으로만 늘어남).
    "2" 생존자 구조 완료                                   -> 구조한 UAV 만
    "3" 재보급 + 충전 완료 (RETURN 으로 depot 도착)        -> 그 UAV 만
    "5" 강제 귀환 (E5, energy reserve)                    -> 그 UAV 만 (역할 마스크 RETURN 만, depot 도착까지 다른 원인 제외)
    "4" 목표 무효 -> 그 UAV 만. RESCUE: conflict (belief 병합으로 같은 생존자를 쫓는 더 가까운 그룹 UAV 를 알게 됨, 먼 쪽만) /
      다른 UAV 가 구조 / 만료 / 도달 불가.  EXPLORE: 내 덩어리에 frontier 없음 (소멸 포함) / 매 step rebalance 후 내 구간이 없는
      상태가 events.no_segment_steps step 연속 / exploration complete
    같은 step 에 겹쳐도 UAV 마다 재결정 1 번 (원인은 모두 기록). 한 이벤트의 결정 흐름 (_decide, 조합 = eval_common/model_loader.py
    COMBOS), 재결정 UAV 는 그룹 안 번호 오름차순 (policies/decision_order.py id_front, 한 대마다 재계산):
      rescue learn (learn_learn_learn): UAV 한 대씩 역할 네트워크 -> RESCUE 면 바로 구조 네트워크로 생존자, EXPLORE 면 바로 탐색
                  네트워크로 1 단계 덩어리 -> 그 결과를 반영한 뒤 다음 UAV (뒤 차례의 역할 · 구조 · 탐색 입력에 앞 차례 선택이 보임)
      rescue llf / cbba (llf_minpos · cbba_utility · learn_llf_minpos · learn_cbba_utility):
        [역할 단계] role learn = 역할 네트워크 (역할만), role llf / cbba (규칙 role, _rule_role) = 용량 0 이면 RETURN, 용량 > 0 이면
                  모두 RESCUE 후보 (역할 마스크 · κ 단계 없음 — 용량이 남았는데 스스로 RETURN 하는 경우는 없다)
        [구조 할당] 이번에 RESCUE (후보) 인 UAV 끼리 (policies/rescue_assign.py — llf = LLF 매칭, cbba = CBBA), 배정받지 못한 UAV 는
                  탐색 가능하면 EXPLORE, 아니면 RETURN (role learn = rescue_fallback, 규칙 role = rule_unassigned)
        [탐색 1 단계] EXPLORE 인 UAV (fallback 포함) 를 번호 오름차순으로 덩어리 선택 (utility = 점수 (N_m / (n_m + 1)) /
                  (d + 1)^α, minpos = MinPos — policies/role_rules.py), 고를 때마다 담당 수 n_m 갱신
      [탐색 2 단계] (모든 조합, 모든 결정이 끝난 뒤 한 번) 구간 분할 + seg_front 순서 · 거리 Hungarian
구조 할당 CBBA (rescue cbba, policies/cbba.py): 번들은 UAV 별로 step 사이에 유지 (self.bundle, 첫 항목 = assigned_target).
    재결정 때 (주기 · 모든 이벤트 공통) 그룹마다 이번에 RESCUE 를 고른 UAV (번들을 전부 내려놓고 다시 입찰) ∪ 재결정하지 않는
    RESCUE UAV (실행 중인 첫 항목만 유지, 나머지 다시 입찰) 로 합의 (env_config.cbba, policies/rescue_assign.py cbba_assign). 번들 해제
    (RESCUE 가 아닌 역할 · fallback · 내려놓고 다시 못 딴 생존자) 로 풀린 생존자가 있으면 같은 step 에 그 그룹의 RESCUE UAV
    전원 (첫 항목 유지) 으로 한 번 더 합의 (_cbba_release). 통신 그룹이 합쳐지면 그 그룹에서 다시 합의.
    목표 유효 (goal_valid): "2" / "3" / "4" / "5" 면 꺼짐, periodic · "1" 은 유지 (관측에 기존 목표가 그대로 보임).
    같은 목표 재선택: RESCUE 유지 + 같은 생존자 / EXPLORE 유지 + 같은 덩어리 면 새 표본이 아니다 (rescue / explore valid 0).
    다른 목표 / 다른 역할이면 새 표본.
Explore goal latch: 목표 셀은 관측되어 frontier 가 아니게 됨 / 도달 불가 / 내 구간 밖에
    events.goal_latch_outside_steps step 연속일 때만 바꾼다 (매 step rebalance 로 구간 경계가 움직여도 유지).
통신 hysteresis (events.comm_hysteresis): 링크 생성 거리 <= R_c, 해제 거리 > R_c + h (그룹 / belief / 보상 / 특징 공통).

한 step 처리 순서 (_step_role)
    [직전 step 끝에 준비됨] 지도 갱신 -> 덩어리 생성 / 대응 -> 구간 rebalance -> 재결정 원인 수집 (다음 step t 기준, 주기 포함)
                          · 결정 대상 (kind) -> 재결정 UAV 가 맡은 생존자를 풀어 생존자 슬롯 다시 만듦
    1) 결정 순서대로: role -> RESCUE 생존자 / EXPLORE 1 단계
    2) 2 단계 (구간): 이번 step 1 단계를 한 UAV
    3) 이동 (BFS 1 칸) -> 관측 -> 구조 / 만료 -> 덩어리 · 구간 · 이벤트 갱신 -> 보상
보상    role_rewards() (env_config.rewards) — step 갱신 (이동 -> 센싱 -> 발견 -> 구조 -> 재보충 -> 만료) 이 끝난 상태로 계산.
        그룹 연결도 ω^g_{i,t} = (|U_{i,t}| - 1) / (|U| - 1), U_{i,t} = belief 를 병합하는 i 의 통신 그룹 (n-hop, comm hysteresis
        포함 = self.groups[self.comp[i]]), |U| = UAV 수 — GNN 그룹 context omega_group (관측 team_omega, 보상에는 쓰지 않음).
          role    r_role_{i,t} = (|ΔR_t| - w_x |ΔE_t|) / N_T + (w_d / N_T²) Σ_{k ∈ ΔF_t} 1[τ_k - t > r_sen]
                                 - (w_sw / N_T) 1[i 가 step t 에 자발적 역할 전환]
                  앞 두 항은 팀 공통 (끝날 때 미구조 = 마지막 step 의 E). 늦지 않은 발견 보상: 발견 시점에 골든타임이 r_sen
                  (센서 범위, discover_margin — null 이면 agents 의 sensor_range) step 넘게 남은 생존자를 처음 발견하면 +w_d / N_T²
                  (ΔF_t = 이번 step 팀 전체 기준 첫 발견, 실제 값). 에피소드 합 (전환 penalty 제외) =
                  (1 + w_x) / N_T · (|R_T| + η |F'_T| / N_T) - w_x, η = w_d / (1 + w_x) (F'_T = 늦지 않은 첫 발견 수) — 전원 발견
                  가치 η 가 구조 1 명 (1) 보다 작아야 구조 우선 (w_d < 1 + w_x, training/config_loader.py 경고).
                  자발적 전환 = 재결정 원인이 periodic / "1" 뿐 ("2" / "3" / "4" 가 함께 있으면 아님) · 이전 역할이 이번
                  role_mask 에서 허용 · 새 역할 != 이전 역할 (역할이 같고 목표만 바뀐 경우 아님). t = 0 의 첫 역할 배정은 전환이 아님.
                  penalty 는 전환을 결정한 step 의 role 보상에 들어간다 (그 결정 구간의 return)
          task    r_task_{i,t} = r_role_specific_{i,t} - (w_ts / N_T) 1[자발적 목표 전환_{i,t}] (매 step, UAV 별, rewards.task — task_rewards)
                  모든 집합은 전역 (실제 환경, belief 아님), step t 의 센싱 · 구조 · 만료 처리가 끝난 상태: S = 전체 생존자 (N_T),
                  F_t = 팀 전체가 한 번이라도 직접 관측한 생존자 (Target.discovered), R_t = 구조, E_t = 만료, ΔE_t = 이번 step 만료.
                  자발적 목표 전환 = 재결정에서 같은 역할 (RESCUE -> RESCUE / EXPLORE -> EXPLORE) 을 골랐고 이전 목표가 아직 유효
                  (구조 · 만료 · 도달 불가 · 덩어리 소멸 · 이벤트 "4" 아님) 하며 원인에 "2" / "3" 이 없는데 다른 목표를 고름 (그 결정
                  step 1 회). 덩어리는 계열 (root_blob) 로 비교 — 이전 덩어리에서 쪼개져 나온 덩어리는 같은 목표.
                  EXPLORE 인 step: -(w_u / T_max) |S \ F_t| / (N_T - |E_t \ F_t|)   (분모 0 이면 0, 팀 공통 — UAV 수로 나누지 않음)
                    분자 = 아직 발견 안 된 생존자 (만료 여부 무관), 분모 = 미발견 상태로 만료된 생존자만 뺀 수
                  RESCUE 인 step: -(w_q / T_max) |F_t \ (R_t ∪ E_t)| / N_T - (w_x / N_T) |ΔE_t ∩ F_t| - (w_dup / T_max) 1[중복 추격_{i,t}]
                    대기 (발견 · 미구조 · 미만료) 와 발견 후 만료는 팀 공통. 중복 추격 (개인, 매 step, 학습 보상 전용 — 전역 정보, CTDE,
                    _dup_chase): 그 step 에 실제로 향한 생존자 m (chosen_target) 이 (A) 이미 다른 UAV 에게 구조됨, 또는 (B) 같은 m 을
                    향한 다른 RESCUE UAV j (그룹 무관) 가 실제 지도 BFS 로 더 가까움 (같으면 번호 큰 쪽이 짐). 그 step 에 구조를
                    완료한 UAV 는 제외
                  RETURN 인 step: 0
                  info 에는 역할별로 나눠 싣는다: reward_rescue = RESCUE 인 step 의 r_task, reward_explore = EXPLORE 인 step 의 r_task
        학습 (training/role/ppo.py) 은 결정 단위 SMDP: role = 다음 role 결정까지 γ_r 할인 누적 + 그 가치로 bootstrap,
        rescue / explore = 같은 네트워크의 다음 결정과 그 역할을 벗어나는 step 중 먼저 오는 쪽까지 γ (최상위 gamma) 할인 누적 +
        V^res / V^exp bootstrap
마스크  그룹 belief 발견 수 = N_T 면 EXPLORE 금지 (그 순간 그 그룹 EXPLORE UAV 에 이벤트 "4": exploration complete)

구동    step(decider)         : 모델 없는 실행 — learn 인 결정 (role learn 이면 role 도) 을 decider.role / rescue / explore / explore_sub 로
                                (규칙 · 랜덤, 테스트 장면, GUI 의 모델 없는 실행), 나머지는 env 규칙 · 할당
        step_explicit(actions): 모델이 순차 디코딩한 dict(role, task) (N,) 를 받는다 (task = task (하위 할당): S 노드 생존자
                                0 .. s_max - 1 / F 노드 덩어리 s_max ..). 마스크 위반 대체 / utility · minpos 탐색 / 2 단계 거리
                                Hungarian 은 규칙, llf · cbba 구조는 역할 단계 뒤 할당. info <role|rescue|explore>_valid / _train
                                = 결정 · 학습 표본.
결정 시간 self.tm (env/role/stage_timer.py, 항상 켜짐): reset · step 끝의 다음 결정 준비 -> tm_pre, 모델 act + _decide -> tm_dec
        (단계 belief / dist / frontier / obs_gnn / infer / assign / explore). GNN 관측 (rl_observation) 은 모델이 부를 때만 만든다 —
        env 결정은 할당 입력만 직접 계산 (assign_view, 관측과 같은 함수).
로깅    이벤트 (step, 종류, 트리거 UAV, 재결정 대상), UAV 별 역할 전환 · 목표 변경, 에피소드 통계 (종류별 횟수, 역할 전환,
        목표 변경, 부분 귀환, 귀환 시작 용량, RESCUE 재결정 원인) -> info["event_stats"]
        (끝 step), events.log_dir 가 있으면 에피소드 로그 JSON.
"""
import json
import os

import numpy as np

from env.role.connectivity import pair_connectivity
from env.role.graph_obs import KNN_RELATIONS_DEFAULT, KNN_RELATION_NAMES, size_feat

from env.core.modes import Mode
from env.core.pathfinding import bfs_field, path_to, window_waypoint
from env.core.base_sim import BaseSimulation
from env.core.targets import deadline as _deadline
from env.core.step_context import StepContext
from env.core.agent import Robot
from env.role.explore import ExploreMixin, EXPLORE_DEFAULTS
from env.role.stage_timer import StageTimer, timed
from policies.role_rules import RuleDecider, rule_explore, rule_explore_sub, rule_minpos, rule_rescue, rule_role

ROLES = (Mode.EXPLORE, Mode.RESCUE, Mode.RETURN)      # role 행동 인덱스 = Mode.value
N_ROLES = 3
EVENTS = ("periodic", "1", "2", "3", "4", "5")        # Role 재결정 원인 (periodic = t % period == 0, 1 생존자 증가, 2 구조 완료,
                                                      #   3 재보급 + 충전 완료, 4 목표 무효, 5 강제 귀환 E5). periodic / 1 = 그룹 전원,
                                                      #   2 / 3 / 4 / 5 = 한 대
EXPLORE_EVENTS = ("split", "merge")                   # 덩어리 쪼개짐 / 합쳐짐 (재결정 없음, 기록용)
INVALIDATING = {"2", "3", "4", "5"}                   # 당사자 목표 무효 (Context goal_valid) — periodic · "1" 은 목표 유지
FORCED_KEEP = {"3", "5"}                              # 강제 귀환 중인 UAV 가 받는 재결정 원인 (나머지는 depot 도착까지 제외)
RETURN_CAUSES = ("return_supply", "return_energy", "return_voluntary_energy", "return_no_candidate", "return_partial")
                                                      # RETURN 시작 원인: 물품 0 / 강제 귀환 E5 / 학습 정책의 자발적 충전 귀환
                                                      #   (e / B <= return_energy_frac) / 후보 없음 / 부분 귀환
NEIGHBOR_BINS = (0.25, 0.5, 0.75, 1.0)                # 1-hop 이웃 거리 / R_c 구간 (마지막 = 1 초과, hysteresis)
CAP_STATES = ("zero", "partial", "full")
TASK_ITEMS = ("task_undiscovered", "task_wait", "task_found_expire", "task_conflict", "task_switch_rescue", "task_switch_explore")
RESCUE_ITEMS = ("task_wait", "task_found_expire", "task_conflict", "task_switch_rescue")   # RESCUE 인 step 의 task 보상 항목
EXPLORE_ITEMS = ("task_undiscovered", "task_switch_explore")                               # EXPLORE 인 step 의 task 보상 항목
                                                 # task 보상 항목 (EXPLORE 미발견 · RESCUE 대기 · 발견 후 만료 · 중복 추격 · 목표 전환)
REWARD_ITEMS = ("role_team", "role_discover", "role_switch") + TASK_ITEMS   # self.rw / 로그 / 그래프 항목
VOLUNTARY_CAUSES = {"periodic", "1"}                  # 자발적 역할 전환이 될 수 있는 재결정 원인 (이것뿐일 때만)
DEC_INTERVAL_BINS = (1, 2, 5, 10, 20, 50)             # 결정 간격 분포 구간 (step, 마지막 = 50 초과)

ROLE_DEFAULTS = {
    "max_redecide": 1,         # 하위 할당 실패 시 RETURN 으로 대체하는 횟수 상한 (점검용)
    "return_min_deficit": 1,   # 부분 귀환 (용량이 남아도 RETURN) 허용 최소 부족분 (cap_max - cap)
}
EVENTS_DEFAULTS = {
    "goal_latch_outside_steps": 3,   # explore 목표 셀 유지: 관측 / 도달 불가 / 구간 밖 이만큼 연속일 때만 변경
    "no_segment_steps": 3,     # 구간 없는 상태가 이만큼 연속이면 이벤트 "4" (목표 무효)
    "comm_hysteresis": 2,      # 링크 해제 거리 = R_c + 이 값 (0 = hysteresis 없음)
    "log_events": True,        # 이벤트 / 목표 변경 기록 (info event_stats)
    "log_dir": None,           # 에피소드 로그 JSON 저장 폴더 (None = 저장 안 함)
    "period": 10,              # 주기 재결정: t % period == 0 (t = 0 포함) 이면 alive UAV 전원 (>= 1)
}
HEADS = ("role", "rescue", "explore")                 # env 내부 결정 종류 (task 헤드 = rescue + explore 1 단계)
# env_config["components"]: 구성요소별 모드 {role, rescue, explore} — 허용 조합 (eval_common/model_loader.py COMBOS, check_modes)
# llf_minpos · cbba_utility · learn_llf_minpos · learn_cbba_utility · learn_learn_learn. role llf / cbba = 규칙 role (할당기가 역할까지),
# utility / minpos = 규칙, llf / cbba = 구조 할당 (env 가 결정), learn = 모델 (step_explicit 의 행동, step(decider) 면 decider).
# env_config 에 components 가 없으면 (env 단독 실행 · 테스트 장면) learn_llf_minpos — 학습 (train.py) · 평가 (main_mc, LightPolicy) ·
# GUI 는 항상 지정한다
def _clip(v, lo, hi):
    """스칼라 clip — float(np.clip(v, lo, hi)) 와 같은 값 (NaN 은 그대로, 경계 · ±0 은 lo / hi) 이고 numpy 호출 비용이 없다
    (관측 생성에서 스칼라마다 부른다)."""
    return float(lo) if v <= lo else (float(hi) if v >= hi else v)


COMPONENTS_DEFAULT = {"role": "learn", "rescue": "llf", "explore": "minpos"}
EXPLORE_RULES = {"utility": rule_explore, "minpos": rule_minpos}   # 탐색 1 단계 규칙 (explore 모드 -> 규칙)
CBBA_DEFAULTS = {            # env_config.cbba (policies/cbba.py, rescue cbba 조합)
    "lambda": 0.99,            # 시간 할인 λ: 경로 점수 Σ λ^(τ_ij - t)
    "max_rounds_factor": 1.0,  # 합의 라운드 상한 = 계수 x N_t (입찰 대상 수) x D (그룹 통신 그래프 지름)
}
CLUSTER_DEFAULTS = {
    "eps": 1.5,                # DBSCAN 이웃 반경 (1.5 = 8-연결)
    "min_samples": 3,          # core 조건 (자기 포함 이웃 수)
    "k_max": 10,               # explore 덩어리 슬롯 수
}
REWARDS_DEFAULTS = {         # env_config.rewards
    "role": {"w_x": 2.0,               # 만료 1 명당 (/ N_T)
             "terminal_unrescued_as_expired": True,    # 끝날 때 미구조 생존자 = 마지막 step 의 만료
             "w_d": 2.7,                       # 늦지 않은 발견 1 명당 (/ N_T², 팀 공통) — w_d < 1 + w_x (구조 우선)
             "discover_margin": None,          # r_sen: 발견 시점에 남은 골든타임 τ - t 가 이보다 클 때만 발견 보상 (step).
                                               #   None = UAV 센서 범위 (agents[*].sensor_range, 모두 같아야 함 — 동종 UAV)
             "w_sw": 0.1},                     # 자발적 역할 전환 penalty (/ N_T, 전환한 UAV 만)
    "task": {"w_u": 1.0,               # EXPLORE 팀 미발견 패널티 (/ T_max)
             "w_q": 1.0,               # RESCUE 팀 대기 패널티 (/ T_max)
             "w_x": 2.0,               # RESCUE 발견 후 만료 (/ N_T)
             "w_dup": 1.0,             # 중복 추격 (코드에서 / T_max, 매 step — _dup_chase)
             "w_ts": 0.2},             # 자발적 목표 전환 penalty (/ N_T)
}


# 관측 차원
# critic 입력 (role_self ‖ role_group) — 이름 / 순서 = 관측 인덱스, UAV 의 n-hop 공유 지식 기준
ROLE_SELF_FEATURES = ("x", "y", "capacity", "role_explore", "role_rescue", "role_return", "goal_valid",
                      "since_decision")
ROLE_GROUP_FEATURES = ("group_frac_explore", "group_frac_rescue", "group_frac_return", "assignable_victims",
                       "min_slack", "n_clusters", "group_explored", "undiscovered_g", "time",
                       "nearest_cluster_dist", "largest_cluster_size", "depot_dist")
ROLE_SELF_DIM = len(ROLE_SELF_FEATURES)      # 8
ROLE_GROUP_DIM = len(ROLE_GROUP_FEATURES)    # 12
TASK_GLOBAL_DIM = 5     # task critic 전역 입력 critic_task_global = [미발견 비율, 대기 비율, t / T_max, 팀 평균 에너지, 수요 비율 c_dem]
                        #   (학습 전용)
STATE_CHANNELS = 6             # critic 중앙 state: BaseSimulation 5 채널 + 목표 지점 g_l
TEAM_CTX_DIM = 8               # 팀원 [role one-hot(3), 목표 x, y, 이번 step 결정 필요, 위치 x, y]
CRITIC_TEAM_DIM_ROLE = 12      # 기본 critic_team 8 (BaseSimulation) + [배정 조난자 x, y, 배정 구간 medoid x, y]


def _merge(defaults, given):
    out = dict(defaults)
    out.update(given or {})
    return out


def cap_state(a):
    return "zero" if a.capacity == 0 else ("full" if a.capacity >= a.capacity_max else "partial")


class RoleSimulation(ExploreMixin, BaseSimulation):
    CRITIC_TEAM_DIM = CRITIC_TEAM_DIM_ROLE

    def __init__(self, options=None):
        options = dict(options or {})
        self.role_cfg = _merge(ROLE_DEFAULTS, options.get("role"))
        self.events_cfg = _merge(EVENTS_DEFAULTS, options.get("events"))
        self.cluster_cfg = _merge(CLUSTER_DEFAULTS, options.get("cluster"))
        self.explore_cfg = _merge(EXPLORE_DEFAULTS, options.get("explore"))
        given = options.get("rewards") or {}
        self.rewards_cfg = {h: _merge(REWARDS_DEFAULTS[h], {k: v for k, v in (given.get(h) or {}).items()
                                                            if k in REWARDS_DEFAULTS[h]})
                            for h in REWARDS_DEFAULTS}     # 없는 키 (예전 config 의 삭제된 항목) 는 무시
        self.period = int(self.events_cfg["period"])
        if self.period < 1:
            raise ValueError(f"events.period={self.period} — 1 이상")
        self.k_max = int(self.cluster_cfg["k_max"])
        self.n_sub_max = int(self.explore_cfg["n_sub_max"])
        sr = self.explore_cfg["size_ref"]
        if sr is not None and (isinstance(sr, bool) or not isinstance(sr, (int, float)) or sr <= 0):
            raise ValueError(f"explore.size_ref = {sr!r} — 양수 또는 null (null = rows + cols)")
        options["events"] = self.events_cfg                       # BaseSimulation 이 comm_hysteresis 를 읽는다
        self.s_max = int(options.get("s_max") or 16)             # 그래프 S 노드 = rescue 행동 슬롯 수 (model.gnn.s_max 와 같은 값)
        self.knn_relations = tuple(options.get("knn_relations", KNN_RELATIONS_DEFAULT))   # 켠 kNN 관계 (S2S · S2F) — 그 간선 거리
                                                                  #   (ss_dist · sf_dist) 만 계산 (model.gnn.knn_relations 와 같은 값, 끈 것은 1)
        bad = [r for r in self.knn_relations if r not in KNN_RELATION_NAMES]
        if bad:
            raise ValueError(f"knn_relations {bad} — 선택지 {KNN_RELATION_NAMES}")
        self.cbba_cfg = _merge(CBBA_DEFAULTS, options.get("cbba"))
        self.set_components(options.get("components") or COMPONENTS_DEFAULT)
        options["components"] = self.components
        self._ruled = {h: set() for h in HEADS + ("explore_sub",)}
        self._replaced = {h: set() for h in HEADS + ("explore_sub",)}
        self.episode_tag = None                # 로그 파일 이름 꼬리 (호출자가 seed 등으로 지정)
        self.tm = StageTimer()                 # 결정 시간 단계별 측정 (env/role/stage_timer.py, 항상 켜짐)
        self.tm_pre = self.tm_dec = None       # 다음 결정 준비 (직전 step 끝 / reset) · 이번 step 결정 (act + _decide) 의 단계 시간
        super().__init__(options)
        self.discover_margin                    # 발견 보상 r_sen 확인 (null 인데 sensor_range 가 다르면 여기서 에러)

    @property
    def discover_margin(self):
        """늦지 않은 발견 보상의 기준 r_sen (step) = rewards.role.discover_margin, null 이면 UAV 센서 범위 (agents[*].sensor_range —
        동종 UAV 가정, 서로 다르면 ValueError)."""
        m = self.rewards_cfg["role"]["discover_margin"]
        if m is not None:
            if isinstance(m, bool) or not isinstance(m, (int, float)) or m < 0:
                raise ValueError(f"rewards.role.discover_margin = {m!r} — 0 이상 수 또는 null (null = 센서 범위)")
            return float(m)
        sr = sorted({int(a.sensor_range) for a in self.agents})
        if len(sr) != 1:
            raise ValueError(f"동종 UAV 가정: sensor_range 가 같아야 discover_margin=null 을 쓸 수 있음 (sensor_range {sr})")
        return float(sr[0])

    def set_components(self, components):
        """구성요소 모드 설정 (env_config["components"] = {role, rescue, explore}, 허용 조합 eval_common/model_loader.py COMBOS ·
        check_modes). self.head_mode = 결정 종류별 모드 (learn 이면 step_explicit 의 모델
        행동). self.rule_role = role 이 llf / cbba (할당기가 역할까지 — _rule_role)."""
        from eval_common.model_loader import check_modes
        c = check_modes(_merge(COMPONENTS_DEFAULT, components))
        if hasattr(self, "cfg"):
            self.cfg["components"] = c
        self.components = c
        self.head_mode = dict(c)
        self._assign_after = c["rescue"] in ("llf", "cbba")     # 구조 할당을 역할 단계 뒤에 (RESCUE 마스크 |A_g| > n^res_<i)
        self.rule_role = c["role"] != "learn"                    # 규칙 role (rescue = role, 역할 네트워크 없음)
        self.uses_gnn = "learn" in c.values()                    # GNN 관측을 쓰는 조합 (아니면 rl_observation 을 만들지 않는다)

    @property
    def d_max(self):
        """거리 정규화 분모 = 최대 BFS 거리 (env_config.d_max, 없으면 rows + cols)."""
        return float(self.cfg.get("d_max") or (self.rows + self.cols))

    @property
    def size_ref(self):
        """크기 특징 정규화 기준 C_ref (explore.size_ref, 없으면 H + W = rows + cols — d_max 와 같은 방식)."""
        return float(self.explore_cfg["size_ref"] or (self.rows + self.cols))

    def size_feat(self, n):
        """셀 수 n 의 크기 특징 min(1, log(1 + n) / log(1 + C_ref)) (env/role/graph_obs.py size_feat, C_ref = size_ref) — GNN F 노드
        k_size · critic largest_cluster_size 공통."""
        return size_feat(n, self.size_ref)

    def _nd(self, d):
        if d is None or d < 0 or d >= 10 ** 9 or not np.isfinite(d):
            return 1.0
        self._count_clip(d)
        return min(1.0, d / self.d_max)

    def _count_clip(self, d):
        """거리 특징 d / d_max 가 1 을 넘어 1 로 잘린 수 (도달 가능한 거리만, 평가 지표 dist_clip_frac — 값에는 영향 없음).
        d = 수 하나 또는 배열 (inf = 도달 불가 제외). GNN 관측 (rl_observation) 을 만드는 동안만 센다 (env 결정의 정규화 거리 — 2 단계
        차례 등 — 는 세지 않음)."""
        if not self._obs_on:
            return
        d = np.asarray(d, float)
        ok = np.isfinite(d)
        self.dclip[0] += int(np.count_nonzero(d[ok] > self.d_max))
        self.dclip[1] += int(np.count_nonzero(ok))

    # ================================================================ reset / 준비

    def reset(self, regenerate=True):
        super().reset(regenerate)          # 맵 / 조난자 / 지식 / 믿음 (BaseSimulation) + _prepare (아래에서 덮음)
        for a in self.agents:
            a.mode = Mode.EXPLORE
            a.goal = None
            a.assigned_target = None
            a.last_decision = 0
            a.noseg = 0                       # 구간 없는 상태 연속 step
            a.goal_out = 0                    # 목표 셀이 내 구간 밖인 연속 step (goal latch)
            a.last_dec_t = 0                  # 마지막 role 결정 시각 (결정 간격 통계)
            a.role_since = 0                  # 지금 역할을 시작한 시각 (Context 의 역할 유지 시간)
        self._explore_reset()
        self.bundle = [[] for _ in self.agents]              # rescue cbba: UAV 별 번들 (이동 순서, 첫 항목 = assigned_target)
        self._comp_at_decide = None                          # 직전 결정 시점의 통신 그룹 (합쳐짐 판정)
        self.same_cell_total = 0
        self.event_totals = {e: 0 for e in EVENTS + EXPLORE_EVENTS}
        self.redecide_total = 0
        self.mask_violation_total = 0
        self._fpos_last = {}                                  # 마지막 관측의 F 노드 위치 통계 (rl_observation)
        self.dclip = [0, 0]                                   # 거리 특징 [d / d_max > 1 로 잘린 수, 전체 수] (dist_clip_frac)
        self._obs_on = False                                  # rl_observation 실행 중 (_count_clip)
        first = "periodic"                                    # t = 0 = 주기 재결정
        self.last_event = [(0, [first]) for _ in self.agents]   # UAV 별 마지막으로 재결정을 부른 이벤트 (시각, 종류)
        self.last_events = [set() for _ in self.agents]
        self.step_log = []                                    # 이번 step 덩어리 대응 / Explore 이벤트 문장 (GUI 이벤트 로그)
        self.decided_role = [False] * self.n_agents
        self.events = [{first} for _ in self.agents]
        self.kind = [None] * self.n_agents
        self._known = [set() for _ in self.agents]
        self._kn_store = {}                                   # 귀환 거리장 d_kn 캐시 {지도 내용: (dist, parent)} (_prepare_role)
        self._forced_now = set()                              # 이번 step 강제 귀환 (E5) 이 일어난 UAV
        self.energy_depleted = 0                              # e < 0 이 된 UAV-step 수 (명제상 0)
        self._log_reset()
        self._reward_reset()
        self.tm.cut()
        with self.tm.window_("belief"):                       # 첫 결정 (t = 0) 준비 — 단계 시간 tm_pre
            self._prepare_role()
            self._explore_after_update([(a.mode, None, None) for a in self.agents], [None] * self.n_agents)
            self._known = [self._known_victims(i) for i in range(self.n_agents)]
            self._set_decide_order()
        self.tm_pre, self.tm_dec = self.tm.cut(), None

    def _prepare(self):
        """다음 결정 준비 (BaseSimulation 훅). reset 도중 (role 상태 초기화 전) 호출되면 건너뛴다."""
        if hasattr(self, "events"):
            self._prepare_role()

    def _prepare_role(self):
        """위치 · 지식 · 시간이 바뀐 직후: BFS 필드, 통신 그룹, 할당 가능 생존자 슬롯."""
        n = self.n_agents
        self.fields, self.parents = [], []
        with self.tm.section("dist"):
            for i, a in enumerate(self.agents):
                d, p = bfs_field(a.pos, self.knowledge.known_obstacle[i], self.rows, self.cols)
                self.fields.append(d)
                self.parents.append(p)
        # 통신 그룹 = reach (n-hop) 연결 성분, 그룹 안 순서 = UAV 번호
        reach = self.knowledge.reach
        comp = [-1] * n
        groups = []
        for s in range(n):
            if comp[s] >= 0:
                continue
            comp[s] = len(groups)
            members, stack = [s], [s]
            while stack:
                u = stack.pop()
                for v in range(n):
                    if reach[u, v] and comp[v] < 0:
                        comp[v] = comp[s]
                        members.append(v)
                        stack.append(v)
            groups.append(sorted(members))
        self.comp, self.groups = comp, groups
        self.group_depot_field = []
        with self.tm.section("dist"):
            for g in groups:
                self.group_depot_field.append(bfs_field(self.depot, self.knowledge.known_obstacle[g[0]],
                                                        self.rows, self.cols)[0])
            self.kn_field, self.kn_parent = [], []              # 귀환 거리장 d_kn (관측된 free 셀만), 그룹마다
            for g in groups:
                d, p = self._kn_bfs(self.knowledge.known_free[g[0]])
                self.kn_field.append(d)
                self.kn_parent.append(p)
        if not hasattr(self, "group_clusters") or len(getattr(self, "group_clusters", [])) != len(groups):
            self.group_clusters = [[] for _ in groups]       # _explore_after_update 가 채운다
        self._build_victim_slots()

    def _kn_bfs(self, known_free):
        """신념 지도 (관측된 free 셀 known_free) 에서 depot 출발 BFS (미지 · 장애물 통과 불가) -> (dist (rows, cols) int, 도달 불가
        -1, parent (flat, depot 쪽 다음 칸)). 같은 지도 내용이면 캐시 (최근 FIELD 16 개)."""
        key = known_free.tobytes()
        hit = self._kn_store.get(key)
        if hit is None:
            blocked = ~np.asarray(known_free, bool)
            blocked[self.depot] = False
            hit = bfs_field(self.depot, blocked, self.rows, self.cols)
            while len(self._kn_store) >= 16:
                self._kn_store.pop(next(iter(self._kn_store)))
            self._kn_store[key] = hit
        return hit

    def d_kn(self, i, cell=None):
        """UAV i (의 그룹 지도) 에서 cell (기본 = 현재 위치) 의 귀환 거리 d_kn(cell, p_dep) (도달 불가 None)."""
        c = self.agents[i].pos if cell is None else cell
        d = int(self.kn_field[self.comp[i]][c[0], c[1]])
        return d if d >= 0 else None

    def depot_dist(self, i, cell):
        """d(cell, p_dep) — UAV i 그룹 지도의 depot BFS 장 (미지 통과, 기존 BFS) 에서 (도달 불가 None). 귀환 거리는 d_kn —
        이 값은 _energy_short 의 마지막 대체값 (d_kn 이 없을 때, e5_fallback_depot_dist 로 셈) 에만 쓴다."""
        d = int(self.group_depot_field[self.comp[i]][cell[0], cell[1]])
        return d if d >= 0 else None

    @property
    def drain(self):
        return int(self.cfg["battery_drain"])

    def feasible(self, i, cell, d=None):
        """에너지 실현 가능성 ε^i(p) = 1[e^i_t >= drain (d(p^i_t, p) + d_known(p, p_dep))] (d = 기존 BFS, 미지 통과 / d_known =
        관측된 free 셀만 지나는 귀환 거리 d_kn, 도달 불가면 ε = 0). d = 이미 구한 d(p^i_t, p) (없으면 계산)."""
        d = self._dist(i, cell) if d is None else d
        dd = self.d_kn(i, cell)
        return d < 10 ** 9 and dd is not None and self.agents[i].energy >= self.drain * (d + dd)

    @timed("dist")
    def _build_victim_slots(self, deciding=()):
        """UAV 별 생존자 슬롯 = 그룹의 다른 UAV 가 맡지 않은 할당 가능 생존자 (그룹 지식) 를 여유 시간 τ - t - d (급한 순) -> BFS
        거리 d -> id 순으로 상위 s_max.
        deciding = 이번 step 재결정하는 UAV — 그들이 지금 맡은 생존자는 막지 않는다 (재결정하지 않는 UAV 가 맡은 것만 막음).
        할당 정책 입력 (S 노드 앞쪽 후보) / 결정 순서가 모두 이 기준."""
        self.victim_slots, self.n_assignable = [], []
        self.slot_exclude = set(deciding)                       # 슬롯을 만들 때 풀어 준 UAV (평가 slot_snapshot 이 같은 기준으로 재현)
        for i in range(self.n_agents):
            held = self.held_by_others(i, exclude=deciding)
            ok = [ti for ti, t in enumerate(self.targets)
                  if t.discovered and self.knowledge.known_free[i][t.pos] and ti not in held and self._assignable(i, ti)]
            ok.sort(key=lambda ti: (_deadline(self.targets[ti]) - self.time - self._dist(i, self.targets[ti].pos),
                                    self._dist(i, self.targets[ti].pos), ti))
            self.n_assignable.append(len(ok))
            self.victim_slots.append(ok[:self.s_max])

    def _explore_after_update(self, prev_state, prev_seg, prev_med=None):
        """지도 갱신 직후 explore 파이프라인 (env/role/explore.py). 반환: 구간 소진 / 도달 불가 UAV {i: 이유}."""
        self._seg_cache, self._geo_cache = {}, {}
        self._seed_state = None                                 # rebalance 는 지금 배정자 · goal 로 warm start
        self._graph_cache, self._pair_cache, self._match_cache = {}, {}, {}
        self._split_of, self._merge_of = {}, {}
        with self.tm.section("frontier"):
            self._build_blobs()
            self._update_ghosts(prev_state)
            self._relink_and_anchor(prev_seg)
        with self.tm.section("explore"):
            exhausted = self._rebalance_segments(prev_seg, prev_med or [None] * self.n_agents)
        with self.tm.section("frontier"):
            self._build_slots()
        self._prev_blobs = [self.blobs[self.comp[i]] for i in range(self.n_agents)]
        return exhausted

    def held_by_others(self, i, exclude=()):
        """UAV i 그룹의 다른 UAV (exclude 제외) 가 RESCUE 로 맡고 있는 생존자 집합."""
        return {self.agents[j].assigned_target for j in self.groups[self.comp[i]]
                if j != i and j not in exclude and self.agents[j].mode is Mode.RESCUE
                and self.agents[j].assigned_target is not None}

    def neighbors(self, i):
        """1-hop 직접 연결 UAV (통신 링크, hysteresis 포함)."""
        return [j for j in range(self.n_agents) if self.knowledge.adjacency[i, j]]

    def _dist(self, i, cell):
        d = int(self.fields[i][cell[0], cell[1]])
        return d if d >= 0 else 10 ** 9

    def _assignable(self, i, ti):
        """미구조 (i 의 belief — beliefs.rescued[i]) · 미만료 · d <= τ - t · 에너지 실현 가능 ε^i(p_j) = 1. 전역 구조 상태
        (rescued_at) 는 보지 않는다 — 다른 그룹이 구조한 생존자는 i 가 알기 전까지 후보로 남는다. (같은 step 의 중복 선택은 결정 순서
        마스크로 막는다.)"""
        t = self.targets[ti]
        if t.expired_at is not None or self.beliefs.is_done(i, self, ti):
            return False
        d = int(self.fields[i][t.pos])
        return 0 <= d <= _deadline(t) - self.time and self.feasible(i, t.pos, d)

    def _loses_conflict(self, i, ti, d=None):
        """같은 그룹에 같은 조난자를 쫓는 UAV 중 나보다 가까운 (동률이면 index 작은) UAV 가 있는가 (목표 무효 판정)."""
        pos = self.targets[ti].pos
        d = self._dist(i, pos) if d is None else d
        for j, b in enumerate(self.agents):
            if j == i or b.mode is not Mode.RESCUE or b.assigned_target != ti or self.comp[j] != self.comp[i]:
                continue
            dj = self._dist(j, pos)
            if dj < d or (dj == d and j < i):
                return True
        return False

    def clusters_of(self, i):
        """UAV i 그룹의 덩어리 슬롯 (1 단계 노드)."""
        return self.group_clusters[self.comp[i]]

    def _known_victims(self, i):
        """UAV i 가 아는 미구조 생존자 (논문 M): i 의 지도 (known_free[i]) 에 들어온 발견 생존자 중 구조됨을 모르고 (beliefs.rescued[i])
        만료되지 않은 것. 전역 구조 상태 (rescued_at · active) 는 보지 않는다."""
        return {ti for ti, t in enumerate(self.targets)
                if t.discovered and self.knowledge.known_free[i][t.pos] and not self.beliefs.is_done(i, self, ti)}

    # ================================================================ 마스크

    def role_mask(self, i, banned=(), taken=(), n_res_before=None):
        """(3,) bool, 인덱스 = Mode.value (EXPLORE, RESCUE, RETURN). taken = 같은 그룹이 이번 step 이미 고른 생존자.
        그룹 belief 발견 수 = N_T (exploration complete) 면 EXPLORE 금지. 전부 막히면 RETURN 만 (fallback).
        rescue llf / cbba 면 RESCUE 추가 조건 |A_g| > n^res_<i (n_res_before = 이번 이벤트에서 i 보다 먼저 RESCUE 를 고른 같은
        그룹 UAV 수, 관측 · 모델은 0 에서 시작해 같은 조건 — self.avail_g, _set_decide_order). rescue learn 에는 없음.
        self._mask_flags = (EXPLORE 가 exploration complete 로 막힘, RETURN fallback) — 결정 시 로그용."""
        a = self.agents[i]
        m = np.zeros(N_ROLES, bool)
        if "5" in self.events[i]:                                # 강제 귀환 (E5): RETURN 만
            m[Mode.RETURN.value] = True
            self._mask_flags = (False, False)
            return m
        if a.capacity > 0:
            m[Mode.RESCUE.value] = bool(self.rescue_mask(i, taken).any())
            if self._assign_after and m[Mode.RESCUE.value]:
                m[Mode.RESCUE.value] = self.avail_g.get(self.comp[i], 0) > (n_res_before or 0)
        if a.capacity == 0:
            m[Mode.RETURN.value] = True
        elif a.capacity_max - a.capacity >= int(self.role_cfg["return_min_deficit"]):
            m[Mode.RETURN.value] = True                          # 부분 귀환
        if self.energy_low(i):
            m[Mode.RETURN.value] = True                          # 자발적 충전 귀환 (e / B <= return_energy_frac)
        complete = self.exploration_complete(self.comp[i])
        m[Mode.EXPLORE.value] = not complete and bool(self.explore_mask(i).any())
        for r in banned:
            m[r] = False
        forced = not m.any()
        if forced:
            m[Mode.RETURN.value] = True
        self._mask_flags = (complete, forced)
        return m

    def energy_low(self, i):
        """e^i / B <= return_energy_frac (null 이면 False) — 역할 마스크의 자발적 충전 귀환 조건."""
        f = self.cfg.get("return_energy_frac")
        a = self.agents[i]
        return f is not None and a.energy / max(1, a.energy_max) <= float(f)

    def rescue_mask(self, i, taken=()):
        m = np.zeros(self.s_max, bool)
        for s, ti in enumerate(self.victim_slots[i]):
            m[s] = ti not in taken
        return m

    def explore_mask(self, i):
        """1 단계 마스크: 추정 담당 셀을 뺀 셀 중 내 (UAV i) 지도로 도달 가능한 셀이 하나라도 있고, 그중 가장 가까운 셀 c* (관측
        k_pos) 가 에너지 실현 가능 (ε^i(c*) = 1) 인 덩어리."""
        m = np.zeros(self.k_max, bool)
        g = self.comp[i]
        for k, b in enumerate(self.clusters_of(i)):
            c = self._nearest_cell(i, self._blob_cells_for_split(g, b))
            m[k] = c is not None and self.feasible(i, c)
        return m

    # ================================================================ 이벤트 / 결정 대상

    def _set_decide_order(self):
        """이벤트가 있는 UAV 만 결정 대상 (kind role, D_0). 결정 순서는 _decide 가 한 대씩 정할 때마다 policies/decision_order.py 로
        다시 계산한다 (학습 모델과 같은 함수 · 같은 관측 값). 이벤트 원인 기록 (이벤트 "1" 은 그룹 단위로 _collect_events 에서 기록).
        재결정 UAV 가 지금 맡은 생존자는 생존자 슬롯에서 막지 않도록 슬롯을 다시 만든다."""
        n = self.n_agents
        kind = [None] * n
        order = []
        st = self.ev_stats
        for g, members in enumerate(self.groups):
            for i in members:
                if self.events[i] and self.agents[i].alive:
                    kind[i] = "role"
                    order.append(i)
                    for e in sorted(self.events[i] - {"1"}):
                        self._log_event(e, i, [i])
                    for e in self.events[i]:
                        st["redecide_causes"][e] += 1
                    st["redecide_overlap"] += int(len(self.events[i]) > 1)
        self.kind = kind
        self.decide_order = order                               # D_0 (그룹 순, index 순 — 실제 결정 순서가 아님)
        self._deciding = {i for i in range(n) if kind[i] is not None}
        if self._deciding and any(self.agents[i].mode is Mode.RESCUE for i in self._deciding):
            self._build_victim_slots(self._deciding)
        self.avail_g = {g: self._group_avail(g) for g in range(len(self.groups))}
        self._decided_now = set()
        self.last_decision_seq = getattr(self, "decision_seq", [])   # 직전 step 의 실제 결정 순서 (점검 / GUI)
        self.last_s2_blob = getattr(self, "s2_blob", {})
        self.decision_seq = []                                  # 실제 결정 순서 [(단계, UAV)] (role / s1 / s2)
        self.s2_blob = {}                                       # 2 단계 참여자 -> (그룹, 덩어리 id) (결정 시점)
        self.cur_sclaim = {}                                    # 2 단계 차례가 될 때의 담당 후보 구간 (seg_front)
        self.goal_valid = [a.goal is not None and not (self.events[i] & INVALIDATING) for i, a in enumerate(self.agents)]
        self._prev_assign = [(a.mode, a.blob, a.cluster_medoid, a.assigned_target) for a in self.agents]
        self._match_cache = {}                                  # 구간 표 / 현재 플래그는 kind 에 따라 달라진다
        self._seg_cache = {}                                    # 구간 분할 warm start (기존 배정자 goal) 도 kind 에 따라
        # 이번 이벤트의 구간 분할 warm start 기준 = 결정 전 배정자 · goal (1 단계로 새로 고른 UAV 는 seed 에 넣지 않는다)
        self._seed_state = [(a.mode, a.blob, None if a.goal is None else tuple(a.goal)) for a in self.agents]

    def _group_avail(self, g):
        """|A_g| = |M^a_N| — 그룹 g 가 아는 미구조 · 미만료 생존자 중 에너지 조건을 만족하는 (ε^j = 1) 결정 UAV j 가 마감 안에 닿는
        (d_ju <= τ_u - t) 것, 재결정하지 않는 RESCUE UAV 가 이미 맡은 생존자 제외 (rescue llf / cbba RESCUE 마스크, 관측 team_avail)."""
        members = self.groups[g]
        dec = [j for j in members if j in self._deciding]
        held = {self.agents[j].assigned_target for j in members if j not in self._deciding
                and self.agents[j].mode is Mode.RESCUE and self.agents[j].assigned_target is not None}
        out = 0
        for ti in self._group_known(g):
            if ti in held:
                continue
            p, tau = self.targets[ti].pos, _deadline(self.targets[ti])
            out += int(any(self._dist(j, p) <= tau - self.time and self.feasible(j, p) for j in dec))
        return out

    # ---------------------------------------------------------------- 결정 입력 (관측과 같은 함수 · 같은 값)

    @timed("dist")
    def _assign_inputs(self, i, s_list):
        """UAV i 의 구조 할당 입력 (정수 원값, policies/rescue_assign.py) — rl_observation 과 assign_view 가 같이 쓴다.
        s_list = S 노드 (s_nodes). 반환 (s_ids (S,) 생존자 번호 (-1 채움), asg_d (S,) i -> S BFS (도달 불가 -1), asg_tau (S,) τ - t,
        asg_pair (S, S) S 끼리 그룹 지도 BFS 칸 수 (rescue cbba 이고 결정이 있는 그룹만, 아니면 -1), asg_dep (S,) S -> depot 귀환 거리
        d_kn (그룹 지도, 관측된 free 셀만, 도달 불가 -1 — CBBA 에너지 제약))."""
        S = self.s_max
        s_ids = np.full(S, -1.0, np.float32)
        asg_d = np.full(S, -1.0, np.float32)
        asg_tau = np.zeros(S, np.float32)
        asg_pair = np.full((S, S), -1.0, np.float32)
        asg_dep = np.full(S, -1.0, np.float32)
        for s_, ti in enumerate(s_list):
            t = self.targets[ti]
            s_ids[s_] = ti
            d_own = self._dist(i, t.pos)
            asg_d[s_] = float(d_own) if d_own < 10 ** 9 else -1.0
            asg_tau[s_] = float(_deadline(t) - self.time)
            dd = self.d_kn(i, t.pos)
            asg_dep[s_] = -1.0 if dd is None else float(dd)
        g = self.comp[i]
        if s_list and self.components["rescue"] == "cbba" and self._group_active(g):   # CBBA 경로 거리 (S 노드끼리)
            asg_pair[:len(s_list), :len(s_list)] = self._pair_steps(g, [self.targets[ti].pos for ti in s_list])
        return s_ids, asg_d, asg_tau, asg_pair, asg_dep

    def _assign_team(self):
        """팀 단위 구조 할당 입력 (관측 team_target · team_kappa · team_capn · group 과 같은 값) + 관측 전용 team_bundle · team_ev2
        (네트워크 입력 관측 space 의 키라 남김 — 할당에는 쓰지 않음)."""
        n, S = self.n_agents, self.s_max
        bundle = np.full((n, S), -1.0, np.float32)
        for j, b in enumerate(self.bundle):
            bundle[j, :min(len(b), S)] = b[:S]
        return {"team_target": np.array([b.assigned_target if b.mode is Mode.RESCUE and b.assigned_target is not None else -1
                                         for b in self.agents], np.float32),
                "team_kappa": np.array([float(self.kind[j] is None) for j in range(n)], np.float32),   # κ 시작값 (재결정 안 함 = 1)
                "team_capn": np.array([b.capacity for b in self.agents], np.float32),     # 남은 용량
                "team_budget": np.array([b.energy // self.drain for b in self.agents], np.float32),   # e / drain (갈 수 있는 칸 수)
                "team_bundle": bundle,                                                    # CBBA 번들 (생존자 번호, -1 채움)
                "team_ev2": np.array([float("2" in self.events[j]) for j in range(n)], np.float32),   # 재결정 원인에 구조 완료
                "group": np.array([[float(self.comp[i] == self.comp[j]) for j in range(n)] for i in range(n)], np.float32)}

    def assign_view(self):
        """결정 시점 (_decide 시작, 역할 단계 전) 의 구조 할당 입력 · 통신 그룹 — policies/rescue_assign.py view 와 같은 키 · 값
        (관측 rl_observation 도 같은 함수 _assign_inputs / _assign_team 의 값을 담는다). GNN 관측 (kNN
        간선 · 노드 · 간선 특징 · 패딩) 은 만들지 않는다."""
        rows = [self._assign_inputs(i, self.s_nodes(i)) for i in range(self.n_agents)]
        team = self._assign_team()
        return {"s_ids": np.stack([r[0] for r in rows]), "rescue_mask": np.stack([self.rescue_mask(i).astype(np.float32)
                                                                                  for i in range(self.n_agents)]),
                "asg_d": np.stack([r[1] for r in rows]), "asg_tau": np.stack([r[2] for r in rows]),
                "asg_pair": np.stack([r[3] for r in rows]), "asg_dep": np.stack([r[4] for r in rows]),
                "budget": team["team_budget"], "cap": team["team_capn"],
                "role": np.array([a.mode.value for a in self.agents]), "target": team["team_target"],
                "kappa": team["team_kappa"], "group": team["group"],
                "adj": self.knowledge.adjacency.astype(np.float32)}

    def _collect_events(self, prev_pos, rescued_by, exhausted):
        """다음 step (self.time) 의 재결정 원인. 한 대: "2" 구조 완료 / "3" 재보급 + 충전 완료 / "4" 목표 무효 / "5" 강제 귀환 (그 UAV 만).
        강제 귀환 중인 UAV (a.forced_return) 는 depot 도착 ("3", 플래그 해제) 전까지 "5" 밖의 원인을 받지 않는다 (FORCED_KEEP).
        그룹: "1" 생존자 증가 (그룹 멤버 누구든 자기 직전 belief 보다 아는 생존자가 늘었고 그중 미구조 · 미만료 · 그룹의 누군가가
        τ - t 안에 닿음 · 그룹 RESCUE UAV 가 맡지 않음 인 생존자가 있으면 그룹 전원). 주기: t % period == 0 이면 alive UAV 전원
        "periodic"."""
        n = self.n_agents
        ev = [set() for _ in range(n)]
        st = self.ev_stats
        for i, a in enumerate(self.agents):
            if not a.alive:
                continue
            if i in rescued_by:
                ev[i].add("2")
            if a.mode is Mode.RETURN and a.pos == self.depot and prev_pos[i] != self.depot:
                ev[i].add("3")
            if a.mode is Mode.EXPLORE and i in exhausted:
                ev[i].add("4")
                st["ev4_causes"]["no_segment"] += 1
            if a.mode is Mode.RESCUE and "2" not in ev[i]:
                ti = a.assigned_target                     # None = 마감으로 배정이 풀림 (BaseSimulation._process_deadlines)
                if ti is None or self._target_invalid(i, ti):
                    ev[i].add("4")
                    st["ev4_causes"]["rescue_invalid"] += 1
            # exploration complete: 그룹 belief 발견 수가 (병합 포함) 처음 N_T 에 도달 -> 그 그룹 EXPLORE UAV 이벤트 "4"
            if not self._explore_seen_all[i] and self.exploration_complete(self.comp[i]):
                self._explore_seen_all[i] = True
                if a.mode is Mode.EXPLORE and "4" not in ev[i]:
                    ev[i].add("4")
                    st["ev4_causes"]["exploration_complete"] += 1
        known_now = [self._known_victims(i) for i in range(n)]
        for g, members in enumerate(self.groups):
            union_before = set().union(*[self._known[j] for j in members])
            grown = set().union(*[known_now[j] - self._known[j] for j in members])
            held = {self.agents[j].assigned_target for j in members if self.agents[j].mode is Mode.RESCUE}
            new = []
            for k in sorted(grown):
                tau = _deadline(self.targets[k])
                if k in held or not any(self._dist(j, self.targets[k].pos) <= tau - self.time for j in members):
                    continue
                new.append(k)
            if not new:
                continue
            explorers = [j for j in members if self.agents[j].alive and self.agents[j].mode is Mode.EXPLORE]
            targets = [j for j in members if self.agents[j].alive]
            for j in targets:
                ev[j].add("1")
            self._log_event("1", None, targets, group=g)
            st["ev1_explore" if any(k not in union_before for k in new) else "ev1_merge"] += 1
            for k in new:                                     # 선점 후보: EXPLORE 는 못 가는데 RESCUE 는 갈 수 있는 새 생존자
                tau = _deadline(self.targets[k])
                reach = lambda js: any(self._dist(j, self.targets[k].pos) <= tau - self.time for j in js)
                rescuers = [j for j in members if self.agents[j].mode is Mode.RESCUE]
                if not reach(explorers) and reach(rescuers):
                    st["preempt_candidates"] += 1
        if self.time % self.period == 0:
            for i, a in enumerate(self.agents):
                if a.alive:
                    ev[i].add("periodic")
        for i, a in enumerate(self.agents):                       # 강제 귀환 (E5)
            if "3" in ev[i]:
                a.forced_return = False                           # depot 도착: 재보급 + 충전 완료 -> 보통 재결정
            elif i in self._forced_now:
                ev[i] = {"5"}
            elif a.forced_return:
                ev[i] = ev[i] & FORCED_KEEP
        self._known = known_now
        return ev

    def _target_invalid(self, i, ti):
        """6 (RESCUE): 구조됨을 앎 / 만료 / 도달 불가 (d > τ - t) / 같은 조난자를 쫓는 그룹 내 UAV 가 더 가까움 (동률이면 index 큰 쪽)."""
        t = self.targets[ti]
        if t.expired_at is not None or self.beliefs.is_done(i, self, ti):
            return True
        d = int(self.fields[i][t.pos])
        if d < 0 or d > _deadline(t) - self.time:
            return True
        return self._loses_conflict(i, ti, d)

    # ================================================================ 결정

    def _decide(self, role_fn, rescue_fn, explore_fn, sub_fn):
        """한 이벤트의 결정 (*_fn(i, mask) -> int). 재결정 UAV 는 그룹 안 번호 오름차순 (policies/decision_order.py id_front,
        한 대가 결정할 때마다 다시 계산, 학습 모델과 같은 함수):
        rescue learn (learn_learn_learn): UAV 한 대씩 역할 (role_fn) -> RESCUE 면 바로 생존자 (rescue_fn, 그룹 1:1 마스크, 재결정하는
            UAV 자신의 현재 목표도 후보), EXPLORE 면 바로 탐색 1 단계 덩어리 (_stage1, explore_fn, 지금 덩어리도 후보) -> 다음 UAV.
        rescue llf / cbba:
          [1] 역할 단계: 재결정 UAV 마다 역할만 (role_fn, RESCUE 마스크 |A_g| > n^res_<i). 규칙 role (role llf / cbba): role_fn 을
              부르지 않고 _rule_role — 용량 0 은 RETURN, 나머지는 모두 RESCUE 후보
          [2] 구조 할당 (_assign_pending): 이번에 RESCUE (후보) 인 UAV 끼리 LLF 매칭 / CBBA — 배정받지 못한 UAV 는 탐색 가능하면
              EXPLORE -> [3] 에 참여, 아니면 RETURN (role learn = rescue_fallback, 규칙 role = rule_unassigned)
          [3] 탐색 1 단계: EXPLORE 인 재결정 UAV 전원을 번호 순으로 덩어리 선택 (explore_fn — utility / minpos 규칙, 지금 덩어리도
              후보). 고를 때마다 그 덩어리의 담당 수 n_m 갱신 (= 재결정하지 않는 기존 배정자 + 이번 이벤트 앞 차례)
        _stage1 이 None (마스크상 불가) 이면 RETURN (안전장치).
        [4][5] 분할 + 2 단계 (_stage2_all, 모든 결정이 끝난 뒤 한 번)  [6] task 보상 재료: 자발적 목표 전환 (_task_switches)
        rescue cbba 면 번들 해제로 풀린 생존자가 있는 그룹은 같은 step 에 한 번 더 합의 (_cbba_release), 결정이 없는 그룹이라도 통신
        그룹이 합쳐졌으면 그 그룹의 RESCUE UAV 끼리 다시 합의 (_cbba_merged).
        같은 목표 재선택: RESCUE 유지 + 같은 생존자 / EXPLORE 유지 + 같은 덩어리 면 새 표본이 아니다 (rescue / explore valid 0).
        반환: (role_valid, sub_valid {rescue, explore_s1 (새 표본), explore_s1_all (1 단계를 한 UAV 전원), explore_s2,
        explore_reselect}, n_redecide, n_violation)."""
        with self.tm.window_("assign" if self.rule_role else "infer"):      # 역할 단계 = 할당기 (규칙 role) / 모델 출력 적용
            return self._decide_body(role_fn, rescue_fn, explore_fn, sub_fn)

    def _decide_body(self, role_fn, rescue_fn, explore_fn, sub_fn):
        import torch
        from policies.decision_order import id_front
        n = self.n_agents
        role_valid = [False] * n
        sub_valid = {"rescue": [False] * n, "explore_s1": [False] * n, "explore_s1_all": [False] * n,
                     "explore_s2": [False] * n, "explore_reselect": [False] * n}
        redecide = violations = 0
        s1, s1_new, taken = set(), set(), {}
        res_group = {}                                          # 그룹 -> 이번 step RESCUE 를 고른 UAV (유지 포함)
        self._res_pending, self._pending_role = {}, {}          # rescue llf / cbba: 그룹 -> RESCUE 를 고른 UAV, UAV -> (이전 역할, 허용)
        self._prev_goal = {i: (self.agents[i].mode, self.agents[i].assigned_target, self.agents[i].blob)
                           for i in range(n)}               # 결정 전 역할 / 생존자 / 덩어리 (같은 목표 판정)
        self._prev_goal_valid = {i: self._goal_valid(i) for i in range(n)}   # 결정 전 목표가 아직 유효한가 (목표 전환 판정)
        self._bundle_before = [list(b) for b in self.bundle]   # 결정 전 번들 (번들 해제 판정, rescue cbba)
        D0 = [i for i in self.decide_order if self.agents[i].alive]
        if D0:
            self._view = self.assign_view()                    # 결정 시점 할당 입력 (역할 단계 전 상태)
            group = torch.as_tensor(self._view["group"] > 0.5)[None]
            st = self.ev_stats

            def stage1(i):                                          # 탐색 1 단계 덩어리 선택 (+ 같은 덩어리 재선택 통계)
                nonlocal redecide
                k = self._stage1(i, explore_fn)
                if k is None:                                        # 마스크상 불가 (안전장치): RETURN
                    redecide += 1
                    self._return_start(i, self._prev_goal[i][0], "return_no_candidate")
                    self._assign_return(i)
                else:
                    s1.add(i)
                    pm, _, pb = self._prev_goal[i]
                    if pm is Mode.EXPLORE and pb is not None:              # 직전에도 EXPLORE: 같은 덩어리 재선택 비율
                        st["explore_redecide"] += 1
                        same = self.agents[i].blob == pb
                        st["explore_keep"] += int(same)
                        if not same:
                            s1_new.add(i)
                    else:
                        s1_new.add(i)
                self.decision_seq.append(("s1", int(i)))

            # ---- 역할 단계 (rescue learn 이면 UAV 마다 RESCUE = 생존자 / EXPLORE = 1 단계 덩어리까지 바로) ----
            rem = torch.zeros(1, n, dtype=torch.bool)
            rem[0, D0] = True
            explorers = []
            while bool(rem.any()):
                sel = id_front(group, rem)
                for i in np.flatnonzero(sel[0].numpy()):
                    role = self._rule_role(i) if self.rule_role else \
                        self._decide_role(i, role_fn, rescue_fn, taken, res_group, role_valid, sub_valid)
                    violations += role[1]
                    self.decision_seq.append(("role", int(i)))
                    if role[0] is Mode.EXPLORE:
                        explorers.append(i)
                        if not self._assign_after:                  # rescue learn: 바로 1 단계
                            stage1(i)
                    rem[0, i] = False
            if self._assign_after:
                # ---- [2] 구조 할당 (rescue llf / cbba) ----
                with self.tm.section("assign"):
                    explorers += self._assign_pending(taken, res_group, sub_valid)
            self._log_ev1_targets()
            self._res_group = res_group
            for g in {self.comp[i] for i in explorers}:
                lead = next(i for i in explorers if self.comp[i] == g)
                st["s1_events"] += 1
                st["s1_participants"] += sum(1 for i in explorers if self.comp[i] == g)
                st["s1_empty_blobs"] += sum(1 for b in self.clusters_of(lead) if self.standing_on(g, b.id, exclude=lead) == 0)
            if self._assign_after:
                # ---- [3] 탐색 1 단계 (rescue llf / cbba): EXPLORE 인 재결정 UAV 전원 (번호 순, 규칙은 지금 배정으로 n_m 을 센다) ----
                rem = torch.zeros(1, n, dtype=torch.bool)
                rem[0, explorers] = True
                while bool(rem.any()):
                    sel = id_front(group, rem)
                    for i in np.flatnonzero(sel[0].numpy()):
                        stage1(i)
                        rem[0, i] = False
        if self.components["rescue"] == "cbba":
            for i, a in enumerate(self.agents):                    # 번들은 RESCUE 인 UAV 만
                if a.mode is not Mode.RESCUE:
                    self.bundle[i] = []
            with self.tm.section("assign"):
                self._cbba_release()
                self._cbba_merged(D0)
        self._comp_at_decide = list(self.comp)
        for i in s1:
            sub_valid["explore_s1_all"][i] = True
        for i in s1_new:
            sub_valid["explore_s1"][i] = True
        self._explore_keep_now = s1 - s1_new
        s2, reselect = self._stage2_all(s1, sub_fn)
        for i in s2:
            sub_valid["explore_s2"][i] = True
        sub_valid["explore_reselect"] = [i in reselect for i in range(n)]
        # [6] task 보상 재료 — 이벤트의 모든 결정이 끝난 뒤: 자발적 목표 전환
        with self.tm.section("skip"):                           # 보상 재료 — 결정 시간 밖
            self._task_switches(role_valid)
        self._res_group = {}
        self.stats["s1"] += len(s1)
        self.stats["s2"] += len(s2)
        self.stats["reselect"] += len(reselect)
        return role_valid, sub_valid, redecide, violations

    def _decision_start(self, i):
        """결정 통계 (역할 결정 1 회마다): S 노드 잘림, RESCUE 재결정 원인, 결정 간격."""
        a = self.agents[i]
        if len(self._group_known(self.comp[i])) > self.s_max:   # 그룹이 아는 생존자가 S 노드 수를 넘어 잘린 결정
            self.ev_stats["survivor_truncated"] += 1
        if a.mode is Mode.RESCUE:                              # RESCUE UAV 재결정 원인
            for e in self.events[i]:
                self.ev_stats["res_redecide"][e] += 1
        self.ev_stats["dec_intervals"].append(self.time - a.last_dec_t)
        a.last_dec_t = self.time

    def _decide_role(self, i, role_fn, rescue_fn, taken, res_group, role_valid, sub_valid):
        """UAV i 의 역할 (+ rescue learn 이고 RESCUE 면 생존자). rescue llf / cbba 면 생존자는 정하지 않고 _res_pending 에 넣는다
        (목표 없음 = 현재 위치, 역할 전환 판정도 실제 실행 역할이 정해지는 _assign_pending 에서). 반환 (역할, 마스크 위반 수)."""
        a = self.agents[i]
        g = self.comp[i]
        violations = 0
        self._decision_start(i)
        mask = self.role_mask(i, (), taken.get(g, ()),
                              n_res_before=len(self._res_pending.get(g, [])) if self._assign_after else None)
        flags = self._mask_flags
        self.ev_stats["explore_masked_decisions"] += int(self._mask_flags[0])
        self.ev_stats["forced_return_all_masked"] += int(self._mask_flags[1])
        prev = a.mode
        ev1 = "1" in self.events[i]
        r = int(role_fn(i, mask))
        if not (0 <= r < N_ROLES and mask[r]):
            violations += 1
            self._replaced["role"].add(i)
            r = rule_role(self, i, mask)
        self._mask_flags = flags
        role_valid[i] = True
        self._log_role_choice(i, r)
        role = ROLES[r]
        if role is Mode.RESCUE and self._assign_after:
            self._pending_role[i] = (prev, bool(mask[prev.value]))
            self._res_pending.setdefault(g, []).append(i)
            a.mode, a.assigned_target, a.goal, a.blob, a.cluster, a.cluster_medoid = Mode.RESCUE, None, None, None, None, None
            self._decided_now.add(i)
            self._log_ev1(i, ev1)
            return role, violations
        self._role_transition(i, prev, role, prev_allowed=bool(mask[prev.value]))
        if role is Mode.EXPLORE:
            if a.capacity == 0:
                self.ev_stats["cap0_explore_choice"] += 1
            a.mode, a.assigned_target, a.blob, a.cluster, a.cluster_medoid = Mode.EXPLORE, None, None, None, None   # 덩어리는 1 단계 (_stage1)
        prev_t = a.assigned_target if prev is Mode.RESCUE else None
        if role is Mode.RESCUE:
            rm = self.rescue_mask(i, taken.get(g, ()))
            s = int(rescue_fn(i, rm))
            if not (0 <= s < len(rm) and rm[s]):
                violations += 1
                self._replaced["rescue"].add(i)
                s = rule_rescue(self, i, rm)
            self._set_rescue(i, self.victim_slots[i][s], prev_t, taken, res_group, sub_valid)
        elif role is Mode.RETURN:
            self._return_start(i, prev, self._return_cause(i, forced=self._mask_flags[1]))
            self._assign_return(i)
        self._decided_now.add(i)
        self._log_ev1(i, ev1)
        return role, violations

    def _rule_role(self, i):
        """규칙 role (role llf / cbba): 용량 0 또는 강제 귀환 (E5) 이면 RETURN, 아니면 RESCUE 후보로 _res_pending (생존자는 [2] 구조 할당 — 배정받으면
        RESCUE, 못 받으면 EXPLORE / RETURN). 역할 마스크 · 역할 네트워크 없음 (role_valid 0 — 학습 표본 없음). 역할 전환은 모두 강제
        전환으로 기록 (prev_allowed False — 자발적 전환 penalty 없음). 반환 (역할, 마스크 위반 0)."""
        a = self.agents[i]
        self._decision_start(i)
        prev = a.mode
        ev1 = "1" in self.events[i]
        if a.capacity == 0 or "5" in self.events[i]:            # 물품 0 또는 강제 귀환 (E5) -> RETURN
            self._log_role_choice(i, Mode.RETURN.value)
            self._role_transition(i, prev, Mode.RETURN, prev_allowed=False)
            self._return_start(i, prev, "return_supply" if a.capacity == 0 else "return_energy")
            self._assign_return(i)
            self._decided_now.add(i)
            self._log_ev1(i, ev1)
            return Mode.RETURN, 0
        self._log_role_choice(i, Mode.RESCUE.value)
        self._pending_role[i] = (prev, False)
        self._res_pending.setdefault(self.comp[i], []).append(i)
        a.mode, a.assigned_target, a.goal, a.blob, a.cluster, a.cluster_medoid = Mode.RESCUE, None, None, None, None, None
        self._decided_now.add(i)
        self._log_ev1(i, ev1)
        return Mode.RESCUE, 0

    def _set_rescue(self, i, ti, prev_t, taken, res_group, sub_valid):
        """UAV i 에 생존자 ti 배정 (+ 같은 생존자 재선택 통계, 평가 기록, 새 표본 여부, 그룹 1:1 마스크)."""
        g = self.comp[i]
        taken.setdefault(g, set()).add(ti)
        keep = False
        if prev_t is not None:                                  # 직전에도 RESCUE: 같은 생존자 재선택 비율
            self.ev_stats["rescue_redecide"] += 1
            self.ev_stats["rescue_keep"] += int(ti == prev_t)
            keep = ti == prev_t
        self._assign_rescue(i, ti)
        if not keep:
            self._log_rescue_choice(i, ti)
            self.ev_stats["rescue_assigned"] += 1               # 구조 목표 새 할당 (같은 생존자 재선택 제외)
        sub_valid["rescue"][i] = not keep
        res_group.setdefault(g, []).append(i)

    # ---------------------------------------------------------------- 구조 할당 (rescue llf / cbba)

    def _explore_allowed(self, i):
        """역할 마스크의 EXPLORE 조건 (exploration complete 아님 · 닿는 덩어리 있음)."""
        return not self.exploration_complete(self.comp[i]) and bool(self.explore_mask(i).any())

    def _assign_pending(self, taken, res_group, sub_valid):
        """rescue llf / cbba: 역할 단계가 끝난 뒤 이번에 RESCUE (후보) 인 UAV (전 그룹) 끼리 할당 — 결정 시점 할당 입력 (assign_view,
        모델 관측과 같은 값)
        으로 policies/rescue_assign.py llf / cbba_assign. 배정받지 못한 RESCUE UAV 는 탐색 가능 (역할 마스크의 EXPLORE 조건) 이면
        EXPLORE (탐색 1 단계 참여), 아니면 RETURN — role learn 은 rescue_fallback (_explore / _return), 규칙 role 은
        rule_unassigned (_explore / _return). PPO 역할 표본은 모델이 고른 RESCUE 그대로, 역할 전환 판정 (w_sw) 은 실제 실행 역할
        기준. 반환 EXPLORE 로 간 UAV."""
        from policies import rescue_assign as ra
        R = sorted(i for P in self._res_pending.values() for i in P)
        if not R:
            self._res_pending = {}
            return []
        V = self._view
        if self.components["rescue"] == "cbba":
            assign, runs = ra.cbba_assign(V, R, self.cbba_cfg)
            st = self.ev_stats
            for agents, paths, info in runs:
                st["cbba_calls"] += 1
                st["cbba_rounds"].append(info["rounds"])
                st["cbba_cap_hits"] += int(info["cap_hit"])
                st["cbba_bundle_len"] += [len(paths[i]) for i in agents]
                for i in agents:
                    self.bundle[i] = list(paths[i])
        else:
            assign = ra.llf(V, R)
        explorers = []
        for i in R:
            a = self.agents[i]
            pm, allowed = self._pending_role.pop(i)
            pt = self._prev_goal[i][1] if pm is Mode.RESCUE else None
            if i in assign:
                self._role_transition(i, pm, Mode.RESCUE, prev_allowed=allowed)
                self._set_rescue(i, self.victim_slots[i][assign[i]], pt, taken, res_group, sub_valid)
                continue
            key = "rule_unassigned" if self.rule_role else "rescue_fallback"
            self.ev_stats[key] += 1
            if self._explore_allowed(i):
                self.ev_stats[f"{key}_explore"] += 1
                self._role_transition(i, pm, Mode.EXPLORE, prev_allowed=allowed)
                a.mode = Mode.EXPLORE
                explorers.append(i)
            else:
                self.ev_stats[f"{key}_return"] += 1
                self._role_transition(i, pm, Mode.RETURN, prev_allowed=allowed)
                self._return_start(i, pm, "return_no_candidate")
                self._assign_return(i)
        self._res_pending = {}
        return explorers

    def _cbba_release(self):
        """번들 해제로 풀린 생존자 (결정 전 번들에 있었는데 지금 어느 번들에도 없고, 그룹이 아는 미구조 · 미만료) 가 있는 그룹: 같은 step 에
        그 그룹의 RESCUE UAV 전원 (실행 중인 첫 항목 유지, 나머지 다시 입찰 — _cbba_merged 와 같은 keepers 방식) 으로 한 번 합의."""
        now = {ti for b in self.bundle for ti in b}
        for g, members in enumerate(self.groups):
            freed = {ti for j in members for ti in self._bundle_before[j] if ti not in now} & set(self._group_known(g))
            keep = [j for j in members if self.agents[j].alive and self.agents[j].mode is Mode.RESCUE
                    and self.agents[j].assigned_target is not None]
            if freed and keep:
                self.ev_stats["cbba_release"] += 1
                self._run_cbba(g, keep)

    def _cbba_keepers(self, g):
        """그룹 g 의 재결정하지 않는 RESCUE UAV (번들 첫 항목 = 실행 중인 생존자를 유지하고 나머지만 다시 입찰)."""
        return [j for j in self.groups[g] if j not in self._deciding and self.agents[j].alive
                and self.agents[j].mode is Mode.RESCUE and self.agents[j].assigned_target is not None]

    def _cbba_merged(self, D0):
        """통신 그룹이 합쳐졌는데 이번에 재결정이 없는 그룹: 그 그룹의 RESCUE UAV 끼리 다시 합의 (첫 항목 유지, 번들 뒤쪽 중복 정리)."""
        prev = getattr(self, "_comp_at_decide", None)
        if prev is None or len(prev) != self.n_agents:
            return
        busy = {self.comp[i] for i in D0}
        for g, members in enumerate(self.groups):
            if g in busy or len({prev[j] for j in members}) < 2:
                continue
            keep = self._cbba_keepers(g)
            if len(keep) >= 2:
                self._run_cbba(g, keep)

    def _run_cbba(self, g, keepers):
        """keepers 방식 합의 (번들 해제 _cbba_release · 그룹 합쳐짐 _cbba_merged — 같은 step 의 모델 결정과 무관): 그룹 g 의 RESCUE UAV
        keepers 가 실행 중인 첫 항목 (assigned_target, 후보 목록에 없어도) 만 유지하고 나머지는 다시 입찰. 후보 = 그룹이 아는 미구조 ·
        미만료 생존자 (_group_known) 중 참여하지 않는 재결정 안 한 RESCUE UAV 가 맡지 않은 것. 라운드 상한 =
        ceil(max_rounds_factor · N_t · D), N_t = 입찰 대상 수, D = 그룹 통신 그래프 지름 (최소 1). 결과 번들을 self.bundle 에 저장."""
        import math
        from policies.cbba import cbba
        agents = sorted(keepers)
        members = self.groups[g]
        held = {self.agents[j].assigned_target for j in members if j not in agents and j not in self._deciding
                and self.agents[j].mode is Mode.RESCUE and self.agents[j].assigned_target is not None}
        pool = [ti for ti in self._group_known(g) if ti not in held]
        # keepers 의 실행 중인 목표는 후보 목록과 무관하게 유지 (이미 구조됐는데 아직 모르는 경우 등 — belief 가 알면 이벤트 "4")
        nodes = pool + [self.agents[i].assigned_target for i in agents if self.agents[i].assigned_target not in pool]
        cells = {ti: tuple(self.targets[ti].pos) for ti in nodes}
        D = self.bfs_from(g, [cells[ti] for ti in nodes]) if nodes else None
        row = {ti: k for k, ti in enumerate(nodes)}
        dpair = lambda j, k: float(D[row[j], cells[k][0], cells[k][1]])
        d0 = lambda i, j: (lambda d: float("inf") if d >= 10 ** 9 else float(d))(self._dist(i, cells[j]))
        cfg = self.cbba_cfg
        fixed = {i: [self.agents[i].assigned_target][:int(self.agents[i].capacity)] for i in agents}
        cand = [ti for ti in pool if not any(ti in f for f in fixed.values())]
        diam = self._group_diameter(g)
        max_rounds = max(1, int(math.ceil(float(cfg["max_rounds_factor"]) * len(cand) * max(1, diam))))
        dep = lambda j: (lambda d: float("inf") if d is None else float(d))(self.d_kn(agents[0], cells[j]))   # 번들 끝 -> depot
        #   d_known (그룹 g 의 지도 — agents 가 모두 그룹 g 라 같은 장)
        paths, info = cbba(agents, fixed, {i: int(self.agents[i].capacity) for i in agents}, cand, d0, dpair,
                           lambda j: _deadline(self.targets[j]), self.time, float(cfg["lambda"]), max_rounds,
                           budget={i: float(self.agents[i].energy // self.drain) for i in agents}, ddep=dep)
        st = self.ev_stats
        st["cbba_calls"] += 1
        st["cbba_rounds"].append(info["rounds"])
        st["cbba_cap_hits"] += int(info["cap_hit"])
        st["cbba_bundle_len"] += [len(paths[i]) for i in agents]
        for i in agents:
            self.bundle[i] = list(paths[i])
        return paths

    def _group_diameter(self, g):
        """그룹 g 통신 그래프 (1-hop 링크) 의 지름 (hop 수, 1 대면 0)."""
        members = self.groups[g]
        adj = self.knowledge.adjacency
        best = 0
        for s_ in members:
            dist, frontier = {s_: 0}, [s_]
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

    def _log_rescue_choice(self, i, ti):
        """평가 기록 (결정에 영향 없음): 새 구조 목표 결정 수와 동시 추격 — 결정 시점에 다른 UAV 가 같은 생존자를 RESCUE 목표로
        쫓고 있음 (전역 기준, 결정당 1 회). 이번 이벤트에서 아직 차례가 안 온 재결정 UAV 의 목표는 풀린 것으로 보고 뺀다 (생존자 슬롯
        _build_victim_slots 와 같은 기준). 쫓는 UAV 중 같은 그룹이 하나라도 있으면 same (마스크상 0 이어야 함), 아니면 cross."""
        st = self.ev_stats
        st["rescue_new_decisions"] += 1
        holders = [j for j, b in enumerate(self.agents)
                   if j != i and b.mode is Mode.RESCUE and b.assigned_target == ti
                   and not (j in self._deciding and j not in self._decided_now)]
        if holders:
            st["concurrent_same" if any(self.comp[j] == self.comp[i] for j in holders) else "concurrent_cross"] += 1

    @timed("explore")
    def _stage1(self, i, explore_fn):
        """1 단계 덩어리 선택. 반환 고른 슬롯 (마스크가 비면 None)."""
        mask = self.explore_mask(i)
        if not mask.any():
            return None
        k = int(explore_fn(i, mask))
        if not (0 <= k < len(mask) and mask[k]):
            self._replaced["explore"].add(i)
            self.mask_violation_step += 1
            k = rule_explore(self, i, mask)
        self._log_blob_choice(i, mask, k)
        b = self.clusters_of(i)[k]
        a = self.agents[i]
        a.mode, a.assigned_target = Mode.EXPLORE, None
        a.blob = b.id
        a.cluster, a.cluster_medoid = None, None                   # 구간은 2 단계에서
        a.last_decision = self.time
        return k

    def blob_dist(self, i, b):
        """UAV i 에서 덩어리 b (추정 담당 셀 제외) 의 가장 가까운 셀까지 BFS (도달 불가 None)."""
        f = self.fields[i]
        d = [int(f[c]) for c in self._blob_cells_for_split(self.comp[i], b) if f[c] >= 0]
        return min(d) if d else None

    def _log_blob_choice(self, i, mask, k):
        """1 단계 선택 통계: (고른 덩어리 BFS + 1) / (가능한 덩어리 중 가장 가까운 BFS + 1)."""
        slots = self.clusters_of(i)
        ds = [self.blob_dist(i, slots[j]) for j in np.flatnonzero(mask)]
        ds = [d for d in ds if d is not None]
        dk = self.blob_dist(i, slots[k])
        if ds and dk is not None:
            self.ev_stats["blob_dist_ratio"].append((dk + 1) / (min(ds) + 1))

    @timed("explore")
    def _stage2_all(self, s1, sub_fn):
        """[3] 분할 + [4] 2 단계. 이번 step 1 단계로 고른 덩어리마다 참여자 P = 이번에 고른 UAV + 그 덩어리의 기존 배정자,
        kk = min(|P|, kcap) 구간 (k-medoids 초기 medoid = 기존 배정자 goal 근처 셀). kk <= 1 이면 덩어리 전체.
        참여자는 seg_front 순서 (남은 가장 큰 구간에 가장 가까운 참여자, 한 대마다 재계산) 로 1:1 마스크 안에서 구간 선택
        (다 차면 전부 다시 열림, 후보 1 개 이하면 정책 호출 없음 = 결정 아님). 기존 배정자는 덩어리 고정 · 구간만 (stage-2-only).
        아무도 새로 고르지 않은 덩어리의 기존 배정자는 참여하지 않는다 (구간 유지는 매 step rebalance 매칭).
        반환 (2 단계를 정책으로 고른 UAV, 그중 stage-2-only 재선택한 기존 배정자)."""
        import torch
        from policies.decision_order import seg_front
        out, reselect = set(), set()
        M = self.n_sub_max
        st = self.ev_stats
        for g, members in enumerate(self.groups):
            by = {}
            for j in members:
                a = self.agents[j]
                if a.mode is Mode.EXPLORE and a.blob is not None:
                    by.setdefault(a.blob, []).append(j)
            for bid, P in sorted(by.items()):
                D = [j for j in P if j in s1]
                b = self.blob_index[g].get(bid)
                if not D or b is None:
                    continue
                kk = min(len(P), self.kcap(g, b))
                keepers = [j for j in P if j not in s1]
                if keepers:
                    st["join_events"] += 1
                if kk <= 1:
                    cells = self._blob_cells_for_split(g, b)
                    for j in D:
                        self._assign_segment(j, cells)
                    continue
                segs = self.segments(g, b, kk)
                n = self.n_agents
                seg_d = torch.full((1, n, M), float("inf"))
                seg_sz = torch.zeros(1, n, M)
                for j in P:                                         # 구간까지 BFS / d_max, 구간 셀 수 (seg_front 차례)
                    for s_, (sc, _) in enumerate(segs):
                        seg_d[0, j, s_] = float(np.float32(self._cells_dist(j, sc)))
                        seg_sz[0, j, s_] = float(len(sc))
                same = torch.zeros(1, n, n, dtype=torch.bool)
                for j in P:
                    same[0, j, P] = True
                rem = torch.zeros(1, n, dtype=torch.bool)
                rem[0, P] = True
                used = set()
                self._stage2_ctx = {"members": sorted(P), "segs": segs, "avail": list(range(kk)), "assign": None}
                while bool(rem.any()):
                    mask = np.zeros(M, bool)
                    mask[:kk] = True
                    mask[list(used)] = False
                    if not mask.any():
                        mask[:kk] = True
                    av = torch.as_tensor(mask)[None, None].expand(1, n, M)
                    sel, claim = seg_front(same, rem, av, seg_d, seg_sz)
                    j = int(np.flatnonzero(sel[0].numpy())[0])
                    self.cur_sclaim[j] = int(claim[0, j])
                    if mask.sum() <= 1:
                        s = int(np.flatnonzero(mask)[0])
                    else:
                        s = int(sub_fn(j, mask))
                        if not (0 <= s < M and mask[s]):
                            self._replaced["explore_sub"].add(j)
                            self.mask_violation_step += 1
                            s = rule_explore_sub(self, j, mask)
                        out.add(j)
                        if j in keepers:
                            reselect.add(j)
                    used.add(s)
                    goal0 = self.agents[j].goal
                    self._assign_segment(j, segs[s][0], segs[s][1])
                    if j in keepers:                                # 재선택 통계: goal 구간 유지 / goal 변경
                        st["reselect_uavs"] += 1
                        st["reselect_kept_goal"] += int(goal0 is not None and tuple(goal0) in segs[s][0])
                        st["reselect_goal_change"] += int(self.agents[j].goal != goal0)
                    rem[0, j] = False
                    self.decision_seq.append(("s2", j))
                    self.s2_blob[j] = (g, bid)
                self._stage2_ctx = None
        return out, reselect

    def _assign_segment(self, i, cells, med=None):
        from env.role.clusters import geodesic_medoid
        a = self.agents[i]
        cells = frozenset(cells)
        a.cluster = cells
        a.cluster_medoid = (tuple(med) if med is not None else geodesic_medoid(sorted(cells))) if cells else None
        a.goal = self._segment_goal(i, cells, a.goal) if cells else None
        a.seg_start = self.time

    def _assign_rescue(self, i, ti):
        a = self.agents[i]
        a.mode, a.assigned_target, a.goal = Mode.RESCUE, ti, tuple(self.targets[ti].pos)
        a.cluster = a.cluster_medoid = None
        a.blob = None
        a.last_decision = self.time

    def _assign_return(self, i):
        a = self.agents[i]
        a.mode, a.assigned_target, a.goal = Mode.RETURN, None, tuple(self.depot)
        a.cluster = a.cluster_medoid = None
        a.blob = None
        a.last_decision = self.time

    def _return_cause(self, i, forced=False):
        """역할 결정으로 RETURN 을 고른 UAV i 의 귀환 원인 (RETURN_CAUSES): 물품 0 -> return_supply, 강제 귀환 E5 ->
        return_energy, 나머지가 모두 막힘 -> return_no_candidate, e / B <= return_energy_frac -> return_voluntary_energy,
        부분 귀환 (0 < q < q_max) -> return_partial, 그 밖 -> return_no_candidate."""
        a = self.agents[i]
        if a.capacity == 0:
            return "return_supply"
        if "5" in self.events[i]:
            return "return_energy"
        if forced:
            return "return_no_candidate"
        if self.energy_low(i):
            return "return_voluntary_energy"
        if a.capacity < a.capacity_max:
            return "return_partial"
        return "return_no_candidate"

    def _return_start(self, i, prev, cause):
        """RETURN 시작 기록 (이전 역할이 RETURN 이 아닐 때만 — 귀환 중 재선택은 세지 않음): 원인별 수 (event_stats) · 이번 step
        원인 (StepContext.return_cause)."""
        if prev is Mode.RETURN:
            return
        self.ev_stats["return_causes"][cause] += 1
        self._return_cause_now[i] = cause
        self.agents[i].return_cause = cause

    # ================================================================ 로깅 (A-6, B-8-5)

    def _log_reset(self):
        n = self.n_agents
        self.ev_log, self.uav_log = [], []
        self.ev_stats = {"events": {e: 0 for e in EVENTS + EXPLORE_EVENTS}, "redecide_uavs": 0, "role_switch": 0,
                         "goal_change": 0, "partial_return": 0,
                         "preempt_candidates": 0, "dec_intervals": [], "latch_hold": 0, "link_made": 0, "link_broken": 0,
                         "group_size": [], "nbr_bins": [0] * (len(NEIGHBOR_BINS) + 1),
                         "partial_deficits": [], "rescued_after_partial": [],
                         "role_by_cap": {c: [0, 0, 0] for c in CAP_STATES},
                         "res_redecide": {e: 0 for e in EVENTS}, "blob_dist_ratio": [],
                         "join_events": 0, "reselect_uavs": 0, "reselect_kept_goal": 0, "reselect_goal_change": 0,
                         "ev1_events": 0, "ev1_redecide": 0, "ev1_rescue": 0, "known_to_rescue": [],
                         "s1_events": 0, "s1_empty_blobs": 0, "s1_participants": 0,
                         "n_groups": [], "ev1_rescue_nearest": 0, "survivor_truncated": 0, "fpos_nodes": 0, "fpos_fallback": 0,
                         "ev4_causes": {"no_segment": 0, "rescue_invalid": 0, "exploration_complete": 0},
                         "explore_masked_decisions": 0, "forced_return_all_masked": 0,
                         "redecide_causes": {e: 0 for e in EVENTS}, "redecide_overlap": 0, "ev1_explore": 0, "ev1_merge": 0,
                         "rescue_redecide": 0, "rescue_keep": 0, "explore_redecide": 0, "explore_keep": 0,
                         "cap0_explore_choice": 0,
                         "rescue_new_decisions": 0, "concurrent_same": 0, "concurrent_cross": 0,   # _log_rescue_choice
                         "cbba_calls": 0, "cbba_rounds": [], "cbba_cap_hits": 0, "cbba_bundle_len": [],   # 합의 (CBBA)
                         "cbba_release": 0,                        # 번들 해제로 같은 step 에 다시 합의한 수 (_cbba_release)
                         "rescue_fallback": 0, "rescue_fallback_explore": 0, "rescue_fallback_return": 0,
                                                                   # role learn + rescue llf / cbba: 배정 못 받은 RESCUE -> EXPLORE / RETURN
                         "rule_unassigned": 0, "rule_unassigned_explore": 0, "rule_unassigned_return": 0,
                                                                   # 규칙 role: 배정 못 받은 RESCUE 후보 -> EXPLORE / RETURN
                         "return_causes": {c: 0 for c in RETURN_CAUSES},   # RETURN 시작 원인 (_return_start)
                         "forced_return": 0, "energy_min": [],     # 강제 귀환 (E5) 수, step 별 팀 최소 에너지 / B
                         "energy_mean": [],                        # step 별 팀 평균 에너지 / B
                         # E5 진단: 강제 귀환 때 역할 (RESCUE / EXPLORE / 그 외), E5 로 해제된 구조 목표 · 구조 목표 새 할당 수,
                         # _energy_short 에서 d_kn 이 없어 depot_dist 대체값을 쓴 수 (0 이어야 함)
                         "e5_rescue_enroute": 0, "e5_search": 0, "e5_other": 0, "rescue_wasted": 0, "rescue_assigned": 0,
                         "e5_fallback_depot_dist": 0}
        self._return_cause_now = {}                         # 이번 step RETURN 시작 원인 {UAV: 원인}
        self._partial_pending = [False] * n                 # 부분 귀환 중 (도착하면 그 뒤 구조 수 세기 시작)
        self._after_partial = [None] * n                    # 부분 귀환 충전 후 다음 충전까지 구조 수

    def _log_event(self, e, trigger, targets, group=None):
        self.ev_stats["events"][e] += 1
        if self.events_cfg["log_events"]:
            self.ev_log.append({"t": self.time, "event": e, "trigger": trigger, "group": group,
                                "targets": [int(j) for j in targets]})

    def _log_ev1(self, i, ev1):
        """이벤트 "1" 재결정 UAV 기록 (RESCUE 수 · 가장 가까운 UAV 비율은 _log_ev1_targets)."""
        if ev1:
            self._ev1_now = getattr(self, "_ev1_now", []) + [i]

    def _log_ev1_targets(self):
        """이벤트 "1" 에서 RESCUE 로 생존자를 맡은 UAV 수, 그 생존자에 그룹에서 가장 가까운 UAV 였나 (생존자가 정해진 뒤)."""
        st = self.ev_stats
        ev1 = getattr(self, "_ev1_now", [])
        if ev1:
            st["ev1_events"] += 1
            st["ev1_redecide"] += len(ev1)
            res = [i for i in ev1 if self.agents[i].mode is Mode.RESCUE and self.agents[i].assigned_target is not None]
            st["ev1_rescue"] += len(res)
            for i in res:                                          # 그 생존자에 그룹에서 가장 가까운 UAV 였나 (동률 포함)
                pos = self.targets[self.agents[i].assigned_target].pos
                st["ev1_rescue_nearest"] += int(self._dist(i, pos) <= min(self._dist(j, pos) for j in self.groups[self.comp[i]]))
        self._ev1_now = []

    def _log_role_choice(self, i, r):
        a = self.agents[i]
        self.ev_stats["role_by_cap"][cap_state(a)][r] += 1
        if ROLES[r] is Mode.RETURN and 0 < a.capacity < a.capacity_max:         # 부분 귀환 (가득 찬 RETURN = 전부 막힌 fallback)
            self.ev_stats["partial_return"] += 1
            self.ev_stats["partial_deficits"].append(int(a.capacity_max - a.capacity))
            self._partial_pending[i] = True
        elif ROLES[r] is not Mode.RETURN:
            self._partial_pending[i] = False

    def goal_token(self, i):
        a = self.agents[i]
        if a.mode is Mode.RESCUE and a.assigned_target is not None:
            return f"T{a.assigned_target}"
        if a.mode is Mode.EXPLORE and a.blob is not None:
            return f"C{a.blob}"
        if a.mode is Mode.RETURN:
            return "D"
        return "-"

    def _log_decisions(self, prev_role, prev_tok):
        for i in sorted(self._decided_now):
            self.ev_stats["redecide_uavs"] += 1
            a = self.agents[i]
            if a.mode is not prev_role[i]:
                self.ev_stats["role_switch"] += 1
                if self.events_cfg["log_events"]:
                    self.uav_log.append({"t": self.time, "uav": i, "type": "role", "old": prev_role[i].name,
                                         "new": a.mode.name})
            tok = self.goal_token(i)
            if tok != prev_tok[i]:
                self.ev_stats["goal_change"] += 1
                if self.events_cfg["log_events"]:
                    self.uav_log.append({"t": self.time, "uav": i, "type": "goal", "old": prev_tok[i], "new": tok})

    def _log_after_move(self, rescued, events_after):
        for ev in rescued:                                        # 발견 (그룹에 알려짐) -> 구조 도착 step
            t = self.targets[ev.target]
            if t.discovered_at is not None:
                self.ev_stats["known_to_rescue"].append(self.time - t.discovered_at)
        for ev in rescued:
            if self._after_partial[ev.agent] is not None:
                self._after_partial[ev.agent] += 1
        for i, e in enumerate(events_after):
            if "3" in e:                                          # 충전 완료 (Return 완료)
                if self._after_partial[i] is not None:
                    self.ev_stats["rescued_after_partial"].append(self._after_partial[i])
                    self._after_partial[i] = None
                if self._partial_pending[i]:
                    self._after_partial[i] = 0
                    self._partial_pending[i] = False

    def event_summary(self):
        """에피소드 통계 (info["event_stats"]): 종류별 횟수, 재결정 원인 (UAV 단위, 겹침), 이벤트 "1" 원인 (탐색 발견 / 통신 병합),
        같은 목표 재선택 비율 (rescue / explore keep rate), 재결정 · 역할 전환 · 목표 변경, 결정 간격 분포, 부분 귀환,
        RESCUE 재결정 원인, 용량 0 EXPLORE 선택 수, 고른 덩어리 거리 비 (고른 / 가장 가까운, 각 BFS + 1), EXPLORE step 당 새 관측 셀."""
        st = self.ev_stats
        after = st["rescued_after_partial"] + [c for c in self._after_partial if c is not None]
        nb = np.asarray(st["nbr_bins"], float)
        out = {"preempt_candidates": st["preempt_candidates"],
               "dec_interval": float(np.mean(st["dec_intervals"])) if st["dec_intervals"] else float("nan"),
               "latch_hold": st["latch_hold"], "link_made": st["link_made"], "link_broken": st["link_broken"],
               "group_size": float(np.mean(st["group_size"])) if st["group_size"] else float("nan"),
               "n_groups": float(np.mean(st["n_groups"])) if st["n_groups"] else float("nan"),
               "ev1_rescue_nearest": st["ev1_rescue_nearest"] / st["ev1_rescue"] if st["ev1_rescue"] else float("nan"),
               "survivor_truncated": st["survivor_truncated"],
               "fpos_nodes": st["fpos_nodes"], "fpos_fallback": st["fpos_fallback"],   # F 노드 수 / 대표 셀 r(C_k) fallback 수 (에피소드 합)
               "ev4_causes": dict(st["ev4_causes"]), "explore_masked_decisions": st["explore_masked_decisions"],
               "redecide_causes": dict(st["redecide_causes"]), "redecide_overlap": st["redecide_overlap"],
               "ev1_explore": st["ev1_explore"], "ev1_merge": st["ev1_merge"],
               "rescue_keep_rate": st["rescue_keep"] / st["rescue_redecide"] if st["rescue_redecide"] else float("nan"),
               "explore_keep_rate": st["explore_keep"] / st["explore_redecide"] if st["explore_redecide"] else float("nan"),
               "rescue_keep": st["rescue_keep"], "rescue_redecide": st["rescue_redecide"],
               "explore_keep": st["explore_keep"], "explore_redecide": st["explore_redecide"],
               "cap0_explore_choice": st["cap0_explore_choice"],
               "dec_interval_hist": np.bincount(np.searchsorted(DEC_INTERVAL_BINS, st["dec_intervals"], side="left"),
                                                minlength=len(DEC_INTERVAL_BINS) + 1).tolist(),
               "forced_return_all_masked": st["forced_return_all_masked"],
               "nbr_dist_hist": (nb / max(1.0, nb.sum())).tolist(),
               "events": dict(st["events"]), "redecide_uavs": st["redecide_uavs"], "role_switch": st["role_switch"],
               "goal_change": st["goal_change"],
               "partial_return": st["partial_return"], "partial_deficits": list(st["partial_deficits"]),
               "rescued_after_partial": after,
               "role_by_cap": {c: list(v) for c, v in st["role_by_cap"].items()},
               "rescue_redecide_causes": dict(st["res_redecide"]),
               "blob_dist_ratio": float(np.mean(st["blob_dist_ratio"])) if st["blob_dist_ratio"] else float("nan"),
               "join_events": st["join_events"], "reselect_uavs": st["reselect_uavs"],
               "reselect_kept_goal": st["reselect_kept_goal"] / st["reselect_uavs"] if st["reselect_uavs"] else float("nan"),
               "reselect_goal_change": st["reselect_goal_change"],
               "s1_empty_blobs": st["s1_empty_blobs"] / st["s1_events"] if st["s1_events"] else float("nan"),
               "s1_participants": st["s1_participants"] / st["s1_events"] if st["s1_events"] else float("nan"),
               "ev1_redecide": st["ev1_redecide"] / st["ev1_events"] if st["ev1_events"] else float("nan"),
               "ev1_rescue": st["ev1_rescue"] / st["ev1_events"] if st["ev1_events"] else float("nan"),
               "known_to_rescue": float(np.mean(st["known_to_rescue"])) if st["known_to_rescue"] else float("nan"),
               "cbba_calls": st["cbba_calls"], "cbba_cap_hits": st["cbba_cap_hits"],
               "cbba_rounds_mean": float(np.mean(st["cbba_rounds"])) if st["cbba_rounds"] else float("nan"),
               "cbba_rounds_max": int(max(st["cbba_rounds"])) if st["cbba_rounds"] else 0,
               "cbba_bundle_len": float(np.mean(st["cbba_bundle_len"])) if st["cbba_bundle_len"] else float("nan"),
               "cbba_release": st["cbba_release"], "rescue_fallback": st["rescue_fallback"],
               "rescue_fallback_explore": st["rescue_fallback_explore"], "rescue_fallback_return": st["rescue_fallback_return"],
               "rule_unassigned": st["rule_unassigned"], "rule_unassigned_explore": st["rule_unassigned_explore"],
               "rule_unassigned_return": st["rule_unassigned_return"],
               "return_causes": dict(st["return_causes"]),          # RETURN 시작 원인별 수 (RETURN_CAUSES)
               "forced_return": st["forced_return"],                # 강제 귀환 (E5) 수
               "energy_depleted": self.energy_depleted,             # e < 0 이 된 UAV-step (0 이어야 함)
               "e5_rescue_enroute": st["e5_rescue_enroute"], "e5_search": st["e5_search"], "e5_other": st["e5_other"],
               "rescue_wasted": st["rescue_wasted"], "rescue_assigned": st["rescue_assigned"],
               "rescue_wasted_rate": st["rescue_wasted"] / st["rescue_assigned"] if st["rescue_assigned"] else float("nan"),
               "e5_fallback_depot_dist": st["e5_fallback_depot_dist"],
               "charges_per_uav": float(np.mean([a.charges for a in self.agents])),   # UAV 당 충전 (depot 도착) 횟수
               "energy_mean": float(np.mean(st["energy_mean"])) if st["energy_mean"] else float("nan"),   # step 평균 팀 에너지 / B
               "energy_min": float(np.min(st["energy_min"])) if st["energy_min"] else float("nan"),       # 에피소드 최소 에너지 / B
               **{f"layout_{k}": v for k, v in self.layout_info.items()}}   # 조난자 배치 (layout, K, σ, ρ_bg)
        return out

    def _write_log(self, summary):
        d = self.events_cfg.get("log_dir")
        if not d or not self.events_cfg["log_events"]:
            return
        os.makedirs(d, exist_ok=True)
        tag = self.episode_tag if self.episode_tag is not None else id(self)
        with open(os.path.join(d, f"episode_{tag}.json"), "w") as f:
            json.dump({"events": self.ev_log, "uav": self.uav_log, "stats": summary}, f)

    # ================================================================ step

    def step(self, decider=None):
        """모델 없는 실행: decider = role / rescue / explore (/ explore_sub) (sim, i, mask) 를 가진 객체 (없으면 RuleDecider).
        decider 는 learn 인 구성요소에만 (role learn 이면 role 도 — 규칙 role 은 _rule_role) 쓰고, utility / minpos 탐색은 그 규칙 (EXPLORE_RULES), llf / cbba 구조는
        역할 단계 뒤 할당 (_assign_pending). 결정 순서는 _decide 가 정한다."""
        decider = decider or RuleDecider()
        sub = getattr(decider, "explore_sub", None) or (lambda sim, i, m: rule_explore_sub(sim, i, m))
        pm = self.head_mode
        explore = (lambda i, m: decider.explore(self, i, m)) if pm["explore"] == "learn" else \
            (lambda i, m: EXPLORE_RULES[pm["explore"]](self, i, m))
        return self._step_role(lambda i, m: decider.role(self, i, m),
                               lambda i, m: decider.rescue(self, i, m),
                               explore,
                               lambda i, m: sub(self, i, m))

    def step_explicit(self, actions):
        """actions = dict(role, task) 각 (N,) — task = task (하위 할당) 행동 (0 .. s_max - 1 = S 노드 생존자, s_max .. s_max + k_max - 1
        = F 노드 덩어리). 결정이 필요 없는 UAV 의 값은 무시. 모델이 순차 디코딩한 결과를 그대로 적용. RESCUE 인데 F 를 /
        EXPLORE 인데 S 를 가리키면 마스크 위반 (대체 규칙). utility / minpos 탐색 · 2 단계 (거리 Hungarian) 는 규칙, llf / cbba
        구조는 역할 단계 뒤 할당 (_decide — 그때 task 는 쓰지 않는다).
        info <role|rescue|explore>_train = 결정을 했고 모델 출력 그대로 실행 (같은 목표 재선택은 결정 아님 — fallback 으로 바뀐 RESCUE
        도 role 표본은 모델 출력 그대로)."""
        n, S = self.n_agents, self.s_max
        role = np.asarray(actions.get("role", np.zeros(n))).reshape(-1)
        task = np.asarray(actions.get("task", np.zeros(n))).reshape(-1).astype(int)
        arr = {"role": role, "rescue": np.where(task < S, task, -1), "explore": np.where(task >= S, task - S, -1)}
        keys = HEADS + ("explore_sub",)
        first = {h: set() for h in keys}
        self._ruled = {h: set() for h in keys}
        self._replaced = {h: set() for h in keys}

        def pick(kind, fallback, learned):
            """결정 종류 kind 의 선택 함수: learn 이고 그 UAV 의 첫 선택이면 모델 행동, 아니면 (learn 아님 · 마스크 위반으로 다시
            묻는 경우) 대체 규칙 fallback (rule_role / rule_rescue / 탐색 규칙 / rule_explore_sub)."""
            def f(i, m):
                if not learned or i in first[kind]:
                    self._ruled[kind].add(i)
                    return fallback(self, i, m)
                first[kind].add(i)
                return int(arr[kind][i])
            return f
        pm = self.head_mode
        done, info = self._step_role(pick("role", rule_role, True),
                                     pick("rescue", rule_rescue, pm["rescue"] == "learn"),
                                     pick("explore", EXPLORE_RULES.get(pm["explore"], rule_explore), pm["explore"] == "learn"),
                                     pick("explore_sub", rule_explore_sub, False))
        # 학습 마스크: 결정을 실제로 했고 그 행동이 모델 출력 그대로 최종 실행된 경우만 1 (explore = 1 단계만)
        for h in HEADS:
            ok = set(first[h]) - self._ruled[h] - self._replaced[h]
            info[f"{h}_train"] = [float(info[f"{h}_valid"][i] > 0 and i in ok) for i in range(self.n_agents)]
        return done, info

    def _step_role(self, role_fn, rescue_fn, explore_fn, sub_fn):
        n = self.n_agents
        self.mask_violation_step = 0
        self._return_cause_now = {}
        events_now = [set(e) for e in self.events]
        for i, e in enumerate(events_now):
            if e:
                self.last_event[i] = (self.time, sorted(e))
        for e in events_now:
            for k in e:
                self.event_totals[k] += 1
        prev_role = [a.mode for a in self.agents]
        prev_tok = [self.goal_token(i) for i in range(n)]

        # ---- 결정 ----
        role_valid, sub_valid, redecide, violations = self._decide(role_fn, rescue_fn, explore_fn, sub_fn)
        violations += self.mask_violation_step
        self.decided_role = role_valid
        self.redecide_total += redecide
        self.mask_violation_total += violations
        self._log_decisions(prev_role, prev_tok)
        chosen_mode = [a.mode for a in self.agents]
        chosen_target = [a.assigned_target for a in self.agents]
        switched = sum(1 for i in range(n) if chosen_mode[i] is not prev_role[i])
        self.stats["role_switch"] += switched
        for i in range(n):
            if chosen_mode[i] is not prev_role[i]:
                self.agents[i].role_since = self.time

        # ---- 이동 (BFS 다음 칸 / RETURN 은 d_kn 경로) + 강제 귀환 (E5) + 에너지 소모 ----
        idle_no_goal = sum(1 for a in self.agents if a.alive and a.goal is None)   # 결정 후에도 목표가 없는 UAV
        prev_pos = [a.pos for a in self.agents]
        self._forced_now = set()
        for i, a in enumerate(self.agents):
            a.prev_pos = a.pos
            if not a.alive:
                continue
            nxt = self.next_cell(i)
            if a.mode is not Mode.RETURN and self._energy_short(i, nxt):    # 강제 귀환 (E5): 다음 셀로 가지 않고 귀환 시작
                self._force_return(i)
                chosen_mode[i], chosen_target[i] = Mode.RETURN, None
                nxt = self.next_cell(i)
            if nxt != a.pos:
                act = Robot.ACTIONS[Robot.MOVES.index((nxt[0] - a.pos[0], nxt[1] - a.pos[1]))]
                a.move(act, self.obstacles, self.rows, self.cols)   # 미탐색이 실제 장애물이었으면 제자리
            a.energy -= self.drain
            if a.energy < 0:                                    # 명제상 0 — 고갈 수만 세고 경고
                self.energy_depleted += 1
                import warnings
                warnings.warn(f"energy depleted: UAV {i} e={a.energy} t={self.time} pos={a.pos}")
        cells = {}
        for a in self.agents:
            if a.pos != self.depot:
                cells[a.pos] = cells.get(a.pos, 0) + 1
        same_cell = sum(1 for v in cells.values() if v >= 2)
        self.same_cell_total += same_cell

        # ---- 시간 진행 + 센싱 / 병합 / 발견 / 구조 / 재보충 / 마감 ----
        ctx = StepContext(time=self.time, n_agents=n)
        was_discovered = [t.discovered for t in self.targets]
        prev_state = [(a.mode, a.blob, a.cluster) for a in self.agents]
        prev_seg = [a.cluster for a in self.agents]
        prev_med = [a.cluster_medoid for a in self.agents]
        self.time += 1
        self.tm_dec = self.tm.cut()                           # 이번 step 결정 (act + _decide) 의 단계 시간
        with self.tm.window_("belief"):                       # 다음 결정 준비 (센싱 · 병합 -> 거리 -> 덩어리 -> 이벤트) — tm_pre
            self.knowledge.update(self.active_target_positions())
            with self.tm.section("skip"):                     # 시뮬레이션 (발견 · 구조 · 재보급 + 충전 · 만료)
                self._update_discovery()
                rescued = self._process_rescues()
                self._process_refill(ctx)
                expired = self._process_deadlines()
                ens = [a.energy / max(1, a.energy_max) for a in self.agents]
                self.ev_stats["energy_min"].append(float(min(ens)))
                self.ev_stats["energy_mean"].append(float(np.mean(ens)))
            self.beliefs.update(self, self.knowledge.last_visible)
            newly_found = [ti for ti, was in enumerate(was_discovered) if not was and self.targets[ti].discovered]

            # ---- 다음 결정 준비: 덩어리 / 구간 / Role 이벤트 / Explore 이벤트 ----
            self._prepare_role()
            exhausted = self._explore_after_update(prev_state, prev_seg, prev_med)
            rescued_by = {ev.agent for ev in rescued}
            self.last_events = events_now
            self.events = self._collect_events(prev_pos, rescued_by, exhausted)
            with self.tm.section("skip"):
                self._log_after_move(rescued, self.events)
            self._set_decide_order()
            with self.tm.section("skip"):
                self._comm_stats()
        self.tm_pre = self.tm.cut()
        self.step_log = [f"t{self.time - 1:>3} blob " + s for s in self.blob_events]

        # ---- 보상 ----
        done = self._is_done()
        rew = self.role_rewards(rescued, expired, done, chosen_mode=chosen_mode, newly_found=newly_found,
                                chosen_target=chosen_target)
        keep_e = getattr(self, "_explore_keep_now", set())
        keep_r = {i for i in self._decided_now if chosen_mode[i] is Mode.RESCUE and not sub_valid["rescue"][i]}

        # ---- info ----
        exp_valid = [bool(sub_valid["explore_s1"][i]) for i in range(n)]       # explore 결정 = 1 단계 (2 단계는 Hungarian)
        in_res = [chosen_mode[i] is Mode.RESCUE and chosen_target[i] is not None for i in range(n)]
        ev_counts = {k: sum(1 for e in events_now if k in e) for k in EVENTS}
        ev_counts["split"] = len(self._split_groups)
        ev_counts["merge"] = len(self._merged)
        m_list = [len(self.assignees(g, b.id)) for g, sl in enumerate(self.group_clusters) for b in sl]
        m_list = [m for m in m_list if m > 0]
        info = self._info(rescued, expired)
        info.update({
            "reward_role": rew["role"], "reward_rescue": rew["rescue"], "reward_explore": rew["explore"],
            "role_valid": [float(v) for v in role_valid],
            "rescue_valid": [float(v) for v in sub_valid["rescue"]],
            "explore_valid": [float(v) for v in exp_valid],
            "explore_valid_s1": [float(v) for v in sub_valid["explore_s1_all"]],   # 1 단계를 한 UAV 전원 (같은 덩어리 유지 포함)
            "explore_reselect": [float(v) for v in sub_valid["explore_reselect"]],      # stage-2-only 재선택 (기존 배정자)
            "omega_mean": self.last_omega,                       # UAV 평균 그룹 연결도 ω^g (그래프용)
            "task_switch": [float(v) for v in self._ts_step],    # 이번 step 자발적 목표 전환 (task penalty)
            "dup_chase": [float(v) for v in self._dup_step],     # 이번 step 중복 추격 penalty (0 없음 / 1 (A) 구조됨 / 2 (B) 짐)
            "rescue_keep": [float(i in keep_r) for i in range(n)],     # 재결정에서 같은 생존자 유지 (표본 아님)
            "explore_keep": [float(i in keep_e) for i in range(n)],    # 재결정에서 같은 덩어리 유지 (표본 아님)
            "in_rescue_seg": [float(v) for v in in_res],                 # 이번 step RESCUE (배정 생존자 있음)
            "role": [a.mode.value for a in self.agents],
            "events": ev_counts,
            "redecide": redecide, "mask_violations": violations,
            "fpos_nodes": int(getattr(self, "_fpos_last", {}).get("nodes", 0)),        # 이번 step 결정 관측의 F 노드 수 (UAV 합)
            "fpos_fallback": int(getattr(self, "_fpos_last", {}).get("fallback", 0)),  # 그중 도달 가능 셀이 없어 대표 셀 r(C_k) 를 쓴 수
            "rescue_conflict_cross": float(self._cross_group_conflict()),
            "group_size_mean": float(np.mean([1 + self.knowledge.reach[i].sum() for i in range(n)])),
            "cap0": sum(1 for a in self.agents if a.capacity == 0),
            "same_cell_total": self.same_cell_total,
            "idle_no_goal": idle_no_goal,
            "m_mean": float(np.mean(m_list)) if m_list else 0.0,
            "energy": [float(a.energy) for a in self.agents],                    # 이번 step 끝 UAV 별 에너지 e^i
            "forced_return": [float(i in self._forced_now) for i in range(n)],   # 이번 step 강제 귀환 (E5)
            "return_cause": [self._return_cause_now.get(i) for i in range(n)],   # 이번 step RETURN 시작 원인 (없으면 None)
            "energy_depleted": self.energy_depleted,                             # 에피소드 누적 e < 0 UAV-step (0 이어야 함)
        })
        if done:                                          # 에피소드 통계 (콜백 / 평가) — 끝 step 에만 싣는다
            info["explore_stats"] = dict(self.stats, seg_life=list(self.stats["seg_life"]))
            summary = self.event_summary()
            summary["rewards"] = self.reward_summary()
            info["event_stats"] = summary
            self._write_log(summary)
        ctx.chosen_mode, ctx.chosen_target = chosen_mode, chosen_target
        ctx.free_choice = list(role_valid)
        ctx.rescued_now, ctx.expired_now = rescued, expired
        ctx.newly_discovered_targets = newly_found
        ctx.modes = [a.mode for a in self.agents]
        ctx.assigned_target = [a.assigned_target for a in self.agents]
        ctx.energy = [int(a.energy) for a in self.agents]
        ctx.forced_return = [i in self._forced_now for i in range(n)]
        ctx.return_cause = [self._return_cause_now.get(i) for i in range(n)]
        self.last_ctx = ctx
        if self.recorder is not None:
            self.recorder.on_step(self, ctx, info)
        return done, info

    def next_cell(self, i):
        """이번 step UAV i 의 다음 셀 (계획 경로): RETURN 이면 d_kn 장의 depot 쪽 다음 칸 (도달 불가면 기존 BFS 경로), 아니면 목표점까지
        BFS 경로의 다음 칸, 목표가 없거나 도착했으면 현재 셀."""
        a = self.agents[i]
        if a.goal is None or a.pos == a.goal:
            return a.pos
        if a.mode is Mode.RETURN:
            par = self.kn_parent[self.comp[i]]
            k = int(par[a.pos[0] * self.cols + a.pos[1]])
            if k >= 0:
                return divmod(k, self.cols)
        path = path_to(self.parents[i], a.pos, a.goal, self.cols)
        return a.pos if path is None or len(path) < 2 else tuple(path[1])

    def _energy_short(self, i, nxt):
        """강제 귀환 조건 e^i_t - drain < drain · d_kn(p') (p' = 다음 셀, 미관측이면 d_kn(p) + 1, 그것도 없으면 기존 BFS depot 거리)."""
        a = self.agents[i]
        d = self.d_kn(i, nxt)
        if d is None:
            d0 = self.d_kn(i)
            if d0 is not None:
                d = d0 + 1
            else:                                               # 안전장치 (d_kn 둘 다 없음) — 횟수 e5_fallback_depot_dist (0 이어야 함)
                self.ev_stats["e5_fallback_depot_dist"] += 1
                d = self.depot_dist(i, nxt) or 0
        return a.energy - self.drain < self.drain * d

    def _force_return(self, i):
        """강제 귀환 (E5): RETURN 으로 바꿔 d_kn 경로로 (맡던 생존자 claim · CBBA 번들 해제 — 다시 할당 가능), depot 도착까지
        다른 재결정 원인 제외 (a.forced_return), 다음 step 재결정 원인 "5"."""
        a = self.agents[i]
        prev = a.mode
        st = self.ev_stats
        if prev is Mode.RESCUE:                                 # E5 진단: 그때 역할 (RESCUE = 목표 생존자로 가던 중)
            st["e5_rescue_enroute"] += 1
            st["rescue_wasted"] += int(a.assigned_target is not None)   # 구조 못 하고 해제된 구조 목표
        elif prev is Mode.EXPLORE:
            st["e5_search"] += 1
        else:
            st["e5_other"] += 1
        self._role_transition(i, prev, Mode.RETURN, prev_allowed=False)
        self._return_start(i, prev, "return_energy")
        self._assign_return(i)
        self.bundle[i] = []
        a.forced_return = True
        self._forced_now.add(i)
        self.ev_stats["forced_return"] += 1

    def return_path(self, i):
        """UAV i 의 d_kn 귀환 경로 [(r, c), ...] (현재 위치 포함, depot 까지 — 시각화). 도달 불가면 None."""
        par = self.kn_parent[self.comp[i]]
        c = self.agents[i].pos
        out = [c]
        while c != self.depot:
            k = int(par[c[0] * self.cols + c[1]])
            if k < 0:
                return None
            c = divmod(k, self.cols)
            out.append(c)
        return out

    def _cross_group_conflict(self):
        """서로 다른 통신 그룹의 UAV 가 같은 조난자를 쫓고 있는가 (서로 몰라서 생기는 중복)."""
        by = {}
        for i, a in enumerate(self.agents):
            if a.mode is Mode.RESCUE and a.assigned_target is not None:
                by.setdefault(a.assigned_target, set()).add(self.comp[i])
        return any(len(g) > 1 for g in by.values())

    def map_features(self, i):
        """critic role_group 의 지도 특징 3 개 (UAV i 의 그룹 공유 지도 기준) — 원래 단위 (칸 수). 도달 불가 / 없음 = None.
        덩어리 값은 추정 담당 셀을 뺀 셀 기준: nearest_cluster_dist = 덩어리마다 가장 가까운 셀 (blob_dist) 까지 BFS 의 최솟값,
        largest_cluster_size = 가장 큰 셀 수, depot_dist = 귀환 거리 d_kn(p_i, p_dep)."""
        cl = self.clusters_of(i)
        near = [d for d in (self.blob_dist(i, c) for c in cl) if d is not None]
        return {"nearest_cluster_dist": min(near) if near else None,
                "largest_cluster_size": max((len(self._blob_cells_for_split(self.comp[i], c)) for c in cl), default=0),
                "depot_dist": self.d_kn(i)}                     # 귀환 거리 d_kn (관측된 free 셀만)

    # ================================================================ 보상

    def _reward_reset(self):
        n = self.n_agents
        self._sw_pending = [0.0] * n                  # 이번 step 자발적 역할 전환 (role 보상 -w_sw / N_T)
        self._ts_pending = [0.0] * n                  # 이번 step 자발적 목표 전환 (task 보상 -w_ts / N_T)
        self._ts_step = [0.0] * n                     # 직전 보상 step 의 목표 전환 (info task_switch)
        self._dup_step = [0] * n                      # 직전 보상 step 의 중복 추격 (0 없음 / 1 (A) / 2 (B), _dup_chase)
        self._true_field = {}                         # 생존자 -> 실제 지도 BFS 장 (_dup_chase, 에피소드 동안 캐시 — 지도 고정)
        self._explore_seen_all = [False] * n          # 그룹 belief 발견 수가 N_T 에 도달한 것을 이미 겪었나 (이벤트 "4")
        self.last_discover = 0.0                      # 이번 step 늦지 않은 발견 보상 (점검용)
        self.rw = {k: np.zeros(n) for k in REWARD_ITEMS}
        self.rw_stats = {"sw_forced": 0, "sw_voluntary_periodic": 0, "sw_voluntary_ev1": 0,
                         "return_start_cap": [], "dup_steps": 0, "dup_steps_A": 0, "dup_steps_B": 0,
                         "discovered": 0, "discovered_timely": 0, "c_real": [],
                         "task_switch": 0, "found_expire": 0}

    def _role_transition(self, i, prev, new, prev_allowed):
        """역할 전환 기록 (t = 0 의 첫 역할 배정은 전환 아님). 자발적 = 재결정 원인이 VOLUNTARY_CAUSES (periodic / "1") 뿐 ·
        이전 역할이 이번 role_mask 에서 허용 — 이번 step role 보상에 -w_sw / N_T (_sw_pending), 원인별 (periodic / "1",
        둘 다면 "1") 수. 나머지는 강제 전환.
        새로 RETURN 을 시작하면 그 시점 남은 용량을 기록 (귀환 시작 용량 분포)."""
        if new is prev or self.time == 0:
            return
        st = self.rw_stats
        if new is Mode.RETURN:
            st["return_start_cap"].append(int(self.agents[i].capacity))
        ev = set(self.events[i])
        forced = not (ev and ev <= VOLUNTARY_CAUSES and prev_allowed)
        if forced:
            st["sw_forced"] += 1
        else:
            st["sw_voluntary_ev1" if "1" in ev else "sw_voluntary_periodic"] += 1
            self._sw_pending[i] = 1.0

    def real_connectivity(self):
        """실제 연결성 C_t: 팀 전체 활동 UAV (역할 무관, depot 포함) 의 현재 위치로 pair_connectivity (진단 로그 conn/real_mean — 보상에는 쓰지 않음)."""
        G = [l for l, a in enumerate(self.agents) if a.alive]
        return pair_connectivity([self.agents[l].pos for l in G], [self.agents[l].comm_range for l in G])

    def group_discovered(self, g):
        """그룹 g 의 belief 발견 수 |D_g|, D_i = {m : known_free[i][m.pos]} ∪ beliefs.rescued[i] — 멤버 지도에 들어온 생존자 (구조 ·
        만료 포함, 미발견 상태로 만료된 생존자도 그 칸을 보면 센다) 또는 구조됨을 아는 생존자 (step 내 캐시). 전역 발견
        (Target.discovered) 은 보지 않는다."""
        key = ("discovered", g)
        if key not in self._pair_cache:
            members = self.groups[g]
            self._pair_cache[key] = sum(1 for ti, t in enumerate(self.targets) if
                                        any(self.knowledge.known_free[j][t.pos] for j in members) or
                                        any(ti in self.beliefs.rescued[j] for j in members))
        return self._pair_cache[key]

    def exploration_complete(self, g):
        """그룹 g 가 모든 생존자를 발견했다고 아는가 (belief 발견 수 = N_T) — EXPLORE 마스크 / 이벤트 "4"."""
        return len(self.targets) > 0 and self.group_discovered(g) >= len(self.targets)

    def true_dist(self, ti, pos):
        """실제 지도 (정답 장애물 self.obstacles, 그룹 belief 아님) 에서 생존자 ti 와 pos 사이 BFS 거리 (8-연결, 도달 불가 None).
        생존자마다 bfs_field 한 번 (mc_evaluation/upper_bound.py bounds 와 같은 함수 · 같은 지도) — 지도는 에피소드 동안 고정이므로
        에피소드 동안 캐시 (_true_field, reset 때 비움)."""
        f = self._true_field.get(ti)
        if f is None:
            f = self._true_field[ti] = bfs_field(tuple(self.targets[ti].pos), self.obstacles, self.rows, self.cols)[0]
        d = int(f[pos])
        return None if d < 0 else d

    def _dup_chase(self, chosen_mode, chosen_target, rescued):
        """중복 추격 판정 (학습 보상 전용 — 전역 정보, CTDE). 이동 · 구조 처리 뒤, step 의 보상 계산 시점. UAV i 가 이번 step RESCUE
        이고 실제로 향한 생존자 m = chosen_target[i] 가 있을 때 (그 step 에 구조를 완료한 UAV 는 제외):
          (A) m 이 이미 다른 UAV 에게 구조됨 (rescued_by != i)                                                -> 1
          (B) 그 밖에, 같은 m 을 향한 다른 RESCUE UAV j (그룹 무관, alive) 가 실제 지도 BFS 로 더 가까움 (지금 위치 기준,
              d_true(j, m) < d_true(i, m), 같으면 번호 큰 쪽이 짐, 도달 불가 = 무한대)                      -> 2
        반환 (N,) 0 / 1 / 2. 실제 지도 BFS 는 (B) 후보 (같은 m 을 향한 UAV 2 대 이상) 가 있을 때만 계산한다."""
        n = self.n_agents
        out = [0] * n
        done_by = {ev.agent for ev in rescued}
        by = {}
        for i, a in enumerate(self.agents):
            if a.alive and chosen_mode[i] is Mode.RESCUE and chosen_target[i] is not None:
                by.setdefault(chosen_target[i], []).append(i)
        inf = float("inf")
        for m, P in by.items():
            t = self.targets[m]
            live = [i for i in P if i not in done_by]
            if t.rescued_at is not None:
                for i in live:
                    if t.rescued_by != i:
                        out[i] = 1
                continue
            if len(P) < 2:
                continue
            d = {i: self.true_dist(m, self.agents[i].pos) for i in P}
            key = {i: (inf if d[i] is None else d[i], i) for i in P}
            best = min(P, key=key.get)
            for i in live:
                if i != best:
                    out[i] = 2
        st = self.rw_stats
        st["dup_steps_A"] += sum(1 for v in out if v == 1)
        st["dup_steps_B"] += sum(1 for v in out if v == 2)
        st["dup_steps"] = st["dup_steps_A"] + st["dup_steps_B"]
        return out

    def _goal_valid(self, i):
        """지금 목표가 아직 유효한가 (결정 전, 목표 전환 판정): RESCUE = 생존자가 _target_invalid 가 아님 (구조 · 만료 · 도달
        불가 · 그룹 내 충돌 패배 아님), EXPLORE = 소속 덩어리가 그룹 덩어리 목록에 있음 (소멸 아님). 그 외 False."""
        a = self.agents[i]
        if not a.alive:
            return False
        if a.mode is Mode.RESCUE:
            return a.assigned_target is not None and not self._target_invalid(i, a.assigned_target)
        if a.mode is Mode.EXPLORE:
            return a.blob is not None and a.blob in self.blob_index[self.comp[i]]
        return False

    def _task_switches(self, role_valid):
        """자발적 목표 전환 (task 보상 -w_ts / N_T, 결정 step 1 회): 재결정에서 이전과 같은 역할 (RESCUE -> RESCUE /
        EXPLORE -> EXPLORE) 을 골랐고, 이전 목표가 유효하며 (_goal_valid, 결정 전), 재결정 원인에 "2" · "3" · "4" (목표 완료 ·
        무효) 가 없는데 다른 목표를 고름. 덩어리는 계열 (root_blob: 쪼개져 나온 덩어리 = 같은 목표) 로 비교."""
        for i in range(self.n_agents):
            if not role_valid[i] or not self._prev_goal_valid.get(i) or self.events[i] & INVALIDATING:
                continue
            pm, pt, pb = self._prev_goal[i]
            a = self.agents[i]
            if a.mode is not pm:
                continue
            if pm is Mode.RESCUE:
                changed = a.assigned_target is not None and a.assigned_target != pt
            elif pm is Mode.EXPLORE:
                changed = a.blob is not None and self.root_blob(a.blob) != self.root_blob(pb)
            else:
                changed = False
            if changed:
                self._ts_pending[i] = 1.0
                self.rw_stats["task_switch"] += 1

    def group_connectivity(self):
        """ω^g_{i,t} = (|U_{i,t}| - 1) / (|U| - 1) (N,) — U_{i,t} = i 의 통신 그룹 (belief 병합 범위, n-hop · hysteresis 포함),
        |U| = UAV 수 (1 대면 0). GNN 그룹 context omega_group · 행동 곡선 공통."""
        n = self.n_agents
        if n <= 1:
            return [0.0] * n
        return [(len(self.groups[self.comp[i]]) - 1) / (n - 1) for i in range(n)]

    def role_rewards(self, rescued, expired, done=False, chosen_mode=None, newly_found=None, chosen_target=None):
        """네트워크별 보상 (N,) + 항목별 기록 (self.rw). step 갱신 (이동 -> 센싱 -> 발견 -> 구조 -> 재보충 -> 만료) 이 끝난 상태로 계산.
        role    (|ΔR_t| - w_x |ΔE_t|) / N_T + 늦지 않은 발견 보상 (팀 공통, discover_reward, SMDP)
                - (w_sw / N_T) 1[이번 step 자발적 역할 전환] (개인).
        rescue / explore  task_rewards (매 step, UAV 별) 을 그 step 역할로 나눈 것. chosen_mode = 이번 step 역할 (결정 후),
                newly_found = 이번 step 팀 전체 기준으로 처음 발견된 생존자 (role 발견 보상), chosen_target = 이번 step 실제로
                향한 생존자 (중복 추격 _dup_chase, None 이면 지금 assigned_target)."""
        rc, n, n_t = self.rewards_cfg, self.n_agents, max(1, len(self.targets))
        n_x = len(expired)
        if done and rc["role"]["terminal_unrescued_as_expired"]:
            n_x += sum(1 for t in self.targets if t.active)
        team = (len(rescued) - float(rc["role"]["w_x"]) * n_x) / n_t
        self.rw_stats["c_real"].append(self.real_connectivity())          # 진단 로그 (보상 아님)
        disc = self.discover_reward(newly_found or [])
        switch = [-float(rc["role"]["w_sw"]) / n_t * self._sw_pending[i] for i in range(n)]
        role = [team + disc + switch[i] for i in range(n)]
        om = self.group_connectivity()
        self.last_omega = float(np.mean(om)) if n else 0.0          # 팀 평균 그룹 연결도 ω^g (info omega_mean)
        cm = chosen_mode or [a.mode for a in self.agents]
        ct = chosen_target if chosen_target is not None else [a.assigned_target for a in self.agents]
        self._dup_step = self._dup_chase(cm, ct, rescued)
        terms = self.task_rewards(rescued, expired, cm)
        task = [float(sum(terms[k][i] for k in TASK_ITEMS)) for i in range(n)]
        self.rw["role_team"] += team
        self.rw["role_discover"] += disc
        self.rw["role_switch"] += np.asarray(switch)
        for k in TASK_ITEMS:
            self.rw[k] += terms[k]
        self._ts_step = list(self._ts_pending)
        self._sw_pending, self._ts_pending = [0.0] * n, [0.0] * n
        return {"role": role,                                        # task 보상은 그 step 역할 (결정 후) 로 나눔 (RETURN = 0)
                "rescue": [task[i] if cm[i] is Mode.RESCUE else 0.0 for i in range(n)],
                "explore": [task[i] if cm[i] is Mode.EXPLORE else 0.0 for i in range(n)]}

    def task_global(self):
        """전역 진행 상태 (실제 환경, step 갱신 후): (미발견 비율 |S \ F| / (N_T - |E \ F|) (분모 0 이면 0, 미발견 만료가 많으면
        1 을 넘을 수 있음 — 보상은 이 값 그대로, critic 입력 critic_task_global 은 [0, 1] 로 자름), 대기 비율 |F \ (R ∪ E)| / N_T,
        발견 후 미구조 만료 판정용 F 여부 목록). task 보상 · task critic 전역 입력 공통."""
        n_t = len(self.targets)
        found = [t.discovered for t in self.targets]
        undisc = sum(1 for f in found if not f)
        lost = sum(1 for t, f in zip(self.targets, found) if not f and t.expired_at is not None)
        wait = sum(1 for t, f in zip(self.targets, found) if f and t.active)
        den = n_t - lost
        return (undisc / den if den > 0 else 0.0), (wait / n_t if n_t else 0.0), found

    def task_rewards(self, rescued, expired, chosen_mode):
        """task 보상 항목별 (N,) — 모든 집합은 전역 (실제 환경), step 갱신 후 상태 (task_global).
        EXPLORE 인 step: -(w_u / T_max) |S \ F_t| / (N_T - |E_t \ F_t|)                     (팀 공통)
        RESCUE 인 step: -(w_q / T_max) |F_t \ (R_t ∪ E_t)| / N_T - (w_x / N_T) |ΔE_t ∩ F_t|   (팀 공통)
                        - (w_dup / T_max) 1[중복 추격] (개인, 매 step, _dup_chase — role_rewards 가 먼저 판정해 _dup_step)
        RETURN 인 step: 0. 자발적 목표 전환 -(w_ts / N_T) 은 결정 step 1 회 (_task_switches, 개인) — 같은 역할 재선택이므로 그 step
        역할 (RESCUE / EXPLORE) 로 task_switch_rescue / task_switch_explore 에 나눠 기록."""
        rc = self.rewards_cfg["task"]
        n, n_t = self.n_agents, max(1, len(self.targets))
        t_max = float(self.cfg["max_episode_len"])
        alive = [a.alive for a in self.agents]
        res = np.asarray([alive[i] and chosen_mode[i] is Mode.RESCUE for i in range(n)], float)
        exp_ = np.asarray([alive[i] and chosen_mode[i] is Mode.EXPLORE for i in range(n)], float)
        undisc, wait, found = self.task_global()
        n_fx = sum(1 for k in expired if found[k])                            # 이번 step 만료 중 발견됐던 생존자
        self.rw_stats["found_expire"] += n_fx
        return {"task_undiscovered": -float(rc["w_u"]) / t_max * undisc * exp_,
                "task_wait": -float(rc["w_q"]) / t_max * wait * res,
                "task_found_expire": -float(rc["w_x"]) / n_t * n_fx * res,
                "task_conflict": -float(rc["w_dup"]) / t_max * (np.asarray(self._dup_step) > 0) * res,
                "task_switch_rescue": -float(rc["w_ts"]) / n_t * np.asarray(self._ts_pending) * res,
                "task_switch_explore": -float(rc["w_ts"]) / n_t * np.asarray(self._ts_pending) * exp_}

    # ---------------------------------------------------------------- 늦지 않은 발견 보상

    def discover_reward(self, newly_found):
        """늦지 않은 발견 보상 (팀 공통): (w_d / N_T²) Σ_{k ∈ ΔF_t} 1[τ_k - t > r_sen]. ΔF_t = 이번 step 팀 전체 기준으로 처음
        발견된 생존자 (환경 실제 값), τ_k = 골든타임 마감, t = step 갱신 후 시각, r_sen = discover_margin (센서 범위). 이미 만료된 생존자
        (τ_k - t < 0) 는 자동 제외, 이후 구조 · 만료 시 회수 없음. rw_stats discovered / discovered_timely = 첫 발견 수 / 그중 보상 받은 수."""
        rc = self.rewards_cfg["role"]
        new = list(newly_found)
        margin = self.discover_margin
        timely = sum(1 for k in new if _deadline(self.targets[k]) - self.time > margin)
        self.rw_stats["discovered"] += len(new)
        self.rw_stats["discovered_timely"] += timely
        self.last_discover = float(rc["w_d"]) * timely / max(1, len(self.targets)) ** 2
        return self.last_discover

    def _comm_stats(self):
        """링크 생성 / 해제, 그룹 크기, 1-hop 이웃 거리 / R_c 분포 (매 step)."""
        st, kn = self.ev_stats, self.knowledge
        st["link_made"] += kn.link_made
        st["link_broken"] += kn.link_broken
        st["group_size"].append(float(np.mean([len(self.groups[self.comp[i]]) for i in range(self.n_agents)])))
        st["n_groups"].append(len(self.groups))
        for i, a in enumerate(self.agents):
            for l in self.neighbors(i):
                if l <= i:
                    continue
                d = max(abs(a.pos[0] - self.agents[l].pos[0]), abs(a.pos[1] - self.agents[l].pos[1])) / \
                    min(a.comm_range, self.agents[l].comm_range)
                st["nbr_bins"][int(np.searchsorted(NEIGHBOR_BINS, d, side="left"))] += 1

    def reward_summary(self):
        """에피소드 보상 항목 합 (UAV 평균) + 발견 보상 · task 통계 (중복 추격 UAV-step (A / B) / 목표 전환 / 만료 / 발견) · UAV 당 역할 전환 수
        (자발적 periodic / "1", 강제) · 귀환 시작 용량 분포 (0 .. c_max 횟수) (info["event_stats"]["rewards"])."""
        st = self.rw_stats
        mean = lambda v: float(np.mean(v)) if len(v) else float("nan")
        n = max(1, self.n_agents)
        cmax = max(a.capacity_max for a in self.agents)
        return {"sum": {k: float(v.mean()) for k, v in self.rw.items()},
                "switch_forced": st["sw_forced"] / n,
                "switch_voluntary_periodic": st["sw_voluntary_periodic"] / n, "switch_voluntary_ev1": st["sw_voluntary_ev1"] / n,
                "return_start_cap_hist": np.bincount(st["return_start_cap"], minlength=cmax + 1)[:cmax + 1].tolist(),
                "dup_steps": st["dup_steps"], "dup_steps_A": st["dup_steps_A"], "dup_steps_B": st["dup_steps_B"],
                "task_switch": st["task_switch"] / n,
                "found_expire": st["found_expire"],
                "role_rescue_term": float(self.rw["role_team"].mean()),
                "role_discover_term": float(self.rw["role_discover"].mean()),
                "discovered": st["discovered"], "discovered_timely": st["discovered_timely"],
                "conn_real_mean": mean(st["c_real"])}

    # ================================================================ 관측

    def planned_path(self, i):
        """시각화용: 현재 목표점까지 BFS 경로와 local 창 waypoint (이동에 쓰는 경로와 같다)."""
        a = self.agents[i]
        if a.goal is None:
            return None, None, None
        path = self.return_path(i) if a.mode is Mode.RETURN else None
        if path is None:
            path = path_to(self.parents[i], a.pos, a.goal, self.cols)
        if path is None:
            return None, None, None
        return path, window_waypoint(path, a.pos, self.knowledge.local_size // 2), a.mode.value

    def _pair_dist(self, g, cells):
        """그룹 g 지도에서 cells 사이 BFS 거리 행렬 (/ d_max, 도달 불가 1) — rescue 간선 / kNN 기준. step 내 캐시."""
        key = (g, tuple(cells))
        if key not in self._pair_cache:
            D = self.bfs_from(g, cells)
            m = np.ones((len(cells), len(cells)), np.float32)
            if D is not None:
                for a_, c in enumerate(cells):
                    v = D[:, c[0], c[1]]
                    self._count_clip(v)
                    m[:, a_] = np.where(np.isfinite(v), np.minimum(1.0, v / self.d_max), 1.0)
            self._pair_cache[key] = m
        return self._pair_cache[key]

    def _pair_steps(self, g, cells):
        """그룹 g 지도에서 cells 사이 BFS 칸 수 행렬 (도달 불가 -1) — CBBA 경로 거리 (관측 asg_pair). step 내 캐시."""
        key = ("steps", g, tuple(cells))
        if key not in self._pair_cache:
            D = self.bfs_from(g, cells)
            m = np.full((len(cells), len(cells)), -1.0, np.float32)
            if D is not None:
                for a_, c in enumerate(cells):
                    v = D[:, c[0], c[1]]
                    m[:, a_] = np.where(np.isfinite(v), v, -1.0)
            self._pair_cache[key] = m
        return self._pair_cache[key]

    def _group_active(self, g):
        """이번 step 결정이 있는 그룹 (role / s1 / s2) — 간선 · 구간 분할 표는 이 그룹만 계산."""
        return any(self.kind[i] is not None for i in self.groups[g])

    def goal_point(self, l):
        """UAV l 의 목표 지점 g_l (그래프 U 노드 / critic 목표 채널): RESCUE = 목표 생존자, RETURN = depot, EXPLORE = 지금 따라가는
        이동 목표 셀 (latch 된 goal 셀 — 수색 영역에서 가장 가까운 셀), 없으면 고른 덩어리에서 l 기준 가장 가까운 셀 (추정 담당 셀을
        뺀 셀, l 의 BFS 장 — 관측 k_pos 와 같은 규칙), 그것도 없으면 현재 위치. 반환 (셀, 목표 있음)."""
        a = self.agents[l]
        if a.mode is Mode.RESCUE and a.assigned_target is not None:
            return tuple(self.targets[a.assigned_target].pos), True
        if a.mode is Mode.RETURN:
            return tuple(self.depot), True
        if a.mode is Mode.EXPLORE and a.goal is not None:
            return tuple(a.goal), True
        if a.mode is Mode.EXPLORE and a.blob is not None:
            g = self.comp[l]
            b = self.blob_index[g].get(a.blob) if g < len(getattr(self, "blob_index", [])) else None
            c = self._nearest_cell(l, self._blob_cells_for_split(g, b)) if b is not None else None
            if c is not None:
                return tuple(c), True
        return tuple(a.pos), False

    def s_nodes(self, i):
        """S 노드 (UAV i 그래프의 생존자) = i 의 할당 가능 후보 (victim_slots — 여유 시간 -> BFS 거리 -> 번호 순) 먼저, 그다음 그룹이
        아는 나머지 미구조 · 미만료 생존자 (맡겨짐 / i 는 시간 안에 못 닿음) 를 BFS 거리 -> 번호 순으로, 합쳐서 최대 s_max."""
        cand = list(self.victim_slots[i])
        rest = [ti for ti in self._group_known(self.comp[i]) if ti not in cand]
        rest.sort(key=lambda ti: (self._dist(i, self.targets[ti].pos), ti))
        return (cand + rest)[:self.s_max]

    def _group_known(self, g):
        """그룹 g 가 아는 미구조 · 미만료 생존자 (step 내 캐시)."""
        key = ("known", g)
        if key not in self._pair_cache:
            members = self.groups[g]
            self._pair_cache[key] = sorted(set().union(*[self._known_victims(j) for j in members]))
        return self._pair_cache[key]

    def _cells_dist(self, l, cells):
        """UAV l 에서 cells 의 가장 가까운 셀까지 BFS / d_max (도달 불가 1)."""
        arr = np.asarray(sorted(cells))
        fd = self.fields[l][arr[:, 0], arr[:, 1]]
        fd = fd[fd >= 0]
        return self._nd(int(fd.min()) if len(fd) else None)

    def centralized_state(self):
        """critic 중앙 state = BaseSimulation 5 채널 + 목표 지점 채널 (모든 UAV 의 g_l 위치 = 1)."""
        from env.core.knowledge import _pool
        base = super().centralized_state()
        goal = np.zeros((self.rows, self.cols, 1), np.float32)
        for l in range(self.n_agents):
            c, _ = self.goal_point(l)
            goal[c[0], c[1], 0] = 1.0
        return np.concatenate([base, _pool(goal, self.cfg["global_downsample"])], axis=-1)

    def eta(self, l, cell, d_ls, d_ds):
        """UAV l 이 생존자 s (위치 cell) 에 닿는 예상 시간 (step, v = 1 칸 / step — Robot.MOVES 8 방향 1 칸): 용량이 있고 에너지
        실현 가능 (ε^l(p_s) = 1, feasible — e^l >= drain (d_ls + d_known(p_s, p_dep))) 이면 BFS(l, s), 그 외 (용량 0 또는 ε = 0) 는
        depot 경유 d_known(p_l, p_dep) + BFS(depot, s) (d_ds = 그룹 depot 필드, 미지 통과). 도달 불가면 None."""
        a = self.agents[l]
        if a.capacity > 0 and self.feasible(l, cell, d_ls):
            return float(d_ls)
        d_ld = self.d_kn(l)
        return None if d_ld is None or d_ds < 0 else float(d_ld + d_ds)

    def backlog(self):
        """그룹 context c_bl = min(1, (그룹이 아는 발견 · 미구조 · 미만료 생존자 수) / (Σ_{그룹 UAV} q^i_t + 1)) (N,) — 분자는
        nu_found_unrescued 의 분자와 같은 집합 (_known_victims)."""
        out = np.zeros(self.n_agents, np.float32)
        for l in range(self.n_agents):
            q = sum(self.agents[j].capacity for j in self.groups[self.comp[l]])
            out[l] = min(1.0, len(self._known_victims(l)) / (q + 1.0))
        return out

    def uav_beliefs(self):
        """UAV 노드의 belief 요약 (UAV 마다 자기 n-hop 병합 지식):
        team_rho  ρ = (N_T - |D_l|) / N_T  미발견 생존자 비율 (D_l = l 의 지도에 있거나 구조됨을 앎 — group_discovered 와 같은 기준,
                  전역 발견 Target.discovered 는 보지 않음)
        team_eta  η = 1 - (|K_l^free| + |K_l^obs|) / (N_r · N_c)  미관측 비율 — l 의 그룹 지식이 아직 관측하지 않은 셀 (알려진 free 도
                  장애물도 아닌 셀, env/core/knowledge.py unexplored 와 같은 기준) / 맵 전체 셀 수 (실제 free 셀 수를 쓰지 않음)
        team_nu   ν = |N_l^s| / N_T  발견했지만 아직 구조되지 않은 생존자 비율 (_known_victims)
        team_time t / T_max  에피소드 경과 비율 (관측 생성 시점 self.time, T_max = max_episode_len, [0, 1] clip — 모든 UAV 같은 값)."""
        n_t = max(1, len(self.targets))
        n_cells = float(self.rows * self.cols)
        rho, eta, nu = (np.zeros(self.n_agents, np.float32) for _ in range(3))
        for l in range(self.n_agents):
            d_known = sum(1 for ti, t in enumerate(self.targets)
                          if self.knowledge.known_free[l][t.pos] or ti in self.beliefs.rescued[l])
            rho[l] = _clip((len(self.targets) - d_known) / n_t, 0, 1)
            seen = np.count_nonzero(self.knowledge.known_free[l] | self.knowledge.known_obstacle[l])
            eta[l] = _clip(1.0 - seen / n_cells, 0, 1)
            nu[l] = min(1.0, len(self._known_victims(l)) / n_t)
        tau = float(_clip(self.time / float(self.cfg["max_episode_len"]), 0.0, 1.0))
        return {"team_rho": rho, "team_eta": eta, "team_nu": nu, "team_time": np.full(self.n_agents, tau, np.float32)}

    @timed("obs_gnn")
    def rl_observation(self):
        """고정 shape 관측 (학습용). 키 / shape 는 env/role/gym_env.py observation space 와 같다. 그래프 사양은 env/role/graph_obs.py.
        구조 할당 입력 (asg_* · s_ids · team_target / kappa / capn · group) 은 env 결정 (assign_view) 과 같은 함수."""
        self._obs_on = True
        try:
            return self._rl_observation()
        finally:
            self._obs_on = False

    def _rl_observation(self):
        n, S, K = self.n_agents, self.s_max, self.k_max
        t_max = float(self.cfg["max_episode_len"])
        n_t = max(1, len(self.targets))
        n_free = self.n_free_cells()
        nd_t = lambda d: 1.0 if d is None or d < 0 or d >= 10 ** 9 else min(1.0, d / t_max)
        active = {g: self._group_active(g) for g in range(len(self.groups))}
        fpos_all = {}
        agents_obs = []
        for i, a in enumerate(self.agents):
            g = self.comp[i]
            members = self.groups[g]
            mf = self.map_features(i)
            # ---- critic 입력 (role_self / role_group) ----
            self_f = np.zeros(ROLE_SELF_DIM, np.float32)
            self_f[:3] = [*self.frame.normalized(a.pos), a.capacity / max(1, a.capacity_max)]
            self_f[3 + a.mode.value] = 1.0
            self_f[6] = float(self.goal_valid[i])
            self_f[7] = min(1.0, (self.time - a.last_decision) / self.period)
            frac = [sum(1 for j in members if self.agents[j].mode is r) / len(members) for r in ROLES]
            slack = [(_deadline(self.targets[ti]) - self.time - self._dist(i, self.targets[ti].pos)) / t_max
                     for ti in self.victim_slots[i]]
            d_known = sum(1 for ti, t in enumerate(self.targets)
                          if t.discovered and (self.knowledge.known_free[i][t.pos] or ti in self.beliefs.rescued[i]))
            min_slack = float(_clip(min(slack), 0, 1)) if slack else 1.0
            explored = float(self.knowledge.known_free[i].sum()) / n_free
            undisc = float(_clip((len(self.targets) - d_known) / n_t, 0, 1))
            group_f = np.array([*frac, len(self.victim_slots[i]) / n_t, min_slack,
                                len(self.clusters_of(i)) / K, explored, undisc, min(1.0, self.time / t_max),
                                nd_t(mf["nearest_cluster_dist"]), self.size_feat(mf["largest_cluster_size"]),
                                nd_t(mf["depot_dist"])], np.float32)
            # ---- S 노드 / U–S / S–S ----
            s_list = self.s_nodes(i)
            held = self.held_by_others(i)
            s_ids, asg_d, asg_tau, asg_pair, asg_dep = self._assign_inputs(i, s_list)   # 구조 할당 입력 (정수 원값, policies/rescue_assign.py)
            s_pos = np.zeros((S, 2), np.float32)
            s_tau = np.zeros(S, np.float32)
            s_held = np.zeros(S, np.float32)
            s_elapsed = np.zeros(S, np.float32)
            us_d = np.ones((n, S), np.float32)
            us_sigma = np.full((n, S), -1.0, np.float32)
            ss_dist = np.ones((S, S), np.float32)
            dfield = self.group_depot_field[g]
            for s_, ti in enumerate(s_list):
                t = self.targets[ti]
                tau = _deadline(t)
                s_pos[s_] = self.frame.normalized(t.pos)
                s_tau[s_] = float(_clip((tau - self.time) / t_max, -1, 1))
                s_held[s_] = float(ti in held)
                s_elapsed[s_] = float(min(1.0, self.time / tau)) if tau > 0 else 1.0
                d_ds = int(dfield[t.pos])                               # depot -> s BFS (그룹 지도, 도달 불가 -1)
                for l in members:
                    d = self._dist(l, t.pos)
                    us_d[l, s_] = self._nd(d)
                    eta = self.eta(l, t.pos, d, d_ds)
                    if eta is not None and tau > 0:
                        us_sigma[l, s_] = float(_clip((tau - self.time - eta) / tau, -1, 1))
            if "S2S" in self.knn_relations and active[g] and len(s_list) > 1:   # S–S kNN 간선 거리 (끈 관계면 1 그대로)
                ss_dist[:len(s_list), :len(s_list)] = self._pair_dist(g, [self.targets[ti].pos for ti in s_list])
            r_mask = self.rescue_mask(i).astype(np.float32)                 # 후보 = S 앞쪽 (victim_slots)
            # ---- K 노드 (영역) / U–K / K–K, 세그먼트 표 ----
            k_pos = np.zeros((K, 2), np.float32)
            k_rep = np.zeros((K, 2), np.float32)                  # F 노드 대표 셀 r(C_k) (1 단계만 고른 UAV 의 목표 좌표)
            k_size = np.zeros(K, np.float32)
            e_kcap = np.zeros(K, np.float32)
            uk_d = np.ones((n, K), np.float32)
            fpos = fpos_all.setdefault(i, [0, 0])                  # [F 노드 수, 도달 가능 셀 없음 -> r(C_k) fallback 수]
            slots = self.clusters_of(i)
            for k, b in enumerate(slots):
                split = self._blob_cells_for_split(g, b)              # 추정 담당 셀을 뺀 셀 (크기 · 위치 · 거리 공통)
                k_size[k] = self.size_feat(len(split))
                cap = self.kcap(g, b)
                e_kcap[k] = cap
                if not active[g]:                                     # 결정이 없는 그룹: 위치 · 대표 셀 0 (모델이 읽지 않음)
                    continue
                k_rep[k] = self.frame.normalized(self.blob_rep(g, b))
                k_pos[k] = k_rep[k]                                   # fallback: 대표 셀 r(C_k)
                for l in members:
                    uk_d[l, k] = self._cells_dist(l, split) if split else 1.0
                c_near = self._nearest_cell(i, split)                 # F 노드 위치 = i 에게 가장 가까운 셀 (U–F 와 같은 BFS · 셀)
                fpos[0] += 1
                if c_near is not None:
                    k_pos[k] = self.frame.normalized(c_near)
                else:
                    fpos[1] += 1
            sf_dist = np.ones((S, K), np.float32)                 # 생존자 -> 덩어리의 가장 가까운 셀 (ghost 제외) BFS (S–F 간선)
            if "S2F" in self.knn_relations and active[g] and s_list and slots:
                D = self.bfs_from(g, [tuple(self.targets[ti].pos) for ti in s_list])
                for k, b in enumerate(slots):
                    split = self._blob_cells_for_split(g, b)
                    if not split:
                        continue
                    arr = np.asarray(split)
                    v = D[:, arr[:, 0], arr[:, 1]].min(1)
                    self._count_clip(v)
                    sf_dist[:len(s_list), k] = np.where(np.isfinite(v), np.minimum(1.0, v / self.d_max), 1.0)
            agents_obs.append({
                "local": a.local_window[..., self.local_ch_idx].astype(np.float32),
                "role_self": self_f, "role_group": group_f,
                "role_mask": self.role_mask(i).astype(np.float32),
                "role_needed": np.array([float(self.kind[i] == "role")], np.float32),
                "s_ids": s_ids, "s_pos": s_pos, "s_tau": s_tau, "s_held": s_held, "s_elapsed": s_elapsed,
                "rescue_mask": r_mask, "us_d": us_d, "us_sigma": us_sigma, "ss_dist": ss_dist,
                "asg_d": asg_d, "asg_tau": asg_tau, "asg_pair": asg_pair, "asg_dep": asg_dep,
                "k_pos": k_pos, "k_rep": k_rep, "k_size": k_size, "uk_d": uk_d,
                "explore_mask": self.explore_mask(i).astype(np.float32),
                "explore_cur": np.array([float(self.slot_of(i))], np.float32),
                "explore_kcap": e_kcap, "sf_dist": sf_dist,
            })
        team = np.zeros((n, TEAM_CTX_DIM), np.float32)
        gpos = np.zeros((n, 2), np.float32)
        has_goal = np.zeros(n, np.float32)
        for j, b in enumerate(self.agents):
            team[j, b.mode.value] = 1.0
            if b.goal is not None:
                team[j, 3:5] = self.frame.normalized(b.goal)
            team[j, 5] = float(self.kind[j] is not None)
            team[j, 6:8] = self.frame.normalized(b.pos)
            c, hg = self.goal_point(j)
            gpos[j], has_goal[j] = self.frame.normalized(c), float(hg)
        asg = self._assign_team()
        out = {
            "agents": tuple(agents_obs),
            "team_ctx": team,
            "team_cap": np.array([b.capacity / max(1, b.capacity_max) for b in self.agents], np.float32),
            "team_comm": np.array([b.comm_range for b in self.agents], np.float32),
            "team_target": asg["team_target"],
            "team_slot": np.array([self.slot_of(j) for j in range(n)], np.float32),
            "team_gpos": gpos, "team_has_goal": has_goal,
            "team_depot_d": np.array([self._nd(self.d_kn(j)) for j in range(n)], np.float32),   # d_kn (관측된 free 셀만) / d_max
            "team_energy": np.array([b.energy / max(1, b.energy_max) for b in self.agents], np.float32),   # e / B
            "team_backlog": self.backlog(),                                           # 그룹 context c_bl
            "team_demand": np.full(n, self.demand_ratio(), np.float32),               # 그룹 context c_dem (에피소드 상수)
            "uu_d": np.array([[self._nd(self._dist(a_, self.agents[b_].pos)) for b_ in range(n)] for a_ in range(n)],
                             np.float32),                                             # U–U BFS (UAV 별 BFS 장) / d_max
            "team_omega": np.array(self.group_connectivity(), np.float32),   # ω^g (그룹 context omega_group, 보상과 같은 값)
            "team_kappa": asg["team_kappa"],                                          # κ 시작값 (재결정 안 함 = 1)
            "team_avail": np.array([self.avail_g.get(self.comp[j], 0) for j in range(n)], np.float32),   # |A_g| (RESCUE 마스크)
            "team_capn": asg["team_capn"],                                            # 남은 용량 (구조 할당 입력)
            "team_budget": asg["team_budget"],                                        # e / drain (CBBA 에너지 제약 입력)
            "team_bundle": asg["team_bundle"],                                        # CBBA 번들 (생존자 번호, -1 채움)
            "team_ev2": asg["team_ev2"],                                              # 재결정 원인에 구조 완료
            **self.uav_beliefs(),
            "depot_pos": np.asarray(self.frame.normalized(self.depot), np.float32),
            "geo": np.array([self.cols, self.rows, self.d_max], np.float32),
            "adj": self.knowledge.adjacency.astype(np.float32),
            "group": asg["group"],                            # 같은 통신 그룹 (n-hop 연결 성분) — 순차 디코딩 마스크 범위
            "reach": self.knowledge.reach.astype(np.float32),
            "time": np.array([min(1.0, self.time / t_max)], np.float32),
            "state": self.centralized_state().astype(np.float32),
            **self.critic_observation(),
        }
        nodes, fb = sum(v[0] for v in fpos_all.values()), sum(v[1] for v in fpos_all.values())
        st = getattr(self, "ev_stats", None)
        if st is not None and getattr(self, "_fpos_last", {}).get("time") != self.time:   # 같은 상태의 관측은 한 번만 센다
            st["fpos_nodes"] += nodes
            st["fpos_fallback"] += fb
        self._fpos_last = {"time": self.time, "nodes": nodes, "fallback": fb}
        return out

    def _nearest_cell(self, i, cells):
        """F 노드 위치: cells 중 UAV i 의 BFS 장 (self.fields[i], U–F 거리와 같은 장) 으로 가장 가까운 도달 가능 셀
        (동률이면 셀 인덱스 (row, col) 가 작은 쪽). 도달 가능 셀이 없으면 None (호출자가 대표 셀 r(C_k) 로 대체)."""
        if not cells:
            return None
        arr = np.asarray(sorted(cells))
        fd = self.fields[i][arr[:, 0], arr[:, 1]]
        ok = np.flatnonzero(fd >= 0)
        if not len(ok):
            return None
        return tuple(int(v) for v in arr[ok[np.argmin(fd[ok])]])

    def critic_observation(self):
        out = super().critic_observation()
        team = out["critic_team"]                    # BaseSimulation 이 (N, CRITIC_TEAM_DIM=12) 로 만들고 앞 8 칸을 채움
        base = BaseSimulation.CRITIC_TEAM_DIM         # 8: 그 뒤에 배정 조난자 x, y / 배정 구간 medoid x, y
        for i, a in enumerate(self.agents):
            if a.assigned_target is not None:
                team[i, base:base + 2] = self.frame.normalized(self.targets[a.assigned_target].pos)
            if a.cluster_medoid is not None:
                team[i, base + 2:base + 4] = self.frame.normalized(a.cluster_medoid)
        out["critic_team"] = team
        undisc, wait, _ = self.task_global()                  # task critic 전역 입력 (학습 전용, actor 는 읽지 않음)
        g = np.array([undisc, wait, self.time / float(self.cfg["max_episode_len"]), self.energy_mean(),
                      self.demand_ratio()], np.float64)
        # 미발견 비율 |S \ F| / (N_T - |E \ F|) 는 미발견 만료가 많으면 1 을 넘는다 (보상은 원래 값) -> critic 입력만 [0, 1]
        out["critic_task_global"] = np.clip(np.nan_to_num(g, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)
        return out


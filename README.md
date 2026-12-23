# Multi-UAV Search & Rescue RL

여러 UAV 가 통신 그룹 단위 belief 로 생존자를 탐색 · 구조하는 시뮬레이터와 계층형 MAPPO 학습 코드.
결정은 Role 선택 (Explore / Rescue / Return) → 하위 할당 (Rescue: 생존자 선택 / Explore: frontier 덩어리 선택) → BFS 경로 추종.
같은 덩어리를 여러 대가 맡으면 env 가 측지 k-medoids 로 구간을 나누고 거리 합 최소 Hungarian 으로 배정한다 (학습 / 규칙 공통).

- **세 네트워크** role / rescue / explore — 각자 이종 그래프 GNN (노드 U · S · F, attention 집계) · decoder · critic (V^role / V^res /
  V^exp) 을 가지며 파라미터를 공유하지 않는다 (`models/role/net.py`, 그래프 사양 `env/role/graph_obs.py`).
- **구성요소 모드** role `learn` (역할 네트워크, 그룹 안 UAV 번호 오름차순으로 결정) | `llf` | `cbba` (규칙 role — 할당기가 역할까지:
  재결정 UAV 중 용량 0 은 RETURN, 나머지는 전부 구조 할당에 참여해 배정받으면 RESCUE, 못 받으면 EXPLORE (탐색할 곳이 없으면 RETURN),
  rescue = role), rescue `learn` (구조 네트워크) | `llf` (LLF 매칭) | `cbba` (CBBA 번들), explore `learn` (탐색 네트워크) | `utility`
  (점수 규칙) | `minpos` (MinPos). 조합은 5 가지만 (`eval_common/model_loader.py COMBOS · check_modes`, 그 밖은 에러):
  `llf_minpos` · `cbba_utility` (모델 없음), `learn_llf_minpos` · `learn_cbba_utility` (role 만 학습), `learn_learn_learn`
  (세 네트워크). 탐색 모드는 rescue 모드로 정해진다 (llf → minpos, cbba → utility,
  learn → learn). learn 은 저장 모델의 가중치에서 시작할 수 있다.
- **배터리** UAV 마다 에너지 e (최대 B = `battery_capacity` 150, 매 step `battery_drain` 1 소모, depot 에서 구호품 (q_max 5) 과
  함께 충전). 귀환 거리 d_kn (관측된 free 셀만 지나는 depot BFS) 으로 RETURN 이동 · 강제 귀환 (E5) · U 노드 depot BFS 를 정하고,
  구조 / 탐색 후보는 에너지 실현 가능 ε^i(p) = 1[e >= d(p_i, p) + d_kn(p, depot)] 인 것만 (모든 파이프라인 — 어떤 지점 → depot
  구간은 모두 d_kn). 아래 '배터리 · 귀환'.
- **학습 구간** 결정 단위 SMDP GAE. rescue / explore 는 같은 네트워크의 다음 결정 또는 그 역할을 벗어나는 순간까지 (`training/role/ppo.py`).
- 모든 명령은 **레포 루트에서** 실행한다. 참고 논문 `paper/` 는 저작권 때문에 git 에 올리지 않는다.

## 설치

Python **3.8**, Ray / RLlib **1.3.0**, gym 0.19, torch 1.8.1 (아래 '설치 상세' 의 순서대로 — gym 0.19 때문에
pip / setuptools / wheel 을 먼저 낮추고, torch 는 CPU / CUDA 빌드를 골라 따로 설치한 뒤 `pip install -r requirements.txt --no-build-isolation`).

## 폴더 구조

```
main_gui.py           GUI (pygame) — Model 창에서 구성요소 모드 -> 저장 모델 / 학습 중 체크포인트 선택 (설정 gui_evaluation/config/*_gui.yaml)
main_mc.py            Monte Carlo 비교 평가 — 여러 정책 (모델 경로) 같은 seed 비교 + 쌍별 짝 비교 -> results/mc_evaluation/
env/core/             공통 세계: 맵 생성 · 조난자 · 센싱 · n-hop 지도 병합 · belief · BFS · critic 관측
env/role/             RoleSimulation (역할 마스크 · 재결정 이벤트 · 결정 순서 · 보상 · 관측), explore (덩어리 · 구간),
                      clusters (DBSCAN · k-medoids), graph_obs (그래프 사양), gym_env (RoleEnv)
policies/             role_rules.py (탐색 utility 점수 · MinPos · 2 단계 Hungarian · 대체 규칙 RuleDecider) · rescue_assign.py (구조
                      할당 LLF 매칭 · 관측 기반 CBBA, 학습 모델과 공용) · cbba (CBBA 합의) · decision_order (번호 순 id_front · 2 단계 seg_front)
models/role/          gnn (HeteroGNN), net (RoleNet: role / rescue / explore 네트워크 + critic), rllib_model
models/common/        critic (CTDE rich critic) · encoders · value_norm
training/             train.py (엔트리포인트), config/ (env / role / task.yaml), role/ (PPO loss · GAE · action dist),
                      callbacks (지표) · fixed_seed_eval (학습 중 고정 seed 평가) · reward_plot (학습 그래프) · behavior
eval_common/          model_loader (모델 경로 -> 구성요소 · 가중치) · light_policy (ray 없이 추론) · checkpoint_policy ·
                      parallel (seed 병렬) · episode (지표) · stats · paper_style · io
mc_evaluation/        main_mc 설정 · 비교 · 표 · 그림 · 스윕, upper_bound, slot_analysis (모델 하나의 슬롯 잘림)
gui/, gui_evaluation/ pygame 화면 · 스타일 / GUI 설정 · 임무 할당 분석 그래프
tests/                점검 스크립트 (python -m tests.role.<name>)
maps/                 맵 JSON
marl_models/          학습 run · best 모델 (git 제외 — 학습된 모델은 별도 배포 (링크 TBD)), _archive/ = 보관 (목록에서 무시),
                      _logs_pre_belief/ = belief 결정 경로 변경 전 학습 run 의 기록 (progress · tfevents · 설정, 체크포인트 없음)
results/              평가 · 분석 출력 (git 제외), _pre_belief/ = belief 변경 전 main_mc 결과
```

## 학습

학습할 구성요소는 `training/config/env.yaml` 의 `components` (명령줄 `--role / --rescue / --explore` · `--<이름>_path` 가 우선):

```yaml
components:                    # 예: learn_cbba_utility = role 학습, 구조 할당 CBBA, 탐색 utility
  role:    {mode: learn,   path: null}                                              # learn (learn + path = 그 모델의 role 가중치에서 시작)
  rescue:  {mode: cbba,    path: null}                                              # learn | llf | cbba
  explore: {mode: utility, path: null}                                              # rescue 로 정해짐: llf -> minpos, cbba -> utility, learn -> learn
```

```bash
python -m training.train                                   # env.yaml + role.yaml + task.yaml 대로
python -m training.train --rescue llf --explore minpos                           # learn_llf_minpos (role 만 학습)
python -m training.train --rescue cbba --explore utility                         # learn_cbba_utility (role 만 학습)
python -m training.train --rescue learn --explore learn                          # learn_learn_learn
python -m training.train --role_path marl_models/best_model/learn_cbba_utility/model_v01 --rescue learn --explore learn
python -m training.train --smoke --local --run_root /tmp/scratch       # 1 iteration 점검 (run 폴더를 다른 곳에)
python -m training.train --resume marl_models/<run>/checkpoints/checkpoint_000300   # 이어서 학습
```

- `learn` + `path` 는 path 모델의 그 네트워크 가중치만 (접두어 strict) 로드해 시작한다. path 가 없는 경로이거나, 그 모델에서 그 구성요소가
  learn 이 아니거나, 구조가 다르거나, 모드 값이 아니면 시작할 때 바로 멈춘다.
- llf / cbba 구조 · utility / minpos 탐색은 env 안의 결정적 계산 (학습 없음). 구조 할당을 못 받은 RESCUE UAV 는 그 step EXPLORE
  (탐색 불가면 RETURN) 로 바뀌고 (`rescue_fallback` · `_explore` · `_return`), role 표본은 모델이 고른 RESCUE 그대로, 역할 전환 패널티
  (w_sw) 는 실제 실행 역할 기준.
- 허용 조합 밖의 구성요소는 시작할 때 멈추고, learn 구성요소가 없는 조합 (`llf_minpos` · `cbba_utility`) 은 "학습할 네트워크가 없다" 로
  멈춘다.
- 네트워크별 lr · PPO clip 은 task.yaml `rescue` / `explore` (role 은 env.yaml `lr` · `clip_param`), `lr_schedule` 은 배율로 모든 네트워크에 적용.
- `--resume`: run_meta.json 이 있는 run 의 체크포인트면 그 run 폴더에 이어 쓰고 그 run 의 구성요소 설정을 쓴다 (폴더 이름과 무관).
  run 의 `train_seed` (없으면 null) 가 env.yaml `seed` 와 다르면 멈춘다.
- 학습 seed: env.yaml `seed` (기본 0, 명령줄 옵션 없음 — yaml 에서 바꾼다, null = 고정 안 함) 하나로 driver 의 random · numpy · torch,
  RLlib `config.seed` (워커 w = seed + w), env 난수 (워커 · env 번호로 파생 — `training/seeding.py`) 를 정한다. 고정 seed 평가
  (`eval.n_seeds`) 는 seed 와 무관하게 0 .. n - 1. run_meta.json · best 모델 meta.json 에 `train_seed` 와 `provenance` (git commit ·
  dirty, hostname, python · torch · ray · numpy 버전) 를 남기고 학습 시작 로그에 출력한다. 같은 seed 라도 멀티프로세스 수집 순서 ·
  GPU 연산 때문에 값이 조금 다를 수 있다.
- best 기준: `eval.every` iteration 마다 고정 seed (`eval.n_seeds`) greedy 평가의 구조율 최대 (같으면 짧은 에피소드). 학습 중에는 학습 모델만
  평가하고, 기준선 구조율은 `eval.baselines` 에 숫자로 넣어 로그 · 그림에만 쓴다.

## 모델 폴더 이름

이름 = `learn_<rescue 모드>_<explore 모드>` (예: `learn_llf_minpos`, `learn_cbba_utility`, `learn_learn_learn`, learn 에 path 가
있어도 learn), 규칙 role 이면 `<role 모드>_<explore 모드>` (`llf_minpos` · `cbba_utility`). 허용 조합 밖의 이름 (예전 조합 폴더) 은
조합으로 보지 않는다 (GUI 목록 · 평가에서 빠짐). learn 구성요소가 없는 조합 (`llf_minpos` · `cbba_utility`) 은 모델 없이 실행한다.
run_meta.json / best 모델 meta.json 에 학습 seed 와 provenance (git 브랜치 · 커밋 해시 · dirty · 호스트 · 버전) 를 저장한다. 이어서
학습은 run 의 train_seed 가 env.yaml seed 와 다르면 멈춘다.

```
marl_models/<이름>_s<seed>_<YYYYMMDD_HHMMSS>[_smoke]/   학습 run (seed null 이면 _s<seed> 없음): run_meta.json (combo, 구성요소별
                                                {mode, path}, train_seed, provenance), checkpoints/checkpoint_*,
                                                checkpoints/best/, 학습 그래프 fig_*.png, progress.csv, params.json
marl_models/best_model/<이름>/model_vXX/        run 마다 다음 버전으로 승격된 best: checkpoint_*, meta.json, best_info.json, params.json
```
best_model 은 seed 와 상관없이 번호만 올라간다 — 학습 시작 때 다음 번호 폴더를 바로 만들어 예약한다 (`reserved.json`, 같은 조합을
동시에 시작해도 겹치지 않음, best 없이 끝난 run 은 빈 버전으로 남음). seed 는 메타데이터 `train_seed` 로 구분한다 (GUI 목록 · main_mc 정책 출력 · summary ·
결과 config.yaml 에 표시, 기록하기 전 모델은 "seed 미기록" — 로드는 된다). main_mc 는 한 방법의 models 에 train_seed 가 같은 모델이
둘 이상이면 경고한다 (미기록끼리는 제외).

모델 경로 하나로 구성요소를 정한다 (`eval_common/model_loader.py`): meta.json → run_meta.json 의 components.
둘 다 없거나 components 가 없으면 메타데이터가 없는 옛 모델이라 지원하지 않는다 (`MissingMetadata`, 폴더 이름 · params.json 으로 추측하지 않음).
지금 모드 이름 (`COMPONENT_MODES`) 이 아닌 예전 모델과 입력 차원 (U 노드 10 · 그룹 context 5 · U–U 간선 2) 이 다른 모델
(gnn-slim 이전 = U 11 · context 4 · U–U 4, gnn-battery c_dem 이전 = context 6 · critic 전역 6 / 4) 은 "cannot load" 로 표시되고
로드되지 않는다 (새로 학습). 메모리 노드 모델 (main 브랜치에서 메타데이터 `memory.enabled: true` 로 학습했거나 U 노드 13 차원) 은
`UnsupportedMemoryModel` — "메모리 노드 모델은 지원하지 않음" 에러. `marl_models/best_model/` 아래 조합 이름이 아닌 폴더 (예: `_archive/`) 는 GUI 목록 · M 키와 평가에서 쓰지 않는다.

## GUI / 평가

```bash
python main_gui.py                                                    # Model 창: Saved models (구성요소 모드 -> 모델) / Training (run · 체크포인트)
python main_gui.py --combo learn_cbba_utility                         # 그 폴더의 최신 모델 (없으면 모델 없이)
python main_gui.py --source saved --combo learn_cbba_utility --model model_v01
python main_gui.py --source training --run <run 폴더> --checkpoint best

# Monte Carlo 비교 (CPU 로 충분: CUDA_VISIBLE_DEVICES="", --workers 기본 = 코어 수 - 2) — 방법 · 비교 · seed 는 mc_evaluation/config/mc.yaml
python main_mc.py                                                    # mc.yaml methods 를 한 번 실행 -> comparisons 마다 표 · 그림 (평가 seed 10 .. 109 = seed_start · n_seeds — 학습 중 best 선택 seed 0 .. 9 와 겹치지 않음)
python main_mc.py --n_seeds 3 --tag quick --workers 8
python main_mc.py --seed_start 200                                   # 평가 seed 200 .. 200 + n_seeds - 1
python main_mc.py --replot results/mc_evaluation/<결과 폴더>          # 저장된 per_seed.csv · progress.csv 로 표 · 그림만 다시 (비교 · 그림 · style · label 은 지금 mc.yaml)
python main_mc.py --sweep                                            # mc.yaml sweep (UAV 수 · 생존자 수 · 골든타임 배율 · 통신 범위)
python main_mc.py --timing --tag cpu                                 # mc.yaml timing: 결정 시간 측정 (워커 1 · torch 스레드 1, 단계별)
python main_mc.py --scale --workers 16                               # mc.yaml scale: 면적 배율 k zero-shot 규모 확장
```

규모 확장 (`--scale`, `mc_evaluation/compare.py scale_env`): 학습한 모델을 다시 학습하지 않고 면적 배율 k 의 문제에 적용한다.
`scale.rules` 로 항목마다 규칙을 정한다 — `k` = round(k x 기준), `sqrt` = round(√k x 기준), `none` = 그대로, `max` = n_hop 전용
(n_uav − 1). 항목 (전부 있어야 함): n_uav · num_targets · max_targets · rows · cols · target_golden_time · max_episode_len ·
comm_range · sensor_range · capacity · s_max · k_max · d_max · n_hop. 정수 항목 반올림 (최솟값 1), 범위는 양끝에 각각.
기준 (k = 1) = 평가 env yaml, 단 d_max 는 학습 모델 메타데이터 값.
UAV 는 첫 UAV 설정 복제 후 comm_range · sensor_range. s_max · k_max 는 모델 파라미터와 무관 (S · F 노드는 attention 집계 + 포인터,
K 크기의 층이 없음 — `cluster.k_max` 도 FREE_KEYS). 거리 특징 d / d_max 는 1 에서 잘린다 (`dist_clip_frac`).
결과: `scale_values.md` (배율별 실제 값 · 규칙), `table_scale` (방법 x 배율 x 지표, 평균 [95% CI] + 학습 seed std),
`table_scale_pairs` (배율마다 짝 비교), `figures/<name>` (mc.yaml `scale.figures` 의 그림마다 — 패널 = 그 그림의 `metrics`, 곡선 =
`methods` (null 전부 / learned 학습 조합만 / 이름 목록), 범주 축, 학습 조건 k = 1 점선 — `--replot` 으로 다시 그림),
config.yaml `scale_resolved` (rules · 실제 값 · 실행 env · figures).
`--replot <scale 결과 폴더>` 로 그림 · 표만 다시.
`--sweep` · `--timing` · `--scale` · `--replot` 은 하나만 쓴다.

mc.yaml `methods`: name (조합 이름 `learn_<rescue>_<explore>` / `<llf|cbba>_<explore>`, 모델 폴더에서 판별한 구성요소와
같아야 함), label (논문 표기 — 표 · 범례), models (learn 구성요소가 있는 조합만 — 학습 seed 별 모델 경로 목록, 예 model_v01 ~ v05,
평가 seed 마다 학습 seed 평균을 그 방법의 값으로). learn 구성요소가 없는 조합 (`cbba_utility` 등) 은 모델 없이 실행하고 models 를 적으면
에러. 없거나 로드할 수 없는 모델 (메모리 노드 모델 포함) 은 경고하고 건너뛴다 (모델이 하나도 없는 방법은 비교 · 짝 · 스윕에서 뺀다).
`style` = 방법별 고정 스타일 (color · linestyle · hatch · marker, `eval_common/paper_style.py method_styles` — 모든 그림에서 같음, 같은 할당기
짝은 같은 색 계열). `comparisons` = 논문 비교 (id · title · methods · pairs · table · figures) — methods 에 없는 이름은 에러, 모든 비교의
방법을 합쳐 한 번만 시뮬레이션한다:

| id | 비교 | 표 지표 (그림은 두 비교 모두 paired_bar · explored_bar · cumulative · roles · expire_cause · conflict) |
|---|---|---|
| c1_role | learn_cbba_utility 대 cbba_utility, learn_llf_minpos 대 llf_minpos (role 학습 효과) | 구조 · 만료 · 발견 · 발견 시간 · 구조 시간 |
| c2_joint | learn_learn_learn 대 learn_cbba_utility 대 learn_llf_minpos (하위 계층 동시 학습) | 발견 · 구조 · 만료 (원인) · 시간 · 동시 추격 |

통계: 표 칸 = 평균 [95% bootstrap CI] (평가 seed, 각 seed = 학습 seed 평균) + 학습 seed 간 표준편차 열 (학습 seed 별 평균의 std, 모델 1 개 ·
모델 없음은 —). 짝 비교 = 평가 seed 짝 차이 (평균 · bootstrap CI · 승 / 무 / 패 (지표의 좋은 방향 `paper_style.BETTER`) · Wilcoxon p) +
학습 seed 단위 Welch t 95% CI 와 "A 의 가장 나쁜 seed > B 의 가장 좋은 seed" (모델 없는 방법 = 상수 (분산 0, 자유도 n_A − 1), 모델 1 개
방법이 든 짝은 —). 지표 이름은 `paper_style.LABEL` 한 곳에서.
스윕 (`--sweep`) 은 `sweep.params` 의 param 마다 `{values, methods, metrics}` (값이 빈 param 은 건너뜀, metrics 기본
`[rescue_rate]` — 그림 패널 · 표 열) — 하나씩 평가 yaml 값을 바꾼다: n_uav → agents 길이, n_survivors → num_targets (+ max_targets), golden_time_scale
→ target_golden_time 배율 (최댓값 ≤ max_episode_len), comm_range → agents[*].comm_range (mc_evaluation/compare.py SWEEP_PARAMS). 그림에는 학습 조건 값 (모델 메타데이터 env —
`compare.train_value`) 을 세로 점선 (범위면 옅은 음영) 으로 표시한다. `sweep.combined` = `[{name, params, metric}]` — 지정 param 들의
같은 지표를 한 줄 패널로 묶은 논문용 그림 (`figures/<name>`, 범례 하나, 색 = style).
결정 시간 (`--timing`, `env/role/stage_timer.py`): 재결정 이벤트 1 회 = 그 결정을 준비한 직전 step 끝 (t = 0 은 reset) 의 준비 +
모델 act + env 결정을 겹치지 않는 단계로 나눠 `time.perf_counter` 로 잰다 (항상 켜짐 — 창 밖 구간은 아무것도 안 함). 시뮬레이션 (구조 ·
만료 처리) · 보상 재료 (중복 추격 · 목표 전환) · 통계는 뺀다.

| 단계 | 구간 |
|---|---|
| t_belief_ms | 센싱 · 통신 belief 병합, 통신 그룹, 재결정 원인 · 결정 대상 |
| t_dist_ms | BFS: UAV · depot 장, 그룹 지도 BFS (생존자 · 덩어리 · 생존자끼리 — GNN 간선용 포함), 할당 가능 생존자 슬롯, 할당 입력 |
| t_frontier_ms | frontier DBSCAN, 덩어리 추적 (ghost · 이어 붙임), 덩어리 슬롯 |
| t_obs_gnn_ms | GNN 관측 전용 (노드 · 간선 특징, 패딩, 마스크, 모델 입력 · 그래프 구성) — 모델 없는 조합 0 |
| t_infer_ms | 네트워크 forward + 모델 출력 적용 (role learn 의 역할 단계) |
| t_assign_ms | LLF / CBBA 구조 할당 (+ 규칙 role 의 역할 단계, 모델 안 할당 재현) |
| t_explore_ms | 탐색 1 단계 (utility / minpos / 학습 출력 적용) + 2 단계 (k-medoids + Hungarian) + 매 step 구간 rebalance |

`decision_ms` = 단계 합. 모델 없는 조합 (`cbba_utility` 등) 은 GNN 관측 (`rl_observation`) 을 만들지 않고 할당 입력만 직접 계산한다
(`RoleSimulation.assign_view` — 관측과 같은 함수 `_assign_inputs` / `_assign_team`, 결정 결과는 같음, `tests/role/test_stage_timer.py`).
`--timing` 결과: `timing_per_event.csv` (이벤트마다 단계 ms · 결정 UAV 수 · 그룹 크기 · 알려진 생존자 수 · 덩어리 수), `tables/compute`
(파라미터 수 · 추론 ms / UAV 결정 · 단계 ms · 이벤트 수, 평균 [95% CI]), `figures/fig_compute_breakdown`, `meta.json` (CPU · 버전 · 다른
python 프로세스 — 있으면 경고). 일반 실행의 결정 시간 열 (table_all · summary) 은 병렬 실행 중 값이다.
맵 크기 같은 그 밖의 조건 비교는 `mc_evaluation/config/env_mc.yaml` 의 rows · cols · num_targets · max_targets ·
UAV 수 (agents 목록) · target_golden_time 을 바꿔서 main_mc 로 실행한다 (조건마다 `--tag` 를 다르게, max_targets ≥ num_targets 상한 —
작으면 시작할 때 에러). 실제 실행 env 는 시작할 때 콘솔과 meta.json `run_env` 에 출력된다.

GUI Model 창: 맨 위 Source, (Saved models) Role [learn][llf][cbba] · Rescue [learn][llf][cbba] · Explore
[learn][utility][minpos] — Role 이 llf / cbba 면 Rescue 는 음영 (고를 수 없음, 값 = Role). learn 구성요소가 있으면 그 조합 best_model
폴더의 model_vXX 목록 + "run <조합> (no model)" (모델 없이: role learn 이면 역할 = 대체 규칙 `rule_role`, 구조 · 탐색 = 그 조합의 할당 /
규칙 — 장면 · 할당 규칙 확인용), 없으면 (`cbba_utility` 등) "run <조합> (no model)" 하나.
CBBA 번들 경로 (rescue cbba 조합 — role cbba 포함, 기본 켜짐, L 토글): UAV → 번들[0] (실선, 실행 중) → 번들[1] → … (같은 UAV 색 점선, 예약),
생존자 옆 방문 순서 번호, UAV 카드에 번들 목록 — 매 step sim.bundle 그대로.

## 점검

```bash
python -m tests.role.test_config          # yaml 구조 · 학습용 / GUI / 평가 사본 값 일치
python -m tests.role.test_role_env        # env · 보상 합
python -m tests.role.test_gnn             # 그래프 구성 · attention · 세 네트워크 독립 / gradient
python -m tests.role.test_rewards         # 보상 · SMDP GAE (역할 이탈 시 구간 종료)
python -m tests.role.smoke_role_policy    # 학습 경로 (모델 조합 3 가지: rollout · 재생 logits · loss · learn 네트워크만 갱신) — 설치 확인용
python -m tests.role.test_decide_order    # 번호 순 결정 (rescue learn 은 UAV 마다 역할 -> 구조 / 탐색 1 단계) · utility 탐색 n_m 갱신 · 모델 = env 순서 (마스크 위반 0)
python -m tests.role.test_rule_role       # 규칙 role (cbba_utility · llf_minpos): 이름 검증 · 용량 > 0 전원 할당 참여 · 배정만 RESCUE · CBBA 재할당 규칙
python -m tests.role.test_rescue_assign   # LLF 매칭 · RESCUE 마스크 · fallback EXPLORE / RETURN · CBBA 이벤트 "2" · 번들 해제
python -m tests.role.test_explore_order   # MinPos · utility 점수 · 2 단계 Hungarian
python -m tests.role.test_cbba            # CBBA (용량 · 마감 순서 · 충돌 · 재계획) · learn_cbba_utility 마스크 / fallback
python -m tests.role.test_energy_invariant  # 에너지 고갈 없음 (무작위 정책 · llf_minpos 각 50 에피소드, e >= d_kn) + 귀환 원인 비율
python -m tests.role.test_target_layout    # 실종자 배치 (왕복 가능 셀 · 중복 없음 · cluster 가 uniform 보다 촘촘 · 고정 배치)
python -m tests.role.test_kappa           # U 노드 κ (세 네트워크 공통 정의, 한 대 재결정)
python -m tests.role.test_belief_rescue   # 결정의 구조 상태 = belief (모르는 그룹은 후보 유지 · 센서 / 연결로 알면 "4")
python -m tests.role.test_dup_chase      # 중복 추격 penalty (매 step, 실제 지도 BFS · 구조 뒤 · 동률) · U 노드 10 차원 · 메모리 노드 모델 로드 에러
python -m tests.role.gui_bundle_check     # GUI CBBA 번들 경로 (헤드리스, results/gui_check/cbba_bundle.png)
python -m tests.role.test_fast_paths      # 결정 시간 최적화가 값을 안 바꾸는지 (BFS 장 캐시 · 무효화, GNN 추론 경로 = 원래 계산)
python -m tests.role.test_stage_timer     # 결정 시간 단계 (배타 구간 · 단계 합 = 창 시간) · 모델 없는 조합은 관측 없이 같은 할당 입력
```
(그 밖의 점검: `tests/role/test_*.py`, `tests/eval/test_parallel_equiv.py`,
`tests/eval/test_mc_comparisons.py` (비교 구성 · 학습 seed 통계 · replot 거부), GUI 헤드리스 `smoke_role_gui*.py` · `gui_check.py`.)

결정 시간 단계 측정은 `python main_mc.py --timing` (위 Monte Carlo 절). 추론 (no_grad) 은 같은 값을 더 적은 계산으로 낸다 — GNN 패딩 자르기 · 마지막 층의 안 쓰는 출력 생략 · 합친 투영
(`models/role/gnn.py`), 평가 경로의 critic 생략 (`LightPolicy`), BFS 장의 지도 내용별 캐시 (`env/role/explore.py`).
학습 재생 (gradient) 은 원래 계산 그대로.

## 재결정 트리거 (env/role/simulation.py — 설정은 role.yaml env_config.events)

| 원인 | 조건 | 재결정 대상 | goal_valid |
|---|---|---|---|
| periodic | t % `period` == 0 (t = 0 포함, 기본 10) — 이벤트와 독립 | alive UAV 전원 (RETURN · 용량 0 포함) | 유지 |
| "1" 생존자 증가 | 그룹 멤버 누구든 자기 직전 belief 보다 아는 생존자가 늘었고 (탐색 발견 / 통신 병합), 그중 미구조 · 미만료 · 그룹이 제때 닿음 · 그룹 RESCUE 가 안 맡음 | 그룹 전원 (역할 무관) | 유지 |
| "2" 구조 완료 | 그 UAV 가 구조 | 그 UAV | 꺼짐 |
| "3" 재보급 + 충전 완료 | RETURN 으로 depot 도착 · 재보급 + 충전 | 그 UAV | 꺼짐 |
| "4" 목표 무효 | RESCUE: conflict / 다른 UAV 구조 / 만료 / 도달 불가, EXPLORE: 덩어리 소멸 / 구간 없음 / exploration complete | 그 UAV | 꺼짐 |
| "5" 강제 귀환 (E5) | 이동 전 e − drain < drain · d_kn(다음 셀) → 그 step 에 RETURN 으로 바꿔 d_kn 경로로 (맡던 생존자 · 번들 해제) | 그 UAV (역할 마스크 RETURN 만, depot 도착까지 다른 원인 제외) | 꺼짐 |

- 결정은 전역 구조 상태 (`rescued_at`) 를 보지 않는다 (env/core/beliefs.py): 할당 후보 · 아는 생존자 (`_assignable` · `_known_victims`) 의
  "미구조" = UAV 의 belief `beliefs.rescued[i]` (직접 구조 / 그 칸을 센서로 봄 / n-hop 병합). 다른 그룹이 구조한 생존자는 알기 전까지
  후보로 남고, 쫓던 UAV 는 그 칸을 보거나 구조한 그룹과 연결되는 step 에 "4" (다른 UAV 구조) 로 재결정한다. 이미 구조된 칸에 도착해도
  구조 · 용량 소모는 없다 (물리 판정 `Target.active`). 만료는 마감 시각으로 각자 계산 가능하므로 전역 `expired_at` 을 쓴다.
- 그룹의 발견 수 (exploration complete · ρ) 도 belief: D_i = {m : known_free[i][m.pos]} ∪ beliefs.rescued[i] — 미발견 상태로 만료된
  생존자도 그 칸을 보면 센다 (전역 발견 `Target.discovered` 는 보상 · 평가 · critic 입력에만).

- 재결정하면 역할부터 하위 할당까지 다시 한다 (RESCUE: 자기 현재 목표도 후보, EXPLORE: 지금 덩어리도 후보로 1 단계 → 구간 분할 → 2 단계).
- 같은 생존자 / 덩어리를 다시 고르면 학습 표본이 아니다 (rescue / explore valid 0).

## 결정 흐름 · 할당 (env/role/simulation.py _decide, policies/ — 설정 task.yaml explore · cbba)

한 이벤트 (주기 / "1" = 그룹 전원, "2" / "3" / "4" = 그 UAV 하나) 안에서 재결정 UAV 는 그룹 안 번호 오름차순 (env · 모델 같은 순서 ·
같은 함수). 흐름은 rescue 모드에 따라 둘:

- **rescue learn** (`learn_learn_learn`) — UAV 한 대씩 역할 네트워크 → RESCUE 면 바로 구조 네트워크로 생존자, EXPLORE 면 바로 탐색
  네트워크로 1 단계 덩어리 → 그 결과를 반영한 뒤 다음 UAV (뒤 차례의 역할 · 구조 · 탐색 그래프에 앞 차례 선택이 보이고, 아직 결정하지
  않은 뒤 차례 UAV 는 이전 역할 · 목표 그대로 보인다). 그다음 4 번.
- **rescue llf / cbba** (`llf_minpos` · `cbba_utility` · `learn_llf_minpos` · `learn_cbba_utility`) — 1 → 2 → 3 → 4:

1. **역할 단계** — 재결정 UAV 를 번호 순으로 역할만 (학습, κ 반영 — RESCUE 마스크 |A_g| > n^res_<i: 그룹 누군가가 마감 안에 닿고
   재결정하지 않는 UAV 가 맡지 않은 생존자 수 > 앞 차례 RESCUE 수, 목표 = 현재 위치 · κ 1).
   규칙 role (role llf / cbba): 역할 네트워크 · 마스크 없이 용량 0 또는 강제 귀환 (E5) 이면 RETURN, 나머지는 모두 RESCUE 후보로
   2 번에 참여 (용량 · 에너지가 남았는데 스스로 RETURN 하는 경우는 없다). 이벤트 판정은 learn 조합과 같다.
2. **구조 할당** (`policies/rescue_assign.py`, env 만) — 이번에 RESCUE 를 고른 UAV 끼리:
   - llf = LLF 매칭: 남은 생존자 중 σ_k = max_i (τ_k − t − d_ik) 최소 (동률 번호) 를, 마감 안에 닿는 남은 UAV 중 (거리, −용량,
     번호) 최소에게 — 쌍을 빼고 반복 (한 대면 (여유 시간, 번호) 최소).
   - cbba = 이번 RESCUE UAV (번들을 전부 내려놓고 다시 입찰) ∪ 재결정하지 않는 RESCUE UAV (실행 중인 첫 항목만 유지, 나머지 다시
     입찰) 의 합의 — 주기 · 모든 이벤트 공통. 번들 해제 (RESCUE 가 아닌 역할 · fallback · 다시 못 딴 생존자) 로 풀린 생존자가 있으면 같은 step 에 그룹의 RESCUE UAV 전원 (첫 항목 유지) 으로 한 번 더 합의.
   - 후보 = 각 UAV 의 생존자 슬롯 (rescue_mask, s_max 개). 배정받지 못한 UAV 는 fallback: 탐색 가능하면 EXPLORE, 아니면 RETURN
     (role learn = `rescue_fallback`, 규칙 role = `rule_unassigned`).
3. **탐색 1 단계** — EXPLORE 인 UAV (fallback 포함) 를 번호 순으로, 고를 때마다 담당 수 n_m 갱신:
   utility = 점수 (N_m/(n_m+1))/(d_im+1)^α 최대 (N_m = 추정 담당 셀을 뺀 셀 수) (`order_dist_alpha`, 동률 큰 덩어리 → 슬롯 → 거리),
   minpos = MinPos (rank_im = 같은 그룹 EXPLORE UAV 중 d_jm < d_im 인 수, argmin (rank, d), 동률 슬롯 — 앞 차례 선택은 순위에 영향
   없음). learn 탐색과 같은 explore 마스크.
4. **탐색 2 단계** (모든 결정이 끝난 뒤 한 번) — 덩어리 참여자 전원을 구간까지 BFS 거리 합 최소 1:1 Hungarian (seg_front 순서, goal 우대 없음).

- 대표 셀 (측지 medoid, `env/role/clusters.py geodesic_medoid`): r(S) = argmin_{p∈S} Σ_{p'∈S} d_S(p, p') (d_S = S 의 셀만 지나는
  8-연결 BFS, 동률이면 셀 인덱스가 작은 쪽). 세그먼트의 medoid (`cluster_medoid`, 분할 · rebalance 보정 뒤 다시 계산) 와 덩어리의
  r(C_k) (`blob_rep`, 추정 담당 셀을 뺀 셀 기준) 가 모두 이 정의. 클러스터 값 (F 노드 위치 · 크기, U–F · F–F · S–F 거리, critic
  nearest_cluster_dist · largest 크기, utility 의 N_m, r(C_k)) 은 추정 담당 셀 (ghost) 을 뺀 셀 기준 (덩어리 슬롯 순서 · k_max 자르기는
  DBSCAN 덩어리 전체 크기 순) — F 노드 위치 = 덩어리 대표 셀 r(C_k) (관측 `k_rep`).
  UAV 목표 좌표 (goal_point, U 노드 g_l) = 실제 이동 목표: RESCUE = 목표 생존자, RETURN = depot, EXPLORE = 지금 따라가는 이동 목표 셀
  (latch 된 goal 셀), 없으면 고른 덩어리에서 그 UAV 기준 가장 가까운 셀, 그것도 없으면 현재 위치. 순차 디코딩 중 1 단계를 고른 UAV 는
  고른 덩어리의 `k_pos` (자기 관측 = 자기 기준 가장 가까운 셀, 도달 가능 셀이 없으면 r(C_k)).
- 노드 특징 (`env/role/graph_obs.py`): U 10 = [x, y, c/c_max, 역할 one-hot 3, g_l (2), depot BFS, κ], S 4 = [x, y, 골든타임 경과,
  claim], F 4 = [r(C_k) x, y, size, claim_frac]. claim = κ = 1 인 그룹 팀원 (결정 UAV 자신 제외) 의 목표 생존자면 1,
  claim_frac = κ = 1 인 팀원 (자신 제외) 중 그 덩어리에 배정된 수 / 그룹 UAV 수 — 모델이 순차 디코딩 차례마다 계산 (rescue llf / cbba
  에서 역할만 고른 UAV 는 목표가 없으므로 claim 에 들어가지 않는다).
- 그룹 context c_i = [ρ, η, ν, c_bl, c_dem, ω, t/T_max] (7) (ω = 결정 UAV 의 그룹 연결도 (|U_i| − 1)/(|U| − 1), 관측 `team_omega`;
  c_bl = backlog = min(1, 그룹이 아는 발견 · 미구조 · 미만료 생존자 수 / (그룹 UAV 구호 물품 합 + 1)), 관측 `team_backlog`;
  c_dem = 수요 비율 |M| / (|M| + |U| · q_max) (|M| = 에피소드 전체 실종자 수 N_T, |U| = 팀 전체 UAV 수, 에피소드 상수), 관측 `team_demand`):
  η = 1 − (그룹 지식이 관측한 free + 장애물 셀) / (맵 전체 셀 N_r · N_c) — 실제 free 셀 수를 쓰지 않는다.
- 그래프 U 노드 = 결정 UAV 의 현재 통신 그룹 멤버 (그룹 밖 UAV 는 그래프에 없음), U 노드 입력 11 차원 (`env/role/graph_obs.py U_FEATURES`
  = [x, y, q/q_max, e/B, 역할 one-hot 3, 목표 (x, y), d_kn depot BFS, κ]). U–U 간선 = (Δx, Δy, BFS) (BFS = UAV 별 BFS 장에서 읽음).
- 관계 5 개 (`models/role/net.py RELATIONS`): U2U (그룹 전체), U2S, U2F (그룹 UAV × 노드 전체), S2S (BFS kNN k = `knn_k`, 양방향),
  S2F (덩어리마다 BFS 로 가장 가까운 생존자 k 개에게서 받음, dst 기준 kNN) — S2U · F2U · F2F · F2S 없음 (U 노드는 U2U 로만 갱신).
- GNN 구조 설정 (`env.yaml model.custom_model_config.gnn`): `knn_relations` (기본 [S2S, S2F]) — 켤 kNN 관계. 끈 관계는 env 도 그
  간선 거리 (`ss_dist` / `sf_dist`) 를 계산하지 않고 1 로 채운다 (관측 키 · shape 는 그대로). 평가에서는 체크포인트의 값을 따른다.
  `edge_update` (기본 false) — true 면 U–S / U–F 간선을 층마다 갱신, false 면 rescue / explore pointer key 의 간선은 encoder 임베딩.
  `n_layers` (기본 1) — 메시지 전달 층 수.
- critic 전역 입력에 팀 평균 에너지 (1/|U|) Σ e^i / B 와 수요 비율 c_dem — role critic `critic_global` 7, task critic `critic_task_global` 5.

## 배터리 · 귀환 (env/role/simulation.py — 설정 env.yaml env_config)

- 에너지 e^i: 시작 B (`battery_capacity` 150), 매 step `battery_drain` (1) 소모 (이동 · 정지 모두), depot 에서 구호품과 함께 B 로
  충전 (머무는 UAV 는 매 step 충전). e < 0 은 에러가 아니라 info `energy_depleted` 로 센다 (명제상 0 — `tests/role/test_energy_invariant.py`).
- 귀환 거리 d_kn: 신념 지도에서 관측된 free 셀만 지나는 8-연결 BFS (미지 · 장애물 통과 불가), 그룹 지도마다 step 당 한 번 (캐시).
  RETURN 이동 경로 (매 step 다시 계산한 장을 따라 내려감) · 강제 귀환 판단 · U 노드 depot_bfs 에만 쓴다.
- 강제 귀환 E5: 이동 전에 e − drain < drain · d_kn(다음 셀) 이면 다음 셀로 가지 않고 RETURN 으로 바꿔 d_kn 경로로 이동, 맡던
  생존자 claim · CBBA 번들 해제. 다음 step 재결정 원인 "5" (역할 마스크 RETURN 만 — 학습 정책은 선택지 하나), depot 도착 ("3") 까지
  다른 재결정 원인에서 제외. 불변식 e^i_t ≥ drain · d_kn(p^i_t) 이라 고갈이 없다.
- 에너지 실현 가능성 ε^i(p) = 1[e^i_t ≥ drain (d(p^i_t, p) + d_kn(p, p_dep))] (d = 미지 통과 BFS, d_kn 도달 불가면 ε = 0): 구조
  후보 (victim_slots · |A_g| — 에너지 조건을 만족하는 결정 UAV 기준) · 탐색 후보 (덩어리의 가장 가까운 셀 k_pos) 에서 뺀다.
  LLF 는 후보 슬롯이 이미 ε 를 반영하므로 σ_k 의 min · 배정도 ε = 1 인 UAV 만 본다. CBBA 는 경로 길이 + 마지막 생존자 → depot (d_kn) >
  e 인 삽입을 입찰하지 않는다. MinPos / Utility 는 후보 덩어리만 제한 (점수 그대로).
- 역할 마스크 RETURN: 물품 0 · 부분 귀환 · 나머지 모두 막힘 · e / B ≤ `return_energy_frac` (0.5, 자발적 충전 귀환 — 규칙 파이프라인은
  스스로 고르지 않음) · E5 (RETURN 만).
- 귀환 원인 (info `event_stats.return_causes`, 학습 custom metric `ret_<원인>_frac`): return_supply (물품 0) · return_energy (E5) ·
  return_voluntary_energy (학습 정책이 e / B ≤ 기준에서 RETURN) · return_no_candidate (후보 없음) · return_partial (부분 귀환).
- GUI: 지도 UAV 아래 배터리 막대 (e / B > 0.5 초록, > 0.25 주황, 그 밖 빨강 — `gui/colors.py`), E5 중이면 빨간 사각 테두리,
  RETURN 경로는 짧은 점선 (d_kn), 로봇 카드에 구호품 q / q_max · 에너지 e / B · 귀환 원인, 위쪽에 배치 정보 (layout, K, σ, ρ_bg).
  Assign Plots 에 `energy` (UAV 별 에너지 계단형, E5 x, 충전 ^).
- 역할 디코더: logits = ξ_dec(h_i ‖ ξ_ctx(c_i) ‖ s^S_i ‖ s^F_i). s^S_i = 후보 생존자 multi-head attention 요약 (head 수 =
  `gnn.attn_heads`, 인코더 집계와 같은 방식) — q_i = W_Q [h_i ‖ ξ_ctx(c_i)], k_j = W_K [h_j ‖ e_ij], v_j = W_V [h_j ‖ e_ij] (U–S 간선)
  를 head 마다 D / H 로 나눠 softmax_{j∈M_i}(q·k / √(D / H)) 로 v 가중합, head 를 이어 붙여 W_O. M_i = 그 차례의 rescue_mask
  (같은 그룹 앞 차례가 고른 생존자 제외). s^F_i 는 후보 덩어리 (U–F 간선, explore_mask) 로 같은 방식 (S · F 가 각자 가중치). clip 없음,
  후보가 없으면 0 벡터. 가중치는 역할 네트워크 안에만 있다.
- U 노드 κ (마지막 특징, 세 네트워크 공통): 1 = 이번 이벤트에서 재결정하지 않음 또는 앞 차례에 결정을 끝냄 (rescue learn 은 역할 +
  생존자 / 덩어리까지), 자신 0.
- CBBA 경로 점수 Σ λ^(τ_ij − t) (마감을 넘기는 삽입 불가), 번들 길이 ≤ 남은 용량, 그룹 안 동기 합의 (동률 = 번호 작은 UAV),
  재결정 UAV 는 번들 전부 재입찰 · 재결정하지 않는 RESCUE UAV 는 실행 중인 첫 항목만 유지, 통신 그룹이 합쳐지면 다시 합의.

## 보상 (요약, env/role/simulation.py — 설정은 role.yaml / task.yaml 의 env_config.rewards)

| 네트워크 | 보상 (step 갱신 후 상태) |
|---|---|
| role | (\|ΔR_t\| − w_x\|ΔE_t\|)/N_T + (w_d/N_T²)·Σ_{k∈ΔF_t} 1[τ_k − t > r_sen] (r_sen = 센서 범위) − (w_sw/N_T)·1[자발적 역할 전환]. SMDP 할인 γ_r = `role_gamma` |
| rescue (RESCUE 인 step) | −(w_q/T_max)·\|F_t \ (R_t ∪ E_t)\|/N_T − (w_x/N_T)·\|ΔE_t ∩ F_t\| − (w_dup/T_max)·1[중복 추격_{i,t}] − (w_ts/N_T)·1[자발적 목표 전환] |
| explore (EXPLORE 인 step) | −(w_u/T_max)·\|S \ F_t\|/(N_T − \|E_t \ F_t\|) − (w_ts/N_T)·1[자발적 목표 전환] |

집합은 전역 (S 전체 생존자, F 발견, R 구조, E 만료). 중복 추격 (매 step, 개인, 학습 보상 전용 — 전역 정보, `_dup_chase`):
그 step 에 실제로 향한 생존자 m 이 (A) 이미 다른 UAV 에게 구조됨, 또는 (B) 같은 m 을 향한 다른 RESCUE UAV (그룹 무관) 가 실제 지도
BFS 로 더 가까움 (같으면 번호 큰 쪽) — 그 step 에 구조를 완료한 UAV 는 제외, w_dup 기본 1.0. RETURN step 의 task 보상은 0. rescue / explore critic 은 학습 전용 전역 입력
`critic_task_global` = [미발견 비율, 대기 비율, t/T_max, 팀 평균 에너지, c_dem] 을 받는다 (actor 는 읽지 않음).

## 평가 결과 위치

```
results/
├── mc_evaluation/<YYYYMMDD_HHMMSS>_<tag>/     ← main_mc.py
│   ├── tables/<비교 id>_main.{csv,md,tex}       ← 비교의 방법 x 표 지표: 평균 [95% CI] + 학습 seed 간 표준편차 (tex: booktabs, 가장 좋은 값 굵게)
│   ├── tables/<비교 id>_pairs.{csv,md,tex}      ← 짝 x 표 지표: 차이 · 95% bootstrap CI · 승무패 · Wilcoxon p · 학습 seed Welch CI · 분리 여부
│   ├── figures/<비교 id>/fig_{paired_bar,explored_bar,roles,cumulative,expire_cause,conflict}.pdf|png|csv   ← 비교의 figures
│   ├── table_all.{csv,md}                        ← 부록: 모든 방법 x 지표 (구조율 · 만료 수 · 시간 · 동시 추격 · 결정 시간 · CBBA · fallback),
│   │                                               평균 ± 표준편차 (+ 학습 seed 열), 결정 시간 각주 (병렬 실행 값 — 비교는 --timing)
│   ├── per_seed.csv / progress.csv               ← 정책 (방법 · 학습 seed) x 평가 seed 원자료 · 진행률 10 % 구간 (캐시 — --replot)
│   ├── summary.csv / summary.txt                 ← 방법 x metrics 평균 · 표준편차 · 95% CI / 비교 표 · table_all (콘솔 출력과 같음)
│   └── config.yaml / command.txt / meta.json     ← 실제 설정 + 해석된 방법 · 비교, 실행 명령, 정책 · 실제 env · 결정 시간 측정 장치 · git
│                                                   (comparisons 구성 이전의 결과 폴더는 --replot 할 수 없음)
├── mc_evaluation/<YYYYMMDD_HHMMSS>_<tag>_sweep/   ← main_mc.py --sweep: table_sweep_<param>.{csv,md} (값 x 지표 x 방법),
│                                                   figures/fig_sweep_<param>.* (지표별 패널), figures/<combined name>.*
├── mc_evaluation/<YYYYMMDD_HHMMSS>_<tag>_scale/   ← main_mc.py --scale: table_scale(_pairs).{csv,md,tex}, figures/<scale.figures name>.*,
│                                                   per_seed.csv (scale 열 — --replot), config.yaml (배율별 env), meta.json (배율별 시간)
├── mc_evaluation/<YYYYMMDD_HHMMSS>_<tag>_timing/  ← main_mc.py --timing: timing_per_event.csv, per_seed.csv, tables/compute.{csv,md,tex},
│                                                   figures/fig_compute_breakdown.*, meta.json (하드웨어 · 버전 · 단계 합 점검)
├── gui_evaluation/                               ← GUI G 키 임무 할당 그래프
├── gui_check/                                    ← tests/role/gui_check.py · gui_bundle_check.py · smoke_role_gui_rule.py 화면
└── _pre_belief/mc_evaluation/                    ← belief 결정 경로 변경 (b9d6062) 전 main_mc 결과 (보관)
```

- 평가 환경 설정: `mc_evaluation/config/{env,role,task}_mc.yaml` 을 env → role → task 순으로 합친 값 (모든 정책에 같은 env,
  구성요소 모드만 정책마다 — 모델 메타데이터). 실행 설정 (seed · mode · workers · bootstrap · 그림) 은 `mc.yaml`. 평가 env yaml 은 training/config 와
  같은 값으로 유지 (`tests/role/test_config.py`, 다르게 둘 키는 그 파일의 `ALLOWED` 에 추가). 조건을 바꾸려면 평가 env yaml 을 고친다.
  체크포인트는 가중치와 관측 shape 를 정하는 키에만 쓴다: state_size · local_channels · global_downsample · cluster.k_max 가
  평가 env 와 다르면 체크포인트 값으로 고정해 meta.json `forced_checkpoint_keys` 에 남기고, 모델 파라미터와 무관한 크기 키
  (FREE_KEYS = rows · cols · max_targets · max_episode_len · s_max, `eval_common/checkpoint_policy.py`) 는 평가 yaml 값을 그대로 쓴다
  (s_max 는 모델의 gnn.s_max 도 같은 값으로 맞춰 만들고, 체크포인트와 다르면 run_env 에 "32 (checkpoint 16)" 처럼 표시 — 구조
  할당 (LLF / CBBA) 의 후보 슬롯 (victim_slots) 도 s_max 개라 같이 바뀐다).
- 같은 seed 에서 모든 정책의 초기 상태 (맵 · depot · 조난자 · 골든타임 · UAV) 가 같은지 확인한다.

결과 열 (per_seed.csv = 에피소드 하나):

| 열 | 뜻 |
|---|---|
| rescue_rate / expire_rate / discover_rate / explored | 구조 · 만료 · 발견 조난자 비율 (N_T 대비), 탐색한 free 셀 비율 |
| rescue_time_mean / golden_slack_mean | 구조 시각 평균, (마감 - 구조 시각) / 골든타임 평균 (구조된 조난자) |
| discover_to_rescue_mean / undiscovered | 구조된 조난자의 발견 → 구조 step 평균, 끝날 때 미발견 생존자 수 |
| conflict_concurrent (_same_group / _cross_group) | 동시 추격: 새 구조 목표 결정 시점에 다른 UAV 가 같은 생존자를 쫓는 중 (전역 기준, 결정당 1 회; 같은 그룹은 마스크상 0) |
| wasted_trips / wasted_steps | 헛걸음: 추격 중 다른 UAV 가 먼저 구조해 끝난 추격 수, 그 추격들 동안 움직인 step 합 |
| conflict_reward / rescue_decisions / *_per_dec | 보상 기준 중복 추격 step 수 (학습 보상 task_conflict 와 같은 판정 `_dup_chase`, UAV-step), 새 구조 목표 결정 수, 결정 1 회당 비율 |
| rescued_per_uav / decisions / infer_ms_per_uav | UAV 당 구조 수, 결정 수, 네트워크 추론 시간 (t_infer 합) / 결정 UAV 수 (모델이 있는 방법만) |
| cbba_rounds / cbba_cap_hits | CBBA 합의 1 회당 번들이 바뀐 라운드 수 평균, 라운드 상한 도달 수 (rescue cbba 조합만, 참고) |
| rescue_fallback (_explore / _return) | 구조 할당을 못 받은 RESCUE UAV 수와 그중 EXPLORE / RETURN 으로 간 수 (role learn + rescue llf / cbba 조합만) |
| rule_unassigned (_explore / _return) | 규칙 role 조합: 할당에 참여 (용량 > 0) 했지만 배정받지 못한 수와 그중 EXPLORE / RETURN 으로 간 수 |
| role_decisions, trunc_decisions_S, trunc_frac_S | 역할 결정 수, 그중 할당 가능 후보 > s_max 인 결정 수 · 비율 |
| dropped_S (= dropped_reachable_S), dropped_S_per_dec | 잘린 할당 가능 후보 수 합 · 결정당 (후보 조건이 골든타임 안 도달이라 reachable 과 같음) |
| dropped_urgent_S, best_dropped_S | 잘린 후보 중 남은 후보보다 급한 수, 규칙 기준 (여유 시간 최소) 선택이 잘린 쪽에 있던 결정 수 |
| s1_decisions, trunc_decisions_K, trunc_frac_K, dropped_K, dropped_K_cells | explore 1 단계 결정 기준 덩어리 > k_max 잘림 (덩어리 수 · frontier 셀 수) |
| s_nodes_overflow | 그룹이 아는 미구조 생존자 전체 > s_max 인 역할 결정 수 (예전 survivor_truncated, S 노드 넘침) |
| ub_loose / ub_edf / rescue_over_ub | depot 에서 골든타임 안 도달 가능 비율, 전지적 EDF 스케줄 (가장 먼저 비는 UAV → 도달 가능한 조난자 중 마감 최단) 구조율, 구조율 / ub_loose |
| group_size_mean / n_groups_mean / isolated_frac | 통신 그룹 평균 크기 · 수, 혼자인 UAV 비율 (step 평균) |
| expire_undiscovered / unassigned / assigned_rate | 만료 원인: 미발견 / 발견했지만 미배정 / 맡고 있던 중 (N_T 대비) |
| expired / discover_time_mean / cbba_rounds_max | 만료 수, 발견된 생존자의 첫 발견 step 평균, 에피소드 안 CBBA 합의 1 회 라운드 수 최댓값 |
| dist_clip_frac | 관측 거리 특징 d / d_max 중 1 을 넘어 잘린 비율 (도달 가능한 거리만, 모델 없는 조합은 nan — 규모 확장 점검) |
| decision_ms / decision_events / t_<단계>_ms | 재결정 이벤트당 결정 시간 (ms, 단계 합 — 위 결정 시간 절), 이벤트 수, 단계별 ms / 이벤트 |

## 설치 상세 (새 컴퓨터, Windows + Anaconda 기준)

Python **3.8** 전용이다. gym 0.19 의 메타데이터 버그 때문에 pip / setuptools / wheel 을 먼저 낮춘다.

```powershell
conda create -n exploration_rescue python=3.8 -y
conda activate exploration_rescue
python -m pip install "pip<24.1" "setuptools==65.5.0" "wheel<0.40.0" setuptools_scm   # PowerShell 은 < 때문에 따옴표 필수
#   setuptools_scm: --no-build-isolation 일 때 gpustat(ray 의존성) 빌드에 필요

# torch: CPU 권장 (모델이 작아서 GPU 이득이 거의 없고, CUDA 빌드는 워커마다 메모리를 수 GB 씩 먹는다)
pip install torch==1.8.1+cpu -f https://download.pytorch.org/whl/torch_stable.html
#   GPU 를 쓰려면 (RTX 30 시리즈까지): torch==1.8.1+cu111 + yaml num_gpus: 1

pip install -r requirements.txt --no-build-isolation
python -m tests.role.smoke_role_policy                                        # 설치 확인
```

### Windows 에서 자주 나는 문제

| 증상 | 원인 / 해결 |
|---|---|
| `Redis has started but no raylets have registered yet` (raylet.err 에 `node_manager_hostname contains invalid UTF-8`) | **PC 이름에 한글** → 설정 > 시스템 > 정보 > 이 PC 이름 바꾸기 (영문) 후 재부팅 |
| `FileNotFoundError: [WinError 2]` (ray `_autodetect_num_gpus`) | Win11 에 WMIC 없음 → `train.py` 가 GPU 수를 직접 넘기도록 이미 처리됨 |
| `module 'numpy' has no attribute 'object'` | numpy 1.24+ → `pip install numpy==1.23.5` |
| `WinError 1455 페이징 파일이 너무 작습니다` / `LOW MEMORY` | CUDA torch + 워커 많음 → CPU torch 로 바꾸거나 `num_workers` 줄이기 / 가상 메모리 늘리기 |
| `No module named 'training'` | 레포 루트에서 실행하거나 `python training/train.py` (스크립트가 루트를 경로에 추가함) |

### Linux 에서 나는 문제

`include_dashboard=False` 여도 Ray 1.3 의 raylet 은 노드마다 dashboard agent 를 띄운다. 아래 에러는 이 agent 가 죽었다 살아나기를 반복하는 것이라 **학습 자체는 진행되지만** 로그가 계속 쌓인다. 둘 다 `requirements.txt` 에 버전을 고정해 두었다.

| 증상 (`(raylet)` 로그, `The agent on node ... failed`) | 원인 / 해결 |
|---|---|
| `module 'aioredis' has no attribute 'create_redis_pool'` | aioredis 2.x → `pip install aioredis==1.3.1` |
| `socket.gaierror: [Errno -5] No address associated with hostname` (`prometheus_client/exposition.py`) | prometheus_client 0.14+ → `pip install prometheus_client==0.13.1` |
| `CryptographyDeprecationWarning: Python 3.8 is no longer supported` / `Not all Ray CLI dependencies were found` | 경고일 뿐, 무시 |

### 동작 확인된 버전 (2026-10, Linux, Python 3.8.20)

| 패키지 | 버전 | 패키지 | 버전 |
|---|---|---|---|
| ray | 1.3.0 | aiohttp | 3.7.4 |
| gym | 0.19.0 | aioredis | 1.3.1 |
| torch | 1.8.1+cu111 | prometheus_client | 0.13.1 |
| numpy | 1.23.5 | redis | 4.1.4 |
| protobuf | 3.20.3 | pygame | 2.6.1 |
| matplotlib | 3.7.5 | | |
| pip / setuptools / wheel | 24.0 / 65.5.0 / 0.38.4 | | |

`num_workers` 는 (CPU 코어 수 − 4) 정도, 워커 하나당 RAM 약 0.5 GB (CPU torch 기준).

# 환경 상세

## 맵 / 조난자 생성 (`env/core/map_gen.py`)

- `map_mode: random` 이면 **매 에피소드 장애물 맵을 새로 생성**: 랜덤 직사각형(건물/비행금지구역)을 `obstacle_ratio`
  (기본 20 ~ 30%) 까지 놓고 → depot 주변 비움 → depot 에서 flood fill(UAV 이동 규칙과 동일) 로 **갈 수 없는 빈 칸은 장애물로 메움**
  → 비율이 범위 안이면 채택, 아니면 재생성. 따라서 갇힌 영역 / 도달 불가 조난자가 생기지 않는다.
- `target_mode: random` 이면 매 에피소드 조난자 수(`num_targets`, 기본 [20, 80]) 와 위치를 새로 뽑는다 — 왕복 가능 셀만
  (실제 지도 depot BFS d* 로 2 d* ≤ B). 배치 `target_layout`: `uniform` (균일) | `cluster` (기본 — 확률 `cluster_uniform_prob`
  0.2 로 균일, 아니면 군집 수 K ~ `cluster_k` [3, 10], 퍼짐 σ ~ `cluster_sigma` [2, 5], 배경 비율 ρ_bg ~ `cluster_bg` [0.05, 0.3];
  조난자마다 ρ_bg 확률로 균일, 아니면 중심 하나에서 BFS 거리 round(|z| σ) 인 셀, 한 셀에 하나). 배치 정보는 info
  `event_stats.layout_*` · 평가 지표 · GUI 에 남는다. 골든타임은 항상 `target_golden_time` 범위에서 매 에피소드 새로.
- depot: `depot` (월드 x, y) 를 주면 고정, 없으면 맵마다 랜덤.
- 학습 중 맵 크기(`rows`, `cols`)는 고정 (critic state 크기). 테스트는 다른 크기 / UAV 수도 가능 (가중치 크기가 맵과 무관).
- GUI: **Change Map** = 새 랜덤 맵 + 조난자, **Targets** = 조난자만 다시, **Reset** = 같은 맵/조난자 재생.

## 좌표계

| 이름 | 축 | 원점 | 쓰는 곳 |
|---|---|---|---|
| **월드 (x, y)** — `env/core/coords.py` | x 오른쪽 +, y 위쪽 + | 맵 중앙 셀 (`row0 = rows//2, col0 = cols//2`) | 설정(`depot`), GUI, RL 관측 위치값 |
| **상대 (dx, dy)** | 월드와 같은 축 | UAV | 노드 특징 dx, dy / waypoint (÷ 창 반폭) |
| 내부 (row, col) | row 아래 +, col 오른쪽 + | 왼쪽 위 | numpy 인덱스, 맵 JSON |

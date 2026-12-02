"""경량 체크포인트 정책 — ray.init / RLlib trainer 없이 가중치만 torch 로 올려 actor 를 실행 (평가 병렬 워커용).

CheckpointPolicy (eval_common/checkpoint_policy.py) 와 같은 결정을 낸다:
    관측 = sim.rl_observation() -> RLlib 전처리기 (Dict 평탄화, 학습 config observation_filter = NoFilter) 와 복원을 거친 것과
    같은 텐서 (_obs_tensors — 관측 공간이 모두 float32 Box 라 왕복을 생략) -> RoleModel (models/role/rllib_model.py, 학습과 같은
    클래스) forward -> 모델이 순차 디코딩한 행동 (greedy = argmax,
    sample = 학습 때와 같은 샘플링) -> sim.step_explicit. RLlib 행동 분포는 모델 행동을 그대로 통과시키므로 생략해도 같다.
모델 경로 (best 모델 폴더 / 학습 체크포인트) 는 eval_common/model_loader.py load_model 로 읽는다 — 구성요소 모드
(role learn | llf | cbba · rescue learn | llf | cbba · explore learn | utility | minpos) 와 가중치를 한 번만 정하고,
실행 env_config 가 바뀌면 (UAV 수 N / 맵 / s_max) 모델만 새로 만들어 같은 가중치를 싣는다 (모델 파라미터는 N · 맵 크기 ·
s_max 와 무관 — 실행에 쓰는 actor (learn 인 구성요소) 는 strict, critic · learn 이 아닌 구성요소 네트워크는 shape 다르면 건너뜀).
prepare 가 env_config 에 구성요소 모드와 학습 때의 memory.enabled (모델 메타데이터) 를 넣는다 (learn 이 아닌 구성요소는 env 가 결정, 모델도 그
네트워크를 호출하지 않음).

    p = LightPolicy(model_path, mode="greedy")
    env = p.prepare(env_config, free_keys=())      # 실행 env_config (SHAPE_KEYS 는 체크포인트 값, free_keys 제외, 구성요소 모드) + 모델 준비
    sim = RoleSimulation(env); p.seed(s); done, info = p.step(sim)

RulePolicy(combo) = 모델 없는 조합 (learn 구성요소 없음 — llf_utility · llf_minpos · cbba_utility · cbba_minpos): 같은 인터페이스
(prepare · components · memory_enabled · seed · step, act 없음), 결정은 전부 env (규칙 role · 할당 · 탐색 규칙 — sim.step()).
memory 는 실행 env_config 의 memory.enabled (평가 · GUI yaml 에는 없으니 env 기본값) — 메모리 노드는 GNN 입력이라 행동과 무관.
make_policy(source, mode) = source 가 {"rule": 조합 이름} 이면 RulePolicy, 아니면 모델 경로로 LightPolicy (eval_common/parallel.py).
"""
import copy
import random

import numpy as np

from eval_common.checkpoint_policy import MODES, is_role_config, load_weights, runtime_env_config, components_config


def _obs_tensors(ob, space):
    """env 관측 dict -> 모델 입력 (배치 1, 관측 공간 구조 그대로). RLlib 전처리 (Dict / Tuple 평탄화, float32) 뒤 ModelV2 가
    복원한 것과 같은 값 · shape — 관측 공간이 모두 float32 Box 라 평탄화 · 복원은 값을 바꾸지 않는다 (왕복을 생략)."""
    return _to_tensors(ob, space)


def _to_tensors(ob, space):
    import gym
    import torch
    if isinstance(space, gym.spaces.Dict):
        return {k: _to_tensors(ob[k], s) for k, s in space.spaces.items()}
    if isinstance(space, gym.spaces.Tuple):
        return tuple(_to_tensors(o, s) for o, s in zip(ob, space.spaces))
    assert isinstance(space, gym.spaces.Box) and space.dtype == np.float32, space
    return torch.as_tensor(np.asarray(ob, np.float32).reshape((1,) + space.shape))


class LightPolicy:
    MODES = MODES

    def __init__(self, model_path, mode="greedy"):
        from eval_common.model_loader import load_model, require_memory
        self.spec = load_model(model_path)
        self.checkpoint_path = self.spec.checkpoint
        self.components = self.spec.modes                 # {구성요소: 모드} (COMPONENT_MODES)
        self.memory_enabled = require_memory(self.spec)   # 학습 때 memory.enabled (메타데이터, 없으면 MissingMemory) — env 에 그대로
        self.train_cfg = components_config(self.spec.train_cfg, self.components)
        if not is_role_config(self.train_cfg):
            raise RuntimeError(f"예전 구조 체크포인트는 지원하지 않음: {model_path}")
        if (self.train_cfg.get("observation_filter") or "NoFilter") != "NoFilter":
            raise RuntimeError(f"observation_filter={self.train_cfg['observation_filter']!r} — 경량 경로는 NoFilter 만 지원")
        self.train_env = self.train_cfg.get("env_config", {})
        self.weights = self.spec.weights
        self.trained_n = len(self.train_env.get("agents", []))
        self.name = "model"
        self._models = {}                                  # env 키 -> (prep, model, skipped)
        self.model = self.prep = None
        self.mode = mode

    @staticmethod
    def _key(env):
        import json
        return (len(env["agents"]), int(env.get("s_max") or 16), int((env.get("cluster") or {}).get("k_max", 10)),
                int(env.get("max_targets") or 0), json.dumps(env.get("cbba") or {}, sort_keys=True))

    def prepare(self, env_config, free_keys=()):
        """실행 env_config 로 모델 준비 (같은 관측 shape 면 재사용). 반환 실제 env_config (구성요소 모드 포함).
        self.warnings = 강제 키."""
        from eval_common.model_loader import env_with_components
        run_env, self.warnings = runtime_env_config(self.train_env, env_with_components(env_config, self.components,
                                                                                       self.memory_enabled), free_keys)
        self.env_config = run_env
        key = self._key(run_env)
        if key not in self._models:
            self._models[key] = self._build(run_env)
        self.prep, self.model, self.skipped = self._models[key]
        self.set_mode(self.mode)
        return run_env

    def _build(self, env_config):
        from ray.rllib.models import ModelCatalog
        from ray.rllib.models.catalog import MODEL_DEFAULTS

        from env.role.gym_env import RoleEnv
        from models.role.rllib_model import RoleModel
        env = RoleEnv(dict(env_config, events=dict(env_config.get("events") or {}, log_dir=None)))
        prep = ModelCatalog.get_preprocessor_for_space(env.observation_space)
        mc = copy.deepcopy(MODEL_DEFAULTS)
        mc.update(copy.deepcopy(self.train_cfg.get("model") or {}))
        cmc = mc.setdefault("custom_model_config", {})
        cmc["gnn"] = dict(cmc.get("gnn") or {}, s_max=int(env_config.get("s_max") or 16))
        from training.config_loader import sync_cbba
        sync_cbba(env_config, cmc)                         # CBBA 설정 = env 값 (모델의 탐색 단계 · fallback 재현)
        model = RoleModel(prep.observation_space, env.action_space, 0, mc, "eval_light")
        model.eval()
        model.need_values = False                          # 행동만 쓴다 (critic 생략 — 행동 · logits 는 같음)
        from eval_common.model_loader import actor_prefixes
        skipped = load_weights(model, self.weights, actor_prefixes(self.components))
        del env
        return prep, model, skipped

    def describe(self):
        """조합 요약 + 강제된 설정 (GUI 상태줄 · 로그)."""
        msg = self.spec.describe()
        return msg + (f"  [forced: {'; '.join(self.warnings)}]" if getattr(self, "warnings", None) else "")

    def set_mode(self, mode="greedy"):
        if mode not in MODES:
            raise ValueError(f"mode {mode!r} — {MODES}")
        self.mode = mode
        if self.model is not None:
            self.model.greedy = mode == "greedy"

    @staticmethod
    def seed(seed):
        import torch
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    def act(self, sim):
        """관측 -> 모델 forward -> 행동. 결정 시간 단계 (sim.tm, env/role/stage_timer.py): 관측 · 입력 텐서 · 모델 안 그래프 구성 =
        obs_gnn (그 안의 BFS = dist), 네트워크 forward · 나머지 = infer, 모델 안 구조 할당 재현 = assign."""
        import torch
        tm = sim.tm
        with tm.window_("infer"):
            ob = sim.rl_observation()
            with tm.section("obs_gnn"):
                obs = _obs_tensors(ob, self.prep.observation_space.original_space)
            self.model.net.profile = tm
            try:
                with torch.no_grad():
                    self.model.forward({"obs": obs}, [], None)
            finally:
                self.model.net.profile = None
            a = self.model.last_out["actions"]
            return {h: a[h][0].cpu().numpy().reshape(-1) for h in ("role", "task")}

    def param_counts(self):
        """learn 인 구성요소의 actor 네트워크 파라미터 수 {네트워크: 수} (+ total). critic 은 평가에 쓰지 않아 뺀다."""
        nets = self.model.net.head_networks()
        out = {k: int(sum(p.numel() for p in nets[k].parameters())) for k in nets if self.components[k] == "learn"}
        out["total"] = int(sum(out.values()))
        return out

    def step(self, sim):
        return sim.step_explicit(self.act(sim))


class RulePolicy:
    """모델 없는 조합 (learn 구성요소 없음) — 결정은 전부 env (sim.step(), 규칙 role · 구조 할당 · 탐색 규칙). LightPolicy 와 같은
    prepare / components / memory_enabled / seed / step (act 없음 — GNN 관측을 만들지 않고 env 가 할당 입력만 직접 계산,
    RoleSimulation.assign_view)."""
    MODES = MODES

    def __init__(self, combo, mode="greedy"):
        from eval_common.model_loader import combo_of_name, needs_model
        modes = combo_of_name(combo)
        if modes is None or needs_model(modes):
            raise ValueError(f"{combo}: 모델 없는 조합이 아님 (learn 구성요소가 없는 <role>_<utility|minpos> 만)")
        self.combo, self.components, self.mode = combo, modes, mode
        self.name = combo
        self.memory_enabled = None                         # prepare 가 실행 env 값으로 (행동과 무관)
        self.warnings = []

    def prepare(self, env_config, free_keys=()):
        """실행 env_config = env_config + 구성요소 모드 (memory 는 그대로 — env 기본값)."""
        from env.role.simulation import MEMORY_DEFAULTS
        from eval_common.model_loader import env_with_components
        run_env = env_with_components(env_config, self.components, None)
        self.memory_enabled = bool((run_env.get("memory") or {}).get("enabled", MEMORY_DEFAULTS["enabled"]))
        self.env_config = run_env
        return run_env

    def describe(self):
        from eval_common.model_loader import describe_components
        return describe_components({k: {"mode": v, "path": None} for k, v in self.components.items()}) + " (no model)"

    def set_mode(self, mode="greedy"):
        self.mode = mode

    @staticmethod
    def seed(seed):
        random.seed(seed)
        np.random.seed(seed)

    def step(self, sim):
        return sim.step()


def make_policy(source, mode="greedy"):
    """source = 모델 경로 -> LightPolicy, {"rule": 조합 이름} -> RulePolicy (모델 없는 조합)."""
    if isinstance(source, dict):
        return RulePolicy(source["rule"], mode=mode)
    return LightPolicy(source, mode=mode)

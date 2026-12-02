"""RoleModel — models/role/net.py 를 RLlib 1.3 TorchModelV2 로 감싼 것 (계층 구조 env, env/role/gym_env.py).

행동 공간 Dict{role, task} — gym 이 키를 정렬하므로 평탄화 순서 = [role | task].
모델 출력 레이아웃 (training/role/action_dist.py 와 약속):
    [ role logits N*3 | task logits N*(T+K) | 행동 passthrough: role N | task N ]
logits 는 순차 디코딩의 결정 시점 마스크가 적용된 값. 행동은 모델이 순차 디코딩으로 뽑은 값을 그대로 쓴다.
task = 하위 할당 (S 노드 생존자 0 .. T-1 / F 노드 덩어리 T .. T+K-1, 1 단계만 — 2 단계 구간 배정은 env 의 거리 Hungarian).
학습 forward 는 SampleBatch.ACTIONS (폭 2N, 순서 role | task) 로 디코딩을 재생해 같은 logits 를 만든다.
task 행동 하나를 rescue 네트워크 (S 칸) / explore 네트워크 (F 칸) 가 나눠 쓴다 (한 step 에 UAV 당 둘 중 하나만 결정).
value_function() = 실제 스케일 {'role', 'rescue', 'explore'} (B, N) (네트워크별 critic V^role / V^res / V^exp),
value_function_norm() = critic 출력 그대로. greedy = True 면 (평가) 모든 네트워크 argmax. need_values = False 면 critic 을
계산하지 않는다 (value 0 — 행동만 쓰는 eval_common/light_policy.py, 행동 · logits 는 같음).
"""
import contextlib

import numpy as np
import torch
import torch.nn as nn
from gym.spaces import Box
from ray.rllib.models.modelv2 import ModelV2, restore_original_dimensions
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.policy.sample_batch import SampleBatch
from ray.rllib.policy.view_requirement import ViewRequirement
from ray.rllib.utils.annotations import override

from models.role.net import RoleNet, stack_role_obs

# rollout 시 extra_action_out 으로 저장되는 컬럼 (role 은 RLlib 기본 키 VF_PREDS / ACTION_LOGP)
VF_PREDS_RESCUE = "vf_preds_rescue"
VF_PREDS_EXPLORE = "vf_preds_explore"
ACTION_LOGP_TASK = "action_logp_task"          # task 행동 logp (rescue / explore 결정 공용 칸)
EXTRA_KEYS = (VF_PREDS_RESCUE, VF_PREDS_EXPLORE, ACTION_LOGP_TASK)


def role_dims(orig):
    """obs space (original) -> RoleNet dims."""
    ag = orig["agents"][0]
    return {"role_self": ag["role_self"].shape[0], "role_group": ag["role_group"].shape[0],
            "critic_task": orig["critic_tasks"].shape[-1], "critic_team": orig["critic_team"].shape[-1],
            "critic_global": orig["critic_global"].shape[-1], "critic_task_global": orig["critic_task_global"].shape[-1]}


class RoleModel(TorchModelV2, nn.Module):
    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        orig = obs_space.original_space
        ag = orig["agents"][0]
        self.n_agents = len(orig["agents"])
        self.max_targets = ag["s_ids"].shape[0]               # S 노드 수 = s_max (할당 행동 앞쪽)
        self.k_max = ag["k_pos"].shape[0]
        S, _, C = ag["local"].shape
        self.net = RoleNet(self.n_agents, self.max_targets, self.k_max, S, C, orig["state"].shape[-1],
                           role_dims(orig), model_config.get("custom_model_config", {}))
        self.greedy = False
        self.need_values = True                                # False = critic 계산 안 함 (행동만 쓰는 평가, value 0)
        self._values = self._values_norm = None
        self.last_out = None                                   # GUI / 분석용 (마지막 forward 결과)
        per_agent = Box(-np.inf, np.inf, (self.n_agents,), np.float32)
        for k in EXTRA_KEYS:
            self.view_requirements[k] = ViewRequirement(space=per_agent)

    @override(ModelV2)
    def forward(self, input_dict, state, seq_lens):
        obs = input_dict["obs"]
        if not isinstance(obs, dict):
            obs = restore_original_dimensions(obs, self.obs_space, "torch")
        prof = self.net.profile                       # 결정 시간 단계 측정 (평가만): 모델 입력 쌓기 = GNN 관측
        with (prof.section("obs_gnn") if prof is not None else contextlib.nullcontext()):
            ob = stack_role_obs(obs)
        N = self.n_agents
        B = ob["role_self"].shape[0]
        taken = input_dict.get(SampleBatch.ACTIONS)
        taken_d = None
        if taken is not None and not torch.is_tensor(taken):
            taken = torch.as_tensor(np.asarray(taken), device=ob["role_self"].device)
        if torch.is_tensor(taken) and taken.dim() == 2 and taken.shape[1] == 2 * N:
            taken_d = {"role": taken[:, :N].long(), "task": taken[:, N:].long()}
        out = self.net(ob, taken=taken_d, greedy=self.greedy, values=self.need_values)
        self._values, self._values_norm = out["values"], out["values_norm"]
        self.last_out = out
        lg, act = out["logits"], out["actions"]
        logits = torch.cat([lg["role"].reshape(B, -1), lg["task"].reshape(B, -1),
                            act["role"].float(), act["task"].float()], dim=1)
        return logits, state

    @override(ModelV2)
    def value_function(self):
        assert self._values is not None, "forward() 를 먼저 호출해야 함"
        return self._values

    def value_function_norm(self):
        assert self._values_norm is not None, "forward() 를 먼저 호출해야 함"
        return self._values_norm

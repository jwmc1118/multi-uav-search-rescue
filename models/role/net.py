"""RoleNet — 계층 구조 env (env/role/simulation.py) 용 Role / Rescue / Explore actor + critic (순수 torch).

독립된 네트워크 3 개 (encoder · GNN · decoder · critic 파라미터 공유 없음, models/role/gnn.py HeteroGNN, 그래프 사양
env/role/graph_obs.py). 세 네트워크의 그래프는 같은 구성:
    노드 U (현재 그룹 = 연결 노드 + 그룹 밖 UAV 의 마지막 기록 = 메모리 노드, 역할 무관) · S (생존자) · F (frontier 덩어리)
    관계 S→U, U→S, F→U, U→F, U→U, S→S, F→F, S→F, F→S, U–S / U–F 간선 층마다 갱신
    encoder = 노드 종류별 · 간선 종류별 2 층 MLP (ReLU) -> D, 그룹 context c_i = [ρ_i, η_i, ν_i, t / T_max] 는 ξ_ctx (2 층 MLP) -> D
[역할 선택]   logits = ξ^role_dec( h_i^(L) ‖ ξ_ctx(c_i) ) ∈ R^3 -> role_mask -> softmax
[rescue]      후보 = S (생존자), pointer attention q_i = W_Q [h_i^(L) ‖ ξ_ctx(c_i)], k_j = W_K [h_j^(L) ‖ e_ij^(L)] (U–S 간선),
              u_ij = C tanh(q_iᵀ k_j / √D), π(j | i) = softmax_S(u_ij + M_ij), M = rescue_mask (같은 그룹 앞 차례가 고른 생존자 제외)
[explore]     후보 = F (덩어리), 같은 pointer 구조 (U–F 간선), M = explore_mask (같은 덩어리 중복 허용). 1 단계만 — 2 단계 구간
              배정은 env 의 거리 Hungarian
              (역할이 네트워크로 나뉘므로 query 에 역할 one-hot 은 넣지 않는다)
              행동 공간은 env 와 같은 task 하나 (0 .. s_max - 1 = S, s_max .. s_max + k_max - 1 = F) — rescue 는 S 칸, explore 는 F 칸만 연다
[Critic]      models/common/critic.py RichCentralCritic (actor 와 인코더 비공유, 네트워크마다 따로 · trunk 비공유)
              role    : V^role (extra = [role_self, role_group]) + ValueNorm
              rescue  : V^res  (extra = [role_self, role_group] ‖ 전역 g_t) + ValueNorm
              explore : V^exp  (extra = [role_self, role_group] ‖ 전역 g_t) + ValueNorm
                        g_t = critic_task_global (3: 미발견 비율, 대기 비율, t / T_max — 학습 전용, actor 는 읽지 않음).
                        V^res / V^exp 는 상태 가치 (고른 행동 특징 없음) — 역할을 벗어난 시점 bootstrap 에도 같은 입력
components (custom_model_config, train.py 가 env.yaml components 에서 넣음): role learn | llf | cbba, rescue learn | llf | cbba
    (role 이 llf / cbba 면 rescue = role), explore learn | utility | minpos (eval_common/model_loader.py check_modes).
    llf / cbba / utility / minpos : 네트워크를 호출하지 않음 (그 결정은 env 의 할당 / 규칙), 그 네트워크 · critic 파라미터
                           requires_grad False, critic 값 0. role llf / cbba = 규칙 role (아래 [1])
    learn                  : 학습 (rollout 은 샘플링). greedy (평가 mode) 면 모든 네트워크 argmax
    cbba (custom_model_config, config_loader sync_cbba 가 env_config.cbba 에서 복사): 모델 안 CBBA 재현 설정

순차 디코딩 — env _decide 와 같은 흐름 · 같은 차례 함수 (policies/decision_order.py id_front = 그룹 안 번호 오름차순, 한 대가
결정할 때마다 다시 계산):
  [1] 역할 단계 -> 역할 선택 네트워크 -> RESCUE 면: rescue learn = 바로 rescue 네트워크 (역할 반영 후 그래프를 따로 계산),
      rescue llf / cbba = 역할만 (목표 없음 = 현재 위치, 목표 생존자 -1), RESCUE 마스크에 |A_g| > n^res_<i (관측 team_avail,
      n^res_<i = 이번 이벤트에서 앞 차례에 RESCUE 를 고른 같은 그룹 UAV 수 — env role_mask 와 같은 조건).
      규칙 role (role llf / cbba, env _rule_role 과 같은 규칙): 역할 네트워크 없이 용량 (관측 team_capn) 0 이면 RETURN, 아니면
      RESCUE 후보 (역할 logit = 그 역할 하나만 연 마스크 — logp 0, role 학습 표본은 env 가 0 으로 둔다)
  [2] 구조 할당 (rescue llf / cbba, explore learn 일 때만 — 탐색 단계 그래프와 fallback 참여자를 위해): env 와 같은 관측 값 ·
      같은 함수 (policies/rescue_assign.py llf / cbba_assign, numpy, gradient 없음) 로 RESCUE UAV 의 생존자를 정하고, 못 받은 UAV
      는 fallback (탐색 가능하면 EXPLORE -> [3] 참여, 아니면 RETURN). 행동 task = 배정 슬롯 (fallback RETURN = S, EXPLORE = 고른
      덩어리 S + k) — 학습 재생은 이 task 로 같은 할당을 복원한다 (다시 계산하지 않음). 행동 role 은 네트워크가 고른 RESCUE 그대로.
  [3] EXPLORE 인 재결정 UAV 전원 (fallback 포함) 을 번호 순으로 -> explore 네트워크 (explore learn, 지금 덩어리도 후보)
  결정마다 역할 · 목표 (RESCUE = 생존자, RETURN = depot, EXPLORE 1 단계 = 고른 덩어리의 F 노드 위치 p^f) 와 확정 κ 를 연결 노드
  상태에 반영하고 다음 차례 그래프를 다시 만든다 (메모리 노드는 마지막 기록 그대로, κ 0).
  κ 는 단계별: 역할 단계 = 재결정 안 함 (관측 team_kappa) 또는 앞 차례에 역할을 정함, 1 단계 = 이번 1 단계에 참여하지 않음 또는 앞
  차례에 덩어리를 고름 (자신 · 메모리 노드 0).
  학습 재생 (taken = SampleBatch.ACTIONS) 도 같은 루프 — 순서 (id) 는 관측만으로, 할당은 행동 task 로 정해지므로 그대로 재현된다.
모든 파라미터는 N (UAV 수) 과 무관.
"""
import contextlib
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from env.role.graph_obs import DIST_CLIP, EFF, ESF, ESS, EUF, EUS, EUU, FC, FF, FS, FU
from policies.decision_order import id_front
from models.role.gnn import HeteroGNN, mlp2
from models.common.critic import RichCentralCritic, CRITIC_TASK_DIM, CRITIC_GLOBAL_DIM
from models.common.value_norm import ValueNorm

MASK_VALUE = -1e9          # 마스크된 후보 / 역할의 logit
ROLE_EXPLORE, ROLE_RESCUE, ROLE_RETURN = 0, 1, 2
N_ROLES = 3
NETWORKS = ("role", "rescue", "explore")        # actor 네트워크 = value head (네트워크마다 critic 1 개)

GNN_DEFAULTS = {"embed_dim": 128, "n_layers": 2, "knn_k": 6, "s_max": 16, "attn_heads": 4}
CRITIC_DEFAULTS = {"cnn_filters": [[16, 3, 2], [32, 3, 2], [64, 3, 1]], "state_features": 128, "local_features": 64,
                   "hidden": [128, 64], "set_dim": 64, "set_heads": 4}
# 네트워크별 기본값 (custom_model_config.role / rescue / explore 으로 덮어씀). role 의 lr · clip_param = 최상위 lr · clip_param
_POINTER = {"pointer_clip": 10.0,               # pointer tanh clip C
            "entropy_coeff": 0.01,              # 엔트로피 보너스 계수
            "lr": 3.0e-5,                       # 학습률 (optimizer param group, lr_schedule 은 배율로 — training/role/ppo.py)
            "clip_param": 0.1,                  # PPO clip 범위
            "value_norm": True,
            "critic": CRITIC_DEFAULTS}
NET_DEFAULTS = {
    "role": {"entropy_coeff": 0.01, "value_norm": True, "critic": CRITIC_DEFAULTS},
    "rescue": _POINTER,
    "explore": _POINTER,
}
LOSS_DEFAULTS = {"lambda_role": 1.0, "lambda_rescue": 1.0, "lambda_explore": 1.0}   # L = Σ_k λ_k L^k
DEFAULT_ROLE_MODEL_OPTIONS = {"activation": "relu",
                              "components": {"role": "learn", "rescue": "learn", "explore": "learn"}}

# 간선 BASE 방향 (a 행, b 열) 과 관계 (이름, src, dst, 간선 키) — 세 네트워크 공통
BASE = {"UU": ("U", "U"), "US": ("U", "S"), "UF": ("U", "F"), "SS": ("S", "S"), "FF": ("F", "F"), "SF": ("S", "F")}
RELATIONS = (("S2U", "S", "U", "US"), ("U2S", "U", "S", "US"), ("F2U", "F", "U", "UF"), ("U2F", "U", "F", "UF"),
             ("U2U", "U", "U", "UU"), ("S2S", "S", "S", "SS"), ("F2F", "F", "F", "FF"),
             ("S2F", "S", "F", "SF"), ("F2S", "F", "S", "SF"))
NODE_DIMS = {"U": FU, "S": FS, "F": FF}
EDGE_DIMS = {"UU": EUU, "US": EUS, "UF": EUF, "SS": ESS, "FF": EFF, "SF": ESF}
EDGE_UPDATE = ("US", "UF")


def resolve_model_options(options):
    """custom_model_config -> {'activation', 'components', 'cbba', 'gnn': {...}, 'role' / 'rescue' / 'explore': {...}, 'loss': {...}}.
    모르는 키 (예전 config 에 남은 삭제된 항목) 는 무시. cbba = env CBBA 설정 (env/role/simulation.py CBBA_DEFAULTS 위에)."""
    options = dict(options or {})
    out = copy.deepcopy(DEFAULT_ROLE_MODEL_OPTIONS)
    out.update({k: options[k] for k in DEFAULT_ROLE_MODEL_OPTIONS if k in options and k != "components"})
    out["components"] = dict(DEFAULT_ROLE_MODEL_OPTIONS["components"],
                             **{k: v for k, v in (options.get("components") or {}).items() if k in NETWORKS})
    from eval_common.model_loader import check_modes
    check_modes(out["components"])                       # 모드 값 (어기면 ValueError)
    from env.role.simulation import CBBA_DEFAULTS
    out["cbba"] = dict(CBBA_DEFAULTS, **{k: v for k, v in (options.get("cbba") or {}).items() if k in CBBA_DEFAULTS})
    out["gnn"] = dict(GNN_DEFAULTS, **{k: v for k, v in (options.get("gnn") or {}).items() if k in GNN_DEFAULTS})
    for h in NETWORKS:
        hc = copy.deepcopy(NET_DEFAULTS[h])
        given = copy.deepcopy(options.get(h) or {})
        hc["critic"].update({k: v for k, v in (given.pop("critic", {}) or {}).items() if k in CRITIC_DEFAULTS})
        hc.update({k: v for k, v in given.items() if k in NET_DEFAULTS[h]})
        out[h] = hc
    out["loss"] = dict(LOSS_DEFAULTS, **{k: v for k, v in (options.get("loss") or {}).items() if k in LOSS_DEFAULTS})
    return out


AGENT_KEYS = ("local", "role_self", "role_group", "role_mask", "role_needed",
              "s_ids", "s_pos", "s_tau", "s_held", "s_elapsed", "rescue_mask", "us_d", "us_sigma", "ss_dist",
              "asg_d", "asg_tau", "asg_pair",
              "k_pos", "k_size", "uk_d", "kk_dist", "explore_mask", "explore_cur", "explore_kcap", "sf_dist", "mem_valid", "mem_age", "mem_pos", "mem_cap", "mem_role", "mem_goal", "mem_depot_d", "mem_omega",
              "mem_target")
TEAM_KEYS = ("team_ctx", "team_cap", "team_comm", "team_target", "team_slot", "team_gpos", "team_depot_d", "depot_pos",
             "team_rho", "team_eta", "team_nu", "team_time", "team_omega", "team_kappa", "team_avail", "team_capn",
             "team_bundle", "team_ev2", "geo", "adj", "group", "time", "state",
             "critic_tasks", "critic_task_present", "critic_team", "critic_global", "critic_task_global")


def stack_role_obs(obs):
    """RLlib / env 관측 dict (agents = 튜플) -> (B, N, ...) 텐서 dict."""
    ag = obs["agents"]
    n = len(ag)
    out = {k: torch.stack([ag[i][k] for i in range(n)], dim=1).float() for k in AGENT_KEYS}
    for k in TEAM_KEYS:
        out[k] = obs[k].float()
    return out


def _no_section(name):
    """profile 이 없을 때의 구간 (아무것도 안 함)."""
    return contextlib.nullcontext()


def _masked(logits, mask):
    """마스크 적용. 전부 막힌 행은 0 번만 열어 (결정 없는 UAV 의 dummy 행동) NaN 을 막는다 — loss 에서 제외된다."""
    m = mask > 0.5
    m = m | (~m.any(dim=-1, keepdim=True) & (torch.arange(m.shape[-1], device=m.device) == 0))
    return logits.masked_fill(~m, MASK_VALUE)


def knn_adj(d, mask, k, mask_col=None):
    """d (G,n,m) 거리, mask (G,n) 행 노드 유효, mask_col (G,m) 열 노드 유효 (없으면 정사각 · 자기 제외) -> adj (G,n,m) bool:
    행 v 가 받는 이웃 = 유효 열 노드 중 거리 <= k 번째로 가까운 이웃의 거리 — k 번째와 동률인 이웃은 모두 포함
    (이웃 수가 k 를 넘을 수 있음, 노드 순서와 무관)."""
    G, n, m = d.shape
    square = mask_col is None
    mask_col = mask if square else mask_col
    kk = min(int(k), m - 1 if square else m)
    if kk <= 0:
        return torch.zeros(G, n, m, dtype=torch.bool, device=d.device)
    bad = ~mask_col[:, None, :].expand(G, n, m)
    if square:
        bad = bad | torch.eye(n, dtype=torch.bool, device=d.device)[None]
    dd = d.masked_fill(bad, 1e9)
    kth = torch.topk(dd, kk, dim=-1, largest=False).values[..., -1:]     # k 번째 거리 (유효 이웃이 k 개 미만이면 1e9)
    return (dd <= kth) & (dd < 1e8) & mask[:, :, None]


def own(x):
    """(B,N,N,...) 의 [b, i, i, ...] (UAV i 관측의 자기 행) -> (B,N,...)."""
    return torch.diagonal(x, dim1=1, dim2=2).movedim(-1, 1)


class GraphNetwork(nn.Module):
    """공통 블록: HeteroGNN (노드 U · S · F, RELATIONS, U–S / U–F 간선 갱신) + 그룹 context encoder ξ_ctx."""

    def __init__(self, D, g):
        super().__init__()
        self.gnn = HeteroGNN(NODE_DIMS, EDGE_DIMS, BASE, RELATIONS, D, g["n_layers"], g["attn_heads"], edge_update=EDGE_UPDATE)
        self.ctx = mlp2(FC, D, D)

    need = None                          # 마지막 층에서 쓰는 (노드 종류, 간선 키) — 하위 클래스가 정함 (HeteroGNN need)

    def encode(self, gr):
        h, _, e = self.gnn(gr["x"], gr["mask"], gr["edge"], gr["adj"], need=self.need)
        r = torch.arange(gr["ii"].shape[0], device=gr["ii"].device)
        return h, e, r, self.ctx(gr["ctx"])


class RoleNetwork(GraphNetwork):
    """역할 선택: logits = ξ_dec(h_i^(L) ‖ ξ_ctx(c_i)) ∈ R^3."""

    need = (("U",), ())                  # decoder 는 결정 UAV 의 U 임베딩만 쓴다

    def __init__(self, D, g):
        super().__init__(D, g)
        self.dec = mlp2(2 * D, D, N_ROLES)

    def forward(self, gr):
        h, _, r, c = self.encode(gr)
        return self.dec(torch.cat([h["U"][r, gr["ii"]], c], -1)), h


class PointerNetwork(GraphNetwork):
    """rescue / explore: 후보 노드 종류 하나 (cand = S 또는 F) 의 pointer attention u_ij = C tanh(q_iᵀ k_j / √D),
    q_i = W_Q [h_i ‖ ξ_ctx(c_i)], k_j = W_K [h_j ‖ e_ij] (edge = U–S 또는 U–F 간선). 마스크는 호출부."""

    def __init__(self, D, g, clip, cand, edge):
        super().__init__(D, g)
        self.D, self.clip, self.cand, self.edge = D, float(clip), cand, edge
        self.need = (("U", cand), (edge,))  # pointer 는 U · 후보 노드 임베딩과 U–후보 간선만 쓴다
        self.w_q = nn.Linear(2 * D, D)
        self.w_k = nn.Linear(2 * D, D)

    def forward(self, gr):
        h, e, r, c = self.encode(gr)
        ii = gr["ii"]
        q = self.w_q(torch.cat([h["U"][r, ii], c], -1))
        cand = torch.cat([h[self.cand], e[self.edge][r, ii]], -1)
        u = (q.unsqueeze(1) * self.w_k(cand)).sum(-1) / math.sqrt(self.D)
        return self.clip * torch.tanh(u), h


class RoleNet(nn.Module):
    def __init__(self, n_agents, s_max, k_max, local_size, local_channels, state_channels, dims, options=None):
        """dims: {role_self, role_group, critic_task, critic_team, critic_global, critic_task_global}."""
        super().__init__()
        cfg = resolve_model_options(options)
        self.cfg = cfg
        self.N, self.T, self.K = n_agents, s_max, k_max
        if int(cfg["gnn"]["s_max"]) != s_max:
            raise RuntimeError(f"gnn.s_max={cfg['gnn']['s_max']} 와 관측 S 노드 수 {s_max} 가 다름 — env_config.s_max 를 맞추세요")
        act = {"relu": nn.ReLU, "leakyrelu": nn.LeakyReLU}[cfg["activation"]]
        g = cfg["gnn"]
        D = int(g["embed_dim"])
        self.D, self.knn_k = D, int(g["knn_k"])
        self.role_net = RoleNetwork(D, g)
        self.rescue_net = PointerNetwork(D, g, cfg["rescue"]["pointer_clip"], "S", "US")
        self.explore_net = PointerNetwork(D, g, cfg["explore"]["pointer_clip"], "F", "UF")
        self.modes = dict(cfg["components"])
        self.assign_after = self.modes["rescue"] in ("llf", "cbba")   # 구조 할당이 역할 단계 뒤 (RESCUE 마스크 |A_g| > n^res_<i)
        self.role_rule = self.modes["role"] != "learn"                 # 규칙 role (용량 0 = RETURN, 나머지 RESCUE 후보)
        role_ctx = dims["role_self"] + dims["role_group"]

        def critic(hc, extra):
            c = hc["critic"]
            return RichCentralCritic(extra_dim=extra, state_channels=state_channels, local_channels=local_channels,
                                     local_hw=(local_size, local_size), state_dim=c["state_features"],
                                     local_dim=c["local_features"], filters=tuple(tuple(f) for f in c["cnn_filters"]),
                                     hidden=tuple(c["hidden"]), activation=act, set_dim=c["set_dim"],
                                     set_heads=c["set_heads"], task_dim=dims.get("critic_task", CRITIC_TASK_DIM),
                                     team_dim=dims["critic_team"], global_dim=dims.get("critic_global", CRITIC_GLOBAL_DIM))
        self.critic_role = critic(cfg["role"], role_ctx)
        self.critic_rescue = critic(cfg["rescue"], role_ctx + dims["critic_task_global"])     # V^res (+ 전역 g_t, 학습 전용)
        self.critic_explore = critic(cfg["explore"], role_ctx + dims["critic_task_global"])   # V^exp (+ 전역 g_t, 학습 전용)
        for k in (k for k in NETWORKS if self.modes[k] != "learn"):   # learn 이 아님: 학습되지 않음 (ppo.py optimizer_fn 도 제외)
            for p in list(self.head_networks()[k].parameters()) + list(getattr(self, f"critic_{k}").parameters()):
                p.requires_grad_(False)
        self.debug_trace = None              # 리스트를 넣으면 순차 디코딩 차례별 그래프 / 임베딩을 기록 (테스트용)
        self.profile = None                  # 결정 시간 단계 측정 (env/role/stage_timer.py StageTimer — 평가 LightPolicy.act 가 sim.tm
                                             #   을 넣는다: 그래프 구성 = obs_gnn, 네트워크 forward = infer. None = 측정 안 함)
        for k in NETWORKS:
            if cfg[k]["value_norm"]:
                setattr(self, f"value_norm_{k}", ValueNorm())

    def _assign_rows(self, ob, rows, on_res):
        """rollout: 행 b 마다 env 와 같은 구조 할당 (policies/rescue_assign.py, 관측 정수 원값) -> 배정 슬롯 (B,N) (없으면 -1)."""
        import numpy as np
        from policies import rescue_assign as ra
        B, N = on_res.shape
        out = torch.full((B, N), -1, dtype=torch.long, device=on_res.device)
        with (self.profile.section("assign") if self.profile is not None else _no_section("assign")):   # 결정 시간: 할당
            for b in rows:
                R = [int(i) for i in np.flatnonzero(on_res[b].cpu().numpy())]
                V = ra.make_view(lambda k: ob[k][b].detach().cpu().numpy())
                asg = ra.cbba_assign(V, R, self.cfg["cbba"])[0] if self.modes["rescue"] == "cbba" else ra.llf(V, R)
                for i, s_ in asg.items():
                    out[b, i] = int(s_)
        return out

    def head_networks(self):
        """{네트워크 이름: actor 네트워크} — 세 네트워크는 파라미터를 공유하지 않는다."""
        return {"role": self.role_net, "rescue": self.rescue_net, "explore": self.explore_net}

    def value_norms(self):
        """{value head: ValueNorm 또는 None}."""
        return {h: getattr(self, f"value_norm_{h}", None) for h in NETWORKS}

    def entropy_coeffs(self):
        """{네트워크: 엔트로피 계수}."""
        return {k: float(self.cfg[k]["entropy_coeff"]) for k in NETWORKS}

    def module_groups(self):
        """파라미터 집계용: 네트워크별 GNN (encoder 포함) / decoder (context encoder 포함), critic."""
        out = {}
        for h, n in self.head_networks().items():
            out[f"{h}.gnn"] = [n.gnn]
            out[f"{h}.decoder"] = [m for m in n.children() if m is not n.gnn]
        for k in NETWORKS:
            out[f"critic.{k}"] = [getattr(self, f"critic_{k}")]
        return out

    # ------------------------------------------------------------ forward

    def forward(self, ob, taken=None, greedy=False, values=True):
        """ob: stack_role_obs() 결과. taken: {'role', 'task'} (B,N) long — 학습 재생 시 실제 행동. values=False 면 critic 을
        계산하지 않는다 (values / values_norm = 0 — 행동만 쓰는 평가 경로, eval_common/light_policy.py).
        반환: logits {role (B,N,3), task (B,N,T+K)} (결정 시점 마스크 적용), actions {role, task} (B,N),
        stage {'s1', 'rescue', 'rank'}, values / values_norm {role, rescue, explore} (B,N) (learn 이 아닌 네트워크는 0)."""
        B, N = ob["role_self"].shape[:2]
        T, K, dev = self.T, self.K, ob["role_self"].device
        role_ctx = torch.cat([ob["role_self"], ob["role_group"]], dim=-1)
        ctx = torch.stack([ob["team_rho"], ob["team_eta"], ob["team_nu"], ob["team_time"]], -1)   # 그룹 context c_i (B,N,FC=4)
        cur_role = ob["team_ctx"][..., 0:3].argmax(-1)                       # 현재 역할
        group = ob["group"] > 0.5
        eye = torch.eye(N, dtype=torch.bool, device=dev)[None]
        needed = ob["role_needed"][..., 0] > 0.5                            # D_0 (이번 step role 재결정)
        r_mask0, res_mask0, exp_mask = ob["role_mask"] > 0.5, ob["rescue_mask"] > 0.5, ob["explore_mask"] > 0.5
        ids = ob["s_ids"]
        s_valid = ids >= 0
        pos = ob["team_ctx"][..., 6:8]                                      # 절대 정규화 위치
        scale = ob["geo"][:, 0:2]                                           # (cols, rows) — 정규화 좌표 -> 셀
        comm = ob["team_comm"]
        rc = torch.minimum(comm[:, :, None], comm[:, None, :]).clamp(min=1e-6)   # 쌍별 R_c
        cap = ob["team_cap"]
        ar_k = torch.arange(K, device=dev)
        no_s = torch.zeros(B, N, T, dtype=torch.bool, device=dev)
        no_f = torch.zeros(B, N, K, dtype=torch.bool, device=dev)

        # 순차 디코딩 상태 (팀 테이블 — 절대 좌표, 연결 노드)
        role_act = cur_role.clone()                                         # 행동 role (네트워크 선택)
        role_g = cur_role.clone()                                           # 그래프 상태의 역할 (fallback 이면 실제 실행 역할)
        cur = ob["explore_cur"][..., 0].round().long()
        task_act = torch.where(cur >= 0, T + cur, torch.zeros_like(cur))  # 결정 없는 UAV: 지금 덩어리 (없으면 0, dummy)
        s1 = torch.zeros(B, N, dtype=torch.bool, device=dev)
        resc = torch.zeros(B, N, dtype=torch.bool, device=dev)
        done = torch.zeros(B, N, dtype=torch.bool, device=dev)
        goal = ob["team_gpos"].clone()                                      # 목표 지점 g_l (없으면 현재 위치)
        tgt = ob["team_target"].clone()                                     # RESCUE 목표 생존자 id (-1 없음)
        slot_now = ob["team_slot"].round().long()                           # EXPLORE 영역 슬롯 (-1 없음)
        picked = torch.full((B, N), -1.0, device=dev)                       # 이번 step 고른 생존자 id
        fin = ob["team_kappa"] > 0.5                                        # κ (역할 단계: 재결정 안 함 = 1, 역할을 정하면 1)

        role_logits = _masked(torch.zeros(B, N, N_ROLES, device=dev), r_mask0.float())
        task_logits = _masked(torch.zeros(B, N, T + K, device=dev), torch.cat([res_mask0, exp_mask], -1).float())

        def choose(logits, head, bi, ii):
            if taken is not None:
                return taken[head][bi, ii].long().clamp(0, logits.shape[-1] - 1)
            if greedy:                                                  # 평가 = argmax
                return logits.argmax(-1)
            return torch.distributions.Categorical(logits=logits.detach()).sample()

        def taken_victims():                                                # (B,N,T) 같은 그룹이 이번 step 고른 생존자
            same = (ids[:, :, None, :] == picked[:, None, :, None]) & (picked[:, None, :, None] >= 0)
            return (same & group[..., None] & done[:, None, :, None]).any(dim=2)

        def build(bi, ii):
            """(bi, ii) 차례 UAV 들 (G 개) 의 그래프 — U (연결 + 메모리) · S · F."""
            A = lambda k: ob[k][bi, ii]
            link = group[bi, ii]                                            # 연결 노드 (현재 그룹)
            memn = (A("mem_valid") > 0.5) & ~link                           # 메모리 노드 (그룹 밖 마지막 기록)
            mU = link | memn
            lk = link[..., None]
            p = torch.where(lk, pos[bi], A("mem_pos"))                      # (G,N,2)
            ra = torch.where(link, role_g[bi], A("mem_role").round().long().clamp(0, N_ROLES - 1))
            tg = torch.where(link, tgt[bi], A("mem_target"))
            sl = torch.where(link, slot_now[bi], torch.full_like(slot_now[bi], -1))   # 슬롯 (연결 노드만)
            f = lambda live, mem: torch.where(link, live, mem)[..., None]
            me = torch.arange(N, device=dev)[None, :] == ii[:, None]          # 결정하는 UAV 자신
            kap = link & fin[bi] & ~me                                        # κ: 메모리 노드 · 자신은 0
            xU = torch.cat([p, f(cap[bi], A("mem_cap")), Fn.one_hot(ra, N_ROLES).float(),
                            torch.where(lk, goal[bi], A("mem_goal")), f(ob["team_depot_d"][bi], A("mem_depot_d")),
                            f(ob["team_omega"][bi], A("mem_omega")), link.float()[..., None],
                            torch.where(link, torch.zeros_like(A("mem_age")), A("mem_age"))[..., None],
                            kap.float()[..., None]], -1)
            dp = p[:, None, :, :] - p[:, :, None, :]                        # [a, b] = p_b - p_a
            dist = (dp * scale[bi][:, None, None, :]).norm(dim=-1) / rc[bi]
            overlap = ((tg[:, :, None] == tg[:, None, :]) & (tg[:, :, None] >= 0)) | \
                      ((sl[:, :, None] == sl[:, None, :]) & (sl[:, :, None] >= 0))
            sid = A("s_ids")
            mS = sid >= 0
            sp = A("s_pos")
            mF = A("explore_kcap") > 0.5
            kp = A("k_pos")
            is_t = (tg[:, :, None] == sid[:, None, :]) & mS[:, None, :]
            asg = (sl[:, :, None] == ar_k) & (sl[:, :, None] >= 0)
            x = {"U": xU, "S": torch.cat([sp, A("s_elapsed")[..., None]], -1), "F": torch.cat([kp, A("k_size")[..., None]], -1)}
            mask = {"U": mU, "S": mS, "F": mF}
            edge = {"UU": torch.cat([dp, dist.clamp(max=DIST_CLIP)[..., None], overlap.float()[..., None]], -1),
                    "US": torch.stack([A("us_d"), A("us_sigma"), is_t.float()], -1),
                    "UF": torch.stack([A("uk_d"), asg.float()], -1),
                    "SS": torch.cat([sp[:, None, :, :] - sp[:, :, None, :], A("ss_dist")[..., None]], -1),
                    "FF": torch.cat([kp[:, None, :, :] - kp[:, :, None, :], A("kk_dist")[..., None]], -1),
                    "SF": torch.cat([kp[:, None, :, :] - sp[:, :, None, :], A("sf_dist")[..., None]], -1)}
            adj = {"UU": mU[:, :, None] & mU[:, None, :] & ~eye, "US": mU[:, :, None] & mS[:, None, :],
                   "UF": mU[:, :, None] & mF[:, None, :], "SS": knn_adj(A("ss_dist"), mS, self.knn_k),
                   "FF": knn_adj(A("kk_dist"), mF, self.knn_k), "SF": knn_adj(A("sf_dist"), mS, self.knn_k, mF)}
            return {"bi": bi, "ii": ii, "ctx": ctx[bi, ii], "x": x, "mask": mask, "edge": edge, "adj": adj}

        prof = self.profile
        sec = prof.section if prof is not None else _no_section

        def build_sec(bi, ii):                                              # 그래프 텐서 (노드 · 간선 특징, kNN) = GNN 관측
            with sec("obs_gnn"):
                return build(bi, ii)

        def run(net, gr):                                                   # 네트워크 forward = 추론
            with sec("infer"):
                return net(gr)

        def scatter(base, bi, ii, val):
            return base.index_put((bi, ii), val)

        def trace(stage, sel, gr, h, lg=None):
            if self.debug_trace is not None:
                self.debug_trace.append({"stage": stage, "sel": sel.clone(), "graph": gr, "h": h, "logits": lg})

        rank = {k: torch.zeros(B, N, dtype=torch.long, device=dev) for k in ("role", "s1")}   # 실제 차례 (1, 2, ...)
        role_on, rescue_on, explore_on = (self.modes[k] == "learn" for k in NETWORKS)   # 아니면 네트워크 호출 안 함
        # ---- [1] 역할 단계 (번호 순) -> 역할 선택 -> rescue learn 이면 RESCUE 는 바로 할당 (한 대마다 차례 재계산) ----
        rem = needed.clone()
        for it in range(N):
            if not bool(rem.any()):
                break
            res_mask = res_mask0 & ~taken_victims()
            sel = id_front(group, rem)
            bi, ii = sel.nonzero(as_tuple=True)
            rank["role"] = torch.where(sel, torch.full_like(rank["role"], it + 1), rank["role"])
            r_mask = r_mask0.clone()
            r_mask[..., ROLE_RESCUE] &= res_mask.any(-1)                    # 남은 생존자 없으면 RESCUE 금지
            if self.assign_after:                                           # |A_g| > 앞 차례에 RESCUE 를 고른 같은 그룹 UAV 수
                n_res = (group & (done & needed & (role_act == ROLE_RESCUE))[:, None, :]).sum(-1)
                r_mask[..., ROLE_RESCUE] &= ob["team_avail"] > n_res.float()
            r_mask[..., ROLE_RETURN] |= ~r_mask.any(-1)
            if self.role_rule:                                              # 규칙 role: 용량 0 = RETURN, 아니면 RESCUE 후보
                ra = torch.where(ob["team_capn"][bi, ii] > 0.5, torch.full_like(ii, ROLE_RESCUE), torch.full_like(ii, ROLE_RETURN))
                lg = _masked(torch.zeros(ii.shape[0], N_ROLES, device=dev), Fn.one_hot(ra, N_ROLES).float())
            else:
                gr = build_sec(bi, ii)
                lg_raw, h = run(self.role_net, gr)
                lg = _masked(lg_raw, r_mask[bi, ii].float())
                ra = choose(lg, "role", bi, ii)
                trace("role", sel, gr, h, lg)
            role_logits = scatter(role_logits, bi, ii, lg)
            role_act = scatter(role_act, bi, ii, ra)
            role_g = scatter(role_g, bi, ii, ra)
            tgt = scatter(tgt, bi, ii, torch.full_like(ii, -1, dtype=tgt.dtype))
            ne = ra != ROLE_EXPLORE
            slot_now = scatter(slot_now, bi[ne], ii[ne], torch.full_like(ii[ne], -1))
            ret = ra == ROLE_RETURN
            goal = scatter(goal, bi[ret], ii[ret], ob["depot_pos"][bi[ret]])        # RETURN 목표 = depot
            on = ra == ROLE_RESCUE
            if self.assign_after:                                           # 생존자는 역할 단계 뒤 할당 -> 목표 없음 = 현재 위치
                goal = scatter(goal, bi[on], ii[on], pos[bi[on], ii[on]])
            if rescue_on and bool(on.any()):                                # rescue 네트워크 (역할 반영 후 따로 계산)
                b2, i2 = bi[on], ii[on]
                gr2 = build_sec(b2, i2)
                al_raw, h2 = run(self.rescue_net, gr2)
                al = _masked(torch.cat([al_raw, al_raw.new_zeros(al_raw.shape[0], K)], -1),
                             torch.cat([res_mask[b2, i2], no_f[b2, i2]], -1).float())     # F 칸은 전부 차단
                rs = choose(al, "task", b2, i2)
                trace("rescue", sel, gr2, h2, al)
                task_logits = scatter(task_logits, b2, i2, al)
                task_act = scatter(task_act, b2, i2, rs)
                resc = scatter(resc, b2, i2, torch.ones_like(i2, dtype=torch.bool))
                rsc = rs.clamp(0, T - 1)
                vid = ids[b2, i2, rsc]
                picked = scatter(picked, b2, i2, vid)
                tgt = scatter(tgt, b2, i2, vid)
                goal = scatter(goal, b2, i2, ob["s_pos"][b2, i2, rsc])
            done = done | sel
            fin = fin | sel                                                 # κ: 역할을 정함
            rem = rem & ~sel

        # ---- [2] 구조 할당 (rescue llf / cbba · explore learn): env 와 같은 할당 -> 배정 목표, fallback (EXPLORE / RETURN) ----
        on_res = needed & (role_act == ROLE_RESCUE)
        if self.assign_after and explore_on and bool(on_res.any()):
            if taken is not None:                                           # 재생: rollout 이 행동 task 에 남긴 할당
                tk = taken["task"].long()
                slot = torch.where(on_res & (tk < T), tk, torch.full_like(tk, -1))
            else:
                slot = self._assign_rows(ob, sorted({int(b) for b in on_res.nonzero(as_tuple=True)[0].tolist()}), on_res)
            got = on_res & (slot >= 0)
            sc = slot.clamp(0, T - 1)
            tgt = torch.where(got, ids.gather(2, sc[..., None])[..., 0], tgt)
            goal = torch.where(got[..., None], ob["s_pos"].gather(2, sc[..., None, None].expand(B, N, 1, 2))[:, :, 0], goal)
            fb = on_res & ~got
            fb_exp = fb & r_mask0[..., ROLE_EXPLORE]                       # 탐색 가능 (역할 마스크의 EXPLORE 조건) -> EXPLORE
            fb_ret = fb & ~r_mask0[..., ROLE_EXPLORE]                      # 아니면 RETURN
            role_g = torch.where(fb_exp, torch.full_like(role_g, ROLE_EXPLORE), role_g)
            role_g = torch.where(fb_ret, torch.full_like(role_g, ROLE_RETURN), role_g)
            goal = torch.where(fb_ret[..., None], ob["depot_pos"][:, None, :].expand(B, N, 2), goal)
            task_act = torch.where(got, slot, task_act)
            task_act = torch.where(fb_ret, torch.full_like(task_act, T), task_act)

        # ---- [3] 탐색 1 단계: EXPLORE 인 재결정 UAV 전원 (fallback 포함) 번호 순 ----
        rem = needed & (role_g == ROLE_EXPLORE) & explore_on
        fin = ~rem                                                          # κ (1 단계): 참여하지 않음 = 1, 덩어리를 고르면 1
        for it in range(N):
            if not bool(rem.any()):
                break
            sel = id_front(group, rem)
            bi, ii = sel.nonzero(as_tuple=True)
            rank["s1"] = torch.where(sel, torch.full_like(rank["s1"], it + 1), rank["s1"])
            gr = build_sec(bi, ii)
            al_raw, h = run(self.explore_net, gr)
            al = _masked(torch.cat([al_raw.new_zeros(al_raw.shape[0], T), al_raw], -1),
                         torch.cat([no_s[bi, ii], exp_mask[bi, ii]], -1).float())   # S 칸은 전부 차단
            a = choose(al, "task", bi, ii)
            trace("s1", sel, gr, h, al)
            ex = (a - T).clamp(0, K - 1)
            task_logits = scatter(task_logits, bi, ii, al)
            task_act = scatter(task_act, bi, ii, a)
            s1 = s1 | sel
            slot_now = scatter(slot_now, bi, ii, ex)
            goal = scatter(goal, bi, ii, ob["k_pos"][bi, ii, ex])
            fin = fin | sel                                                 # κ: 덩어리를 고름
            rem = rem & ~sel

        if taken is not None:
            role_act, task_act = taken["role"].long(), taken["task"].long()

        # ---- critics (네트워크마다 따로, learn 이 아닌 네트워크는 0) ----
        team_act = torch.cat([Fn.one_hot(role_act.clamp(0, N_ROLES - 1), N_ROLES).float(), goal], dim=-1).detach()
        ckw = dict(self_feats=ob["role_self"][..., :3], tasks=ob["critic_tasks"], task_present=ob["critic_task_present"],
                   team=ob["critic_team"], team_act=team_act, glob=ob["critic_global"])
        g_task = ob["critic_task_global"][:, None, :].expand(B, N, -1)         # 전역 g_t (rescue / explore critic 전용, actor 미사용)
        task_ctx = torch.cat([role_ctx, g_task], -1)
        zero = torch.zeros(B, N, device=dev)
        if not values:
            raw = {h: zero for h in NETWORKS}
        else:
            with sec("critic"):
                raw = {"role": self.critic_role(ob["state"], ob["local"], role_ctx, **ckw) if role_on else zero,
                       "rescue": self.critic_rescue(ob["state"], ob["local"], task_ctx, **ckw) if rescue_on else zero,
                       "explore": self.critic_explore(ob["state"], ob["local"], task_ctx, **ckw) if explore_on else zero}
        vn = self.value_norms()
        values = {h: (vn[h].denormalize(v) if vn[h] is not None and not (v is zero) else v) for h, v in raw.items()}
        return {"logits": {"role": role_logits, "task": task_logits},
                "actions": {"role": role_act, "task": task_act},
                "stage": {"s1": s1, "rescue": resc, "rank": rank},
                "values": values, "values_norm": raw}

"""RoleNet — 계층 구조 env (env/role/simulation.py) 용 Role / Rescue / Explore actor + critic (순수 torch).

독립된 네트워크 3 개 (encoder · GNN · decoder · critic 파라미터 공유 없음, models/role/gnn.py HeteroGNN, 그래프 사양
env/role/graph_obs.py). 세 네트워크의 그래프는 같은 구성:
    노드 U (결정 UAV 의 현재 통신 그룹 멤버, 역할 무관) · S (생존자) · F (frontier 덩어리)
      U 11 = [x, y, q / q_max, e / B, 역할 one-hot 3, 목표 위치 g_l (2), d_kn depot BFS, κ], S 4 = [x, y, 골든타임 경과, claim],
      F 4 = [r(C_k) 의 x, y (관측 k_rep), size, claim_frac] — claim (κ = 1 인 팀원 (자신 제외) 의 목표 생존자) · claim_frac (κ = 1 인
      팀원 (자신 제외) 중 그 덩어리에 배정된 수 / 그룹 UAV 수) 는 build() 가 차례마다 tgt · slot_now · κ 로 계산
    관계 U→U, U→S, U→F (+ gnn.knn_relations 의 S→S (BFS kNN, 양방향) · S→F (덩어리마다 BFS 로 가장 가까운 생존자 k 개, dst 기준
    kNN)) — S→U · F→U 없음 (U 노드는 U→U 로만 갱신). gnn.edge_update true 면 U–S / U–F 간선 층마다 갱신 (false 면 pointer key 의
    간선 = encoder 임베딩 e^0). U–U 간선 = [Δx, Δy, BFS]
    encoder = 노드 종류별 · 간선 종류별 2 층 MLP (ReLU) -> D, 그룹 context c_i = [ρ_i, η_i, ν_i, c_bl, c_dem, ω_i, t / T_max] 는 ξ_ctx
    (2 층 MLP) -> D
[역할 선택]   logits = ξ^role_dec( h_i^(L) ‖ ξ_ctx(c_i) ‖ s^S_i ‖ s^F_i ) ∈ R^3 -> role_mask -> softmax
              후보 attention 요약 (multi-head, head 수 H = gnn.attn_heads, clip 없음, 가중치는 역할 네트워크 안, S · F 요약이 각자):
              q_i = W_Q [h_i^(L) ‖ ξ_ctx(c_i)], k_j = W_K [h_j ‖ e_ij], v_j = W_V [h_j ‖ e_ij] (각 D, head 마다 D / H 로 나눔),
              head 마다 β_j = softmax_{j∈M_i}(q_iᵀ k_j / √(D / H)), Σ_j β_j v_j -> head 이어 붙여 W_O (D -> D) = s^S_i
              (S 노드 · U–S 간선 — pointer 와 같은 규칙, M_i = 이 차례의 rescue_mask = 같은 그룹 앞 차례가 고른 생존자 제외),
              s^F_i 같은 방식 (F 노드 · U–F 간선, F_i = explore_mask). 후보가 없으면 그 요약 = 0 벡터
[rescue]      후보 = S (생존자), pointer attention q_i = W_Q [h_i^(L) ‖ ξ_ctx(c_i)], k_j = W_K [h_j^(L) ‖ e_ij] (U–S 간선 — edge_update
              면 e_ij^(L), 아니면 e_ij^0),
              u_ij = C tanh(q_iᵀ k_j / √D), π(j | i) = softmax_S(u_ij + M_ij), M = rescue_mask (같은 그룹 앞 차례가 고른 생존자 제외)
[explore]     후보 = F (덩어리), 같은 pointer 구조 (U–F 간선), M = explore_mask (같은 덩어리 중복 허용). 1 단계만 — 2 단계 구간
              배정은 env 의 거리 Hungarian
              (역할이 네트워크로 나뉘므로 query 에 역할 one-hot 은 넣지 않는다)
              행동 공간은 env 와 같은 task 하나 (0 .. s_max - 1 = S, s_max .. s_max + k_max - 1 = F) — rescue 는 S 칸, explore 는 F 칸만 연다
[Critic]      models/common/critic.py RichCentralCritic (actor 와 인코더 비공유, 네트워크마다 따로 · trunk 비공유)
              role    : V^role (extra = [role_self, role_group]) + ValueNorm
              rescue  : V^res  (extra = [role_self, role_group] ‖ 전역 g_t) + ValueNorm
              explore : V^exp  (extra = [role_self, role_group] ‖ 전역 g_t) + ValueNorm
                        g_t = critic_task_global (5: 미발견 비율, 대기 비율, t / T_max, 팀 평균 에너지, 수요 비율 c_dem — 학습
                        전용, actor 는 읽지 않음). critic 공통 전역 입력 critic_global (7) 에도 팀 평균 에너지 · c_dem.
                        V^res / V^exp 는 상태 가치 (고른 행동 특징 없음) — 역할을 벗어난 시점 bootstrap 에도 같은 입력
components (custom_model_config, train.py 가 env.yaml components 에서 넣음): 모델이 있는 조합 (eval_common/model_loader.py
    COMBOS) = learn_llf_minpos · learn_cbba_utility (role 만 learn) · learn_learn_learn (세 네트워크 모두 learn).
    llf / cbba / minpos / utility : 네트워크를 호출하지 않음 (그 결정은 env 의 할당 / 규칙), 그 네트워크 · critic 파라미터
                           requires_grad False, critic 값 0
    learn                  : 학습 (rollout 은 샘플링). greedy (평가 mode) 면 모든 네트워크 argmax

순차 디코딩 — env _decide 와 같은 흐름 · 같은 차례 함수 (policies/decision_order.py id_front = 그룹 안 번호 오름차순, 한 대가
결정할 때마다 다시 계산). 재결정 UAV 한 대씩:
  역할 선택 네트워크 -> rescue learn (learn_learn_learn) 이면 그 자리에서 RESCUE = rescue 네트워크 (생존자), EXPLORE = explore
      네트워크 (1 단계 덩어리, 지금 덩어리도 후보) — 역할을 반영한 그래프를 따로 계산. 그 결과를 반영한 뒤 다음 차례.
  rescue llf / cbba (learn_llf_minpos · learn_cbba_utility) 면 역할만 (RESCUE = 목표 없음 = 현재 위치, 목표 생존자 -1), RESCUE
      마스크에 |A_g| > n^res_<i (관측 team_avail, n^res_<i = 이번 이벤트에서 앞 차례에 RESCUE 를 고른 같은 그룹 UAV 수 — env
      role_mask 와 같은 조건). 구조 할당 · fallback · 탐색 (minpos / utility) 은 env 가 역할 단계 뒤에 한다.
  결정마다 역할 · 목표 (RESCUE = 생존자, RETURN = depot, EXPLORE = 고른 덩어리에서 자신 기준 가장 가까운 셀 = 자기 관측 k_pos)
  와 확정 κ 를 연결 노드 상태에 반영하고 다음 차례 그래프 (U 노드, S claim, F claim_frac) 를 다시 만든다. 아직 결정하지 않은 뒤 차례 UAV 는 이전 역할 ·
  목표 · 덩어리 그대로 보인다.
  κ (세 네트워크 공통) = 재결정 안 함 (관측 team_kappa) 또는 앞 차례에 결정 (역할 + 구조 / 탐색) 을 끝냄 (자신 0).
  학습 재생 (taken = SampleBatch.ACTIONS) 도 같은 루프 — 순서 (id) 는 관측만으로 정해지므로 그대로 재현된다.
모든 파라미터는 N (UAV 수) 과 무관.
"""
import contextlib
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from env.role.graph_obs import ESF, ESS, EUF, EUS, EUU, FC, FF, FS, FU, KNN_RELATION_NAMES, KNN_RELATIONS_DEFAULT
from policies.decision_order import id_front
from models.role.gnn import HeteroGNN, mlp2
from models.common.critic import RichCentralCritic, CRITIC_TASK_DIM, CRITIC_GLOBAL_DIM
from models.common.value_norm import ValueNorm

MASK_VALUE = -1e9          # 마스크된 후보 / 역할의 logit
ROLE_EXPLORE, ROLE_RESCUE, ROLE_RETURN = 0, 1, 2
N_ROLES = 3
NETWORKS = ("role", "rescue", "explore")        # actor 네트워크 = value head (네트워크마다 critic 1 개)

GNN_DEFAULTS = {"embed_dim": 128, "n_layers": 1, "knn_k": 10, "s_max": 16, "attn_heads": 4,
                "knn_relations": list(KNN_RELATIONS_DEFAULT),   # 켤 kNN 관계 S2S · S2F (env_config.knn_relations 와 같은 값)
                "edge_update": False}                      # edge_update: U–S / U–F 간선 층마다 갱신 (false = encoder 임베딩 그대로)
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
BASE = {"UU": ("U", "U"), "US": ("U", "S"), "UF": ("U", "F"), "SS": ("S", "S"), "SF": ("S", "F")}
UAV_RELATIONS = (("U2U", "U", "U", "UU"), ("U2S", "U", "S", "US"), ("U2F", "U", "F", "UF"))
KNN_RELATIONS = (("S2S", "S", "S", "SS"), ("S2F", "S", "F", "SF"))
KNN_KEY = {"S2S": "SS", "S2F": "SF"}               # kNN 관계 -> 간선 키 (gnn.knn_relations)
RELATIONS = UAV_RELATIONS + KNN_RELATIONS           # 관계 5 개 (이 순서 = 파라미터 이름 · 순서)
assert tuple(r[0] for r in KNN_RELATIONS) == KNN_RELATION_NAMES


NODE_DIMS = {"U": FU, "S": FS, "F": FF}            # 노드 종류별 입력 차원 (env/role/graph_obs.py U_FEATURES 11)
EDGE_DIMS = {"UU": EUU, "US": EUS, "UF": EUF, "SS": ESS, "SF": ESF}
EDGE_UPDATE = ("US", "UF")                         # gnn.edge_update true 면 층마다 갱신하는 간선


def graph_spec(knn_relations):
    """(edge_dims, base, relations) — knn_relations 에 없는 kNN 관계 (S2S / S2F) 와 그 간선을 뺀다."""
    on = set(knn_relations)
    bad = on - set(KNN_RELATION_NAMES)
    if bad:
        raise ValueError(f"gnn.knn_relations {sorted(bad)} — 선택지 {KNN_RELATION_NAMES}")
    rel = UAV_RELATIONS + tuple(r for r in KNN_RELATIONS if r[0] in on)
    keys = [k for k in EDGE_DIMS if k in ("UU", "US", "UF") or any(KNN_KEY[r] == k for r in on)]
    return {k: EDGE_DIMS[k] for k in keys}, {k: BASE[k] for k in keys}, rel


def resolve_model_options(options):
    """custom_model_config -> {'activation', 'components', 'gnn': {...}, 'role' / 'rescue' / 'explore': {...}, 'loss': {...}}.
    모르는 키 (예전 config 에 남은 삭제된 항목) 는 무시."""
    options = dict(options or {})
    out = copy.deepcopy(DEFAULT_ROLE_MODEL_OPTIONS)
    out.update({k: options[k] for k in DEFAULT_ROLE_MODEL_OPTIONS if k in options and k != "components"})
    out["components"] = dict(DEFAULT_ROLE_MODEL_OPTIONS["components"],
                             **{k: v for k, v in (options.get("components") or {}).items() if k in NETWORKS})
    from eval_common.model_loader import check_modes
    check_modes(out["components"])                       # 모드 값 (어기면 ValueError)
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
              "k_pos", "k_rep", "k_size", "uk_d", "explore_mask", "explore_cur", "explore_kcap", "sf_dist", "asg_dep")
TEAM_KEYS = ("team_ctx", "team_cap", "team_comm", "team_target", "team_slot", "team_gpos", "team_depot_d", "depot_pos",
             "team_energy", "team_backlog", "team_demand", "team_budget", "uu_d",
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
    """공통 블록: HeteroGNN (노드 U · S · F, graph_spec(knn_relations) 의 관계, edge_update 면 U–S / U–F 간선 갱신) + 그룹 context
    encoder ξ_ctx."""

    def __init__(self, D, g):
        super().__init__()
        edge_dims, base, rel = graph_spec(g["knn_relations"])
        self.gnn = HeteroGNN(NODE_DIMS, edge_dims, base, rel, D, g["n_layers"], g["attn_heads"],
                             edge_update=EDGE_UPDATE if g["edge_update"] else ())
        self.ctx = mlp2(FC, D, D)

    need = None                          # 마지막 층에서 쓰는 (노드 종류, 간선 키) — 하위 클래스가 정함 (HeteroGNN need)

    def encode(self, gr):
        h, _, e = self.gnn(gr["x"], gr["mask"], gr["edge"], gr["adj"], need=self.need)
        r = torch.arange(gr["ii"].shape[0], device=gr["ii"].device)
        return h, e, r, self.ctx(gr["ctx"])


class CandidateAttention(nn.Module):
    """역할 디코더의 후보 요약 (multi-head attention, models/role/gnn.py AttentionAgg 와 같은 방식 — query 입력이 2D 라 따로 둔다).
    q_i = W_Q [h_i ‖ ξ_ctx(c_i)], k_j = W_K [h_j ‖ e_ij], v_j = W_V [h_j ‖ e_ij] (각 D) 를 head 마다 D / H 로 나눠
    점수 q·k / √(D / H) -> 후보 마스크 softmax -> v 가중합, head 를 이어 붙여 W_O (D -> D). tanh clip 없음, 후보 0 개면 0 벡터."""

    def __init__(self, D, heads):
        super().__init__()
        assert D % heads == 0, f"embed_dim {D} 가 attn_heads {heads} 로 나눠지지 않음"
        self.H, self.dh = heads, D // heads
        self.w_q = nn.Linear(2 * D, D, bias=False)
        self.w_k = nn.Linear(2 * D, D, bias=False)
        self.w_v = nn.Linear(2 * D, D, bias=False)
        self.w_o = nn.Linear(D, D)

    def forward(self, qi, hj, ej, m):
        """qi (G, 2D) = [h_i ‖ ξ_ctx(c_i)], hj (G, M, D), ej (G, M, D), m (G, M) 후보 -> (G, D)."""
        G, M, D = hj.shape
        H, dh = self.H, self.dh
        kv = torch.cat([hj, ej], -1)
        q = self.w_q(qi).view(G, 1, H, dh)
        k = self.w_k(kv).view(G, M, H, dh)
        v = self.w_v(kv).view(G, M, H, dh)
        score = (q * k).sum(-1) / math.sqrt(dh)                                  # (G, M, H)
        mm = m.unsqueeze(-1)
        w = torch.softmax(score.masked_fill(~mm, -1e9), dim=1) * mm.to(score.dtype)   # 후보 없는 행은 전부 0
        out = (w.unsqueeze(-1) * v).sum(1).reshape(G, D)
        return self.w_o(out) * m.any(-1, keepdim=True).to(out.dtype)           # 후보 0 개 -> 0 벡터 (W_O bias 도 끔)


class RoleNetwork(GraphNetwork):
    """역할 선택: logits = ξ_dec(h_i^(L) ‖ ξ_ctx(c_i) ‖ s^S_i ‖ s^F_i) ∈ R^3.

    s^S_i = 후보 S (M_i = cand_S, U–S 간선) 위 multi-head attention 요약 (CandidateAttention, head 수 = gnn.attn_heads),
    s^F_i = 후보 F (F_i = cand_F, U–F 간선) 위 같은 방식 (S · F 요약이 각자 W_Q · W_K · W_V · W_O). 후보가 없으면 0 벡터.
    간선은 pointer 와 같은 규칙 (edge_update 면 마지막 층 갱신값, 아니면 encoder 임베딩 e^0)."""

    need = (("U", "S", "F"), ("US", "UF"))   # 결정 UAV 의 U 임베딩 + 후보 요약용 S · F 임베딩과 U–S · U–F 간선

    def __init__(self, D, g):
        super().__init__(D, g)
        self.att = nn.ModuleDict({k: CandidateAttention(D, int(g["attn_heads"])) for k in ("S", "F")})
        self.dec = mlp2(4 * D, D, N_ROLES)

    def summaries(self, h, e, r, c, gr):
        """(s^S_i, s^F_i) — 각 (G, D)."""
        ii = gr["ii"]
        qi = torch.cat([h["U"][r, ii], c], -1)
        return qi, tuple(self.att[k](qi, h[k], e[ek][r, ii], gr[f"cand_{k}"]) for k, ek in (("S", "US"), ("F", "UF")))

    def forward(self, gr):
        h, e, r, c = self.encode(gr)
        qi, (sS, sF) = self.summaries(h, e, r, c, gr)
        return self.dec(torch.cat([qi, sS, sF], -1)), h


class PointerNetwork(GraphNetwork):
    """rescue / explore: 후보 노드 종류 하나 (cand = S 또는 F) 의 pointer attention u_ij = C tanh(q_iᵀ k_j / √D),
    q_i = W_Q [h_i ‖ ξ_ctx(c_i)], k_j = W_K [h_j ‖ e_ij] (edge = U–S 또는 U–F 간선 — edge_update 면 마지막 층 갱신값, 아니면 encoder
    임베딩 e^0). 마스크는 호출부."""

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
        self.D, self.knn_k, self.knn = D, int(g["knn_k"]), tuple(g["knn_relations"])
        self.role_net = RoleNetwork(D, g)
        self.rescue_net = PointerNetwork(D, g, cfg["rescue"]["pointer_clip"], "S", "US")
        self.explore_net = PointerNetwork(D, g, cfg["explore"]["pointer_clip"], "F", "UF")
        self.modes = dict(cfg["components"])
        self.assign_after = self.modes["rescue"] in ("llf", "cbba")   # 구조 할당이 역할 단계 뒤 (RESCUE 마스크 |A_g| > n^res_<i)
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
        ctx = torch.stack([ob["team_rho"], ob["team_eta"], ob["team_nu"], ob["team_backlog"], ob["team_demand"],
                           ob["team_omega"], ob["team_time"]], -1)          # 그룹 context c_i (B,N,FC=7), ω = 결정 UAV 자신의 team_omega
        cur_role = ob["team_ctx"][..., 0:3].argmax(-1)                       # 현재 역할
        group = ob["group"] > 0.5
        eye = torch.eye(N, dtype=torch.bool, device=dev)[None]
        needed = ob["role_needed"][..., 0] > 0.5                            # D_0 (이번 step role 재결정)
        r_mask0, res_mask0, exp_mask = ob["role_mask"] > 0.5, ob["rescue_mask"] > 0.5, ob["explore_mask"] > 0.5
        ids = ob["s_ids"]
        pos = ob["team_ctx"][..., 6:8]                                      # 절대 정규화 위치
        cap = ob["team_cap"]
        ar_k = torch.arange(K, device=dev)
        no_s = torch.zeros(B, N, T, dtype=torch.bool, device=dev)
        no_f = torch.zeros(B, N, K, dtype=torch.bool, device=dev)

        # 순차 디코딩 상태 (팀 테이블 — 절대 좌표, 연결 노드)
        role_act = cur_role.clone()                                         # 행동 role (네트워크 선택) = 그래프 상태의 역할
        cur = ob["explore_cur"][..., 0].round().long()
        task_act = torch.where(cur >= 0, T + cur, torch.zeros_like(cur))  # 결정 없는 UAV: 지금 덩어리 (없으면 0, dummy)
        s1 = torch.zeros(B, N, dtype=torch.bool, device=dev)
        resc = torch.zeros(B, N, dtype=torch.bool, device=dev)
        done = torch.zeros(B, N, dtype=torch.bool, device=dev)
        goal = ob["team_gpos"].clone()                                      # 목표 지점 g_l (없으면 현재 위치)
        tgt = ob["team_target"].clone()                                     # RESCUE 목표 생존자 id (-1 없음)
        slot_now = ob["team_slot"].round().long()                           # EXPLORE 영역 슬롯 (-1 없음)
        picked = torch.full((B, N), -1.0, device=dev)                       # 이번 step 고른 생존자 id
        fin = ob["team_kappa"] > 0.5                                        # κ (재결정 안 함 = 1, 앞 차례에 결정을 끝내면 1)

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
            """(bi, ii) 차례 UAV 들 (G 개) 의 그래프 — U (결정 UAV 의 현재 통신 그룹) · S · F."""
            A = lambda k: ob[k][bi, ii]
            mU = group[bi, ii]                                              # U 노드 = 현재 그룹 멤버
            p = pos[bi]                                                     # (G,N,2)
            tg = tgt[bi]
            sl = slot_now[bi]
            me = torch.arange(N, device=dev)[None, :] == ii[:, None]          # 결정하는 UAV 자신
            kap = mU & fin[bi] & ~me                                          # κ: 자신은 0
            xU = torch.cat([p, cap[bi][..., None], ob["team_energy"][bi][..., None], Fn.one_hot(role_act[bi], N_ROLES).float(),
                            goal[bi], ob["team_depot_d"][bi][..., None], kap.float()[..., None]], -1)
            dp = p[:, None, :, :] - p[:, :, None, :]                        # [a, b] = p_b - p_a
            sid = A("s_ids")
            mS = sid >= 0
            sp = A("s_pos")
            mF = A("explore_kcap") > 0.5
            kp = A("k_rep")                                                 # F 노드 위치 = 덩어리 대표 셀 r(C_k) (측지 medoid)
            is_t = (tg[:, :, None] == sid[:, None, :]) & mS[:, None, :]
            asg = (sl[:, :, None] == ar_k) & (sl[:, :, None] >= 0)
            s_claim = (is_t & kap[:, :, None]).any(1).float()                 # κ 팀원 (자신 제외) 의 목표 생존자
            f_claim = (asg & kap[:, :, None]).sum(1).float() / mU.sum(1, keepdim=True).clamp(min=1).float()   # κ 팀원 배정 비율
            x = {"U": xU, "S": torch.cat([sp, A("s_elapsed")[..., None], s_claim[..., None]], -1),
                 "F": torch.cat([kp, A("k_size")[..., None], f_claim[..., None]], -1)}
            mask = {"U": mU, "S": mS, "F": mF}
            edge = {"UU": torch.cat([dp, ob["uu_d"][bi][..., None]], -1),
                    "US": torch.stack([A("us_d"), A("us_sigma"), is_t.float()], -1),
                    "UF": torch.stack([A("uk_d"), asg.float()], -1)}
            adj = {"UU": mU[:, :, None] & mU[:, None, :] & ~eye, "US": mU[:, :, None] & mS[:, None, :],
                   "UF": mU[:, :, None] & mF[:, None, :]}
            if "S2S" in self.knn:                                           # S–S: BFS kNN, 양방향 (끈 관계는 만들지 않음)
                edge["SS"] = torch.cat([sp[:, None, :, :] - sp[:, :, None, :], A("ss_dist")[..., None]], -1)
                a_ss = knn_adj(A("ss_dist"), mS, self.knn_k)
                adj["SS"] = a_ss | a_ss.transpose(1, 2)
            if "S2F" in self.knn:                                           # S -> F: 덩어리마다 가장 가까운 생존자 k 개 (dst 기준)
                edge["SF"] = torch.cat([kp[:, None, :, :] - sp[:, :, None, :], A("sf_dist")[..., None]], -1)
                adj["SF"] = knn_adj(A("sf_dist").transpose(1, 2), mF, self.knn_k, mS).transpose(1, 2)
            return {"bi": bi, "ii": ii, "ctx": ctx[bi, ii], "x": x, "mask": mask, "edge": edge, "adj": adj,
                    "cand_S": res_mask[bi, ii], "cand_F": exp_mask[bi, ii]}   # 역할 후보 요약 마스크 (이 차례 값)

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
        # ---- 재결정 UAV 한 대씩 (번호 순): 역할 -> rescue learn 이면 바로 RESCUE = 생존자 / EXPLORE = 덩어리 (한 대마다 차례 재계산) ----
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
            gr = build_sec(bi, ii)
            lg_raw, h = run(self.role_net, gr)
            lg = _masked(lg_raw, r_mask[bi, ii].float())
            ra = choose(lg, "role", bi, ii)
            trace("role", sel, gr, h, lg)
            role_logits = scatter(role_logits, bi, ii, lg)
            role_act = scatter(role_act, bi, ii, ra)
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
            ex = ra == ROLE_EXPLORE
            if explore_on and bool(ex.any()):                               # explore 네트워크 (역할 반영 후 따로 계산, 1 단계)
                b3, i3 = bi[ex], ii[ex]
                sel3 = torch.zeros_like(sel).index_put((b3, i3), torch.ones_like(i3, dtype=torch.bool))
                rank["s1"] = torch.where(sel3, torch.full_like(rank["s1"], it + 1), rank["s1"])
                gr3 = build_sec(b3, i3)
                al_raw, h3 = run(self.explore_net, gr3)
                al = _masked(torch.cat([al_raw.new_zeros(al_raw.shape[0], T), al_raw], -1),
                             torch.cat([no_s[b3, i3], exp_mask[b3, i3]], -1).float())   # S 칸은 전부 차단
                a = choose(al, "task", b3, i3)
                trace("s1", sel3, gr3, h3, al)
                k3 = (a - T).clamp(0, K - 1)
                task_logits = scatter(task_logits, b3, i3, al)
                task_act = scatter(task_act, b3, i3, a)
                s1 = s1 | sel3
                slot_now = scatter(slot_now, b3, i3, k3)
                goal = scatter(goal, b3, i3, ob["k_pos"][b3, i3, k3])     # 목표 좌표 = 고른 덩어리에서 자신 기준 가장 가까운 셀
            done = done | sel
            fin = fin | sel                                                 # κ: 결정을 끝냄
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

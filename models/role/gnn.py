"""이종 그래프 GNN (dense 텐서 + 마스크, 그래프 라이브러리 없음 — torch 1.8 / RLlib 1.3 호환). 그래프 사양은 env/role/graph_obs.py.

역할 선택 / rescue / explore 네트워크가 각자 HeteroGNN 인스턴스를 가진다 (파라미터 공유 없음, 노드 U · S · F 와 관계 구성은 같다).

    MLP       g(x) = W2 ReLU(W1 x + b1) + b2   (모든 MLP 2 층)
    encoder   h_v^0 = MLP_type(x_v) (노드 종류마다), e_uv^0 = MLP_edge(x_uv) (간선 종류마다), 차원 D
    집계 (층 · 관계마다 파라미터 따로, 관계 r = src -> dst) — multi-head attention
      q_v = W_q h_v,  k_uv = W_k [h_u ‖ e_uv],  val_uv = W_v [h_u ‖ e_uv]
      a_v^r = W_o MHA(q_v, {k_uv}, {val_uv})   (adj 마스크로 실제 이웃만, 이웃이 없으면 0)
    노드 갱신   h_v' = LayerNorm(h_v + MLP_upd,type([h_v ‖ a_v^{r1} ‖ a_v^{r2} ‖ ...]))
    간선 갱신 (edge_update 의 키들 — RoleNet 은 gnn.edge_update true 면 U–S · U–F, false 면 없음 (출력 e = encoder 임베딩 e^0))
              e_ij' = LayerNorm(e_ij + MLP([e_ij ‖ h_i ‖ h_j]))   (노드 갱신 뒤)
패딩 노드는 메시지를 보내지도 받지도 않고 (adj 마스크) 출력도 0. 집계는 이웃 순서에 무관 (순열 불변).
간선 텐서는 BASE 방향 [a, b] (a 행 · b 열) 로 들고, 관계 src -> dst 의 메시지는 [n_dst, n_src] 가 필요하므로
(dst, src) != (a, b) 면 전치한다. S–S / F–F / U–U 의 행 = 받는 노드.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn


def mlp2(n_in, n_hid, n_out):
    return nn.Sequential(nn.Linear(n_in, n_hid), nn.ReLU(), nn.Linear(n_hid, n_out))


TRIM_TYPES = ("S", "F")  # 뒤쪽 패딩을 잘라 계산하는 노드 종류 (HeteroGNN.forward, 추론만)
TRIM_STEP, TRIM_MIN = 4, 8


def _keep(m):
    """(G, n) 유효 마스크 -> 남길 앞쪽 노드 수 k: G 개 중 어디서든 유효한 마지막 노드까지를 TRIM_STEP 의 배수로 올리고 최소
    TRIM_MIN. 자를 수 없거나 자를 것이 없으면 None.
    비트 단위로 같게 하는 규칙: CPU (MKL) GEMM 은 행 수 M 이 64 이상이거나 8 이상의 4 의 배수면 행마다 같은 값 (정규 값) 을 내고,
    그 밖의 M (8 이상) 은 끝의 M mod 4 행만 다른 커널로 계산한다 (마지막 자리가 다를 수 있음, M < 8 은 전 행).
      - 자른 뒤: 이 종류가 들어가는 Linear 의 M 은 모두 k 의 배수 (G·k, G·k·n_other, ...) 라 k = 4 의 배수 (8 이상) 면 정규 M.
      - 원래: M 은 모두 n 의 배수라 끝 행 수 (M mod 4) 는 n % 4 == 0 이면 0, n % 4 == 2 면 2 이하, 홀수면 3 이하. 끝 행은 마지막
        그래프의 마지막 슬롯들 (이 종류가 마지막 축이면 그 축의 끝 슬롯, 아니면 이 종류의 마지막 슬롯 행) 이라 잘라 내는 패딩
        슬롯 수 n - k 가 그 이상이면 원래 계산의 유효 노드 값도 정규 값이다.
    그래서 n >= TRIM_MIN 이고 n - k 가 원래 끝 행 수 이상일 때만 자른다 (s_max = 16: 8 / 12, k_max = 10: 8)."""
    n = m.shape[1]
    if n < TRIM_MIN:
        return None
    col = m.any(0)
    last = int(col.nonzero()[-1]) + 1 if bool(col.any()) else 1
    k = max(TRIM_MIN, -(-last // TRIM_STEP) * TRIM_STEP)
    tail = {0: 0, 2: 2}.get(n % 4, 3)
    return None if k >= n or n - k < tail else k


def _pad(v, d, size):
    """v 의 d 축을 size 까지 0 으로 채운다 (이미 size 면 그대로)."""
    if v.shape[d] == size:
        return v
    return torch.cat([v, v.new_zeros(v.shape[:d] + (size - v.shape[d],) + v.shape[d + 1:])], d)


class AttentionAgg(nn.Module):
    """관계 하나의 multi-head attention 집계. W_k / W_v 의 [h_u ‖ e_uv] 는 W h_u + W' e_uv 로 나눠 계산 (같은 값)."""

    def __init__(self, D, heads):
        super().__init__()
        assert D % heads == 0, f"embed_dim {D} 가 attn_heads {heads} 로 나눠지지 않음"
        self.H, self.dh = heads, D // heads
        self.w_q = nn.Linear(D, D, bias=False)
        self.w_ku, self.w_ke = nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False)
        self.w_vu, self.w_ve = nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False)
        self.w_o = nn.Linear(D, D)

    def forward(self, h_src, h_dst, e, adj):
        """h_src (G, n_src, D), h_dst (G, n_dst, D), e (G, n_dst, n_src, D), adj (G, n_dst, n_src) -> (G, n_dst, D)."""
        G, nd, ns, D = e.shape
        H, dh = self.H, self.dh
        q = self.w_q(h_dst).view(G, nd, 1, H, dh)
        k = (self.w_ku(h_src)[:, None] + self.w_ke(e)).view(G, nd, ns, H, dh)
        v = (self.w_vu(h_src)[:, None] + self.w_ve(e)).view(G, nd, ns, H, dh)
        score = (q * k).sum(-1) / math.sqrt(dh)                                  # (G, nd, ns, H)
        m = adj.unsqueeze(-1)
        score = score.masked_fill(~m, -1e9)
        w = torch.softmax(score, dim=2) * m.float()                              # 이웃 없는 행은 전부 0
        out = (w.unsqueeze(-1) * v).sum(2).reshape(G, nd, D)
        has = adj.any(-1, keepdim=True).float()
        return self.w_o(out) * has


class HeteroGNN(nn.Module):
    """node_dims {종류: F}, edge_dims {간선 키: E}, base {간선 키: (a, b)}, relations [(이름, src, dst, 간선 키)],
    edge_update = 층마다 갱신할 간선 키 목록 (없으면 ())."""

    def __init__(self, node_dims, edge_dims, base, relations, D=128, n_layers=2, heads=4, edge_update=()):
        super().__init__()
        self.types, self.base, self.rel, self.L, self.D = tuple(node_dims), dict(base), tuple(relations), int(n_layers), D
        self.edge_update = (edge_update,) if isinstance(edge_update, str) else tuple(edge_update or ())
        self.enc = nn.ModuleDict({t: mlp2(f, D, D) for t, f in node_dims.items()})
        self.enc_e = nn.ModuleDict({k: mlp2(f, D, D) for k, f in edge_dims.items()})
        self.agg = nn.ModuleList([nn.ModuleDict({r: AttentionAgg(D, heads) for r, _, _, _ in self.rel})
                                  for _ in range(self.L)])
        a_dim = D
        n_in = {t: sum(1 for _, _, dst, _ in self.rel if dst == t) for t in self.types}
        self.upd = nn.ModuleList([nn.ModuleDict({t: mlp2(D + a_dim * n_in[t], D, D) for t in self.types})
                                  for _ in range(self.L)])
        self.norm = nn.ModuleList([nn.ModuleDict({t: nn.LayerNorm(D) for t in self.types}) for _ in range(self.L)])
        if self.edge_update:
            self.e_upd = nn.ModuleList([nn.ModuleDict({k: mlp2(3 * D, D, D) for k in self.edge_update})
                                        for _ in range(self.L)])
            self.e_norm = nn.ModuleList([nn.ModuleDict({k: nn.LayerNorm(D) for k in self.edge_update})
                                         for _ in range(self.L)])

    def forward(self, x, mask, edge, adj, need=None):
        """x {종류: (G, n, F)}, mask {종류: (G, n) bool}, edge {키: (G, n_a, n_b, E)}, adj {키: (G, n_a, n_b) bool}
        (패딩 노드는 adj 에서 이미 빠져 있어야 함) -> (h {종류: (G, n, D)}, h0 (encoder 출력), e {키: (G, n_a, n_b, D)}).
        gradient 를 쓰는 호출 (학습 재생) 은 _forward 그대로 (need 무시, 전부 계산). 추론 (torch.no_grad — 평가 · 학습 rollout)
        은 같은 값을 더 적은 계산으로 내는 _forward_fast:
          need = (노드 종류들, 간선 키들) = 호출부가 쓰는 마지막 층 출력 — 마지막 층에서 그 밖의 관계 (dst 가 need 밖) · 노드 갱신 ·
            간선 갱신을 계산하지 않고 h / e 에는 need 의 것만 담는다 (None = 전부).
          TRIM_TYPES 노드 (S · F) 는 G 개 그래프 모두에서 무효인 뒤쪽 패딩 노드를 잘라서 계산하고 출력은 0 으로 다시 채운다 — 패딩
            노드는 메시지를 주고받지 않고 출력 (h, h0, 그 노드의 간선 e) 이 0 이라 (mask · adj 곱) 결과가 같다 (집계 합 · softmax ·
            LayerNorm 은 0 항이 빠져도 같은 값, Linear 는 _keep 의 행 수 규칙). U 는 자르지 않는다 (UAV 번호 = 노드 위치).
          같은 입력에 곱하는 attention 투영 (dst 종류별 W_q, src 종류별 W_k · W_v 의 노드 쪽, 관계별 W_k · W_v 의 간선 쪽) 은 가중치를
            이어 붙인 GEMM 하나로 (출력 열만 늘어 원소마다 같은 값), 층마다 같은 관계별 adj 마스크는 한 번만 만든다."""
        if torch.is_grad_enabled():
            return self._forward(x, mask, edge, adj)
        keep = {t: (_keep(mask[t]) if t in TRIM_TYPES else None) for t in self.types}
        if all(k is None for k in keep.values()):
            return self._forward_fast(x, mask, edge, adj, need)
        cut = lambda t, v, d: v if keep[t] is None else v.narrow(d, 0, keep[t])
        x2 = {t: cut(t, x[t], 1) for t in self.types}
        m2 = {t: cut(t, mask[t], 1) for t in self.types}
        e2 = {k: cut(self.base[k][1], cut(self.base[k][0], v, 1), 2) for k, v in edge.items()}
        a2 = {k: cut(self.base[k][1], cut(self.base[k][0], v, 1), 2) for k, v in adj.items()}
        h, h0, e = self._forward_fast(x2, m2, e2, a2, need)
        n = {t: mask[t].shape[1] for t in self.types}
        h = {t: _pad(v, 1, n[t]) for t, v in h.items()}
        h0 = {t: _pad(v, 1, n[t]) for t, v in h0.items()}
        e = {k: _pad(_pad(v, 1, n[self.base[k][0]]), 2, n[self.base[k][1]]) for k, v in e.items()}
        return h, h0, e

    def _forward(self, x, mask, edge, adj):
        mk = {t: mask[t].unsqueeze(-1).float() for t in self.types}
        h = {t: self.enc[t](x[t]) * mk[t] for t in self.types}
        h0 = h
        e = {k: self.enc_e[k](edge[k]) * adj[k].unsqueeze(-1).float() for k in edge}
        for layer in range(self.L):
            aggs = {t: [] for t in self.types}
            for r, src, dst, key in self.rel:
                ee, ad = e[key], adj[key]
                if (dst, src) != self.base[key]:
                    ee, ad = ee.transpose(1, 2), ad.transpose(1, 2)
                aggs[dst].append(self.agg[layer][r](h[src], h[dst], ee, ad))
            h = {t: self.norm[layer][t](h[t] + self.upd[layer][t](torch.cat([h[t]] + aggs[t], -1))) * mk[t]
                 for t in self.types}
            for k in self.edge_update:
                a, b = self.base[k]
                ha, hb = h[a][:, :, None].expand(-1, -1, e[k].shape[2], -1), h[b][:, None].expand(-1, e[k].shape[1], -1, -1)
                upd = self.e_upd[layer][k](torch.cat([e[k], ha, hb], -1))
                e = dict(e, **{k: self.e_norm[layer][k](e[k] + upd) * adj[k].unsqueeze(-1).float()})
        return h, h0, e

    def _fused(self, layer, rel):
        """층 layer 의 관계들 rel 의 이어 붙인 투영 가중치 {"q": {dst: W}, "kv": {src: W}, "e": {관계: W}} 와 열 위치.
        가중치가 바뀌면 (학습 중 optimizer · set_weights 의 제자리 갱신은 _version 이 오름) 다시 만든다."""
        aggs = self.agg[layer]
        params = [p for r, _, _, _ in rel for p in (aggs[r].w_q.weight, aggs[r].w_ku.weight, aggs[r].w_vu.weight,
                                                     aggs[r].w_ke.weight, aggs[r].w_ve.weight)]
        stamp = tuple((p.data_ptr(), p._version) for p in params)
        cache = self.__dict__.setdefault("_fcache", {})
        key = (layer, tuple(r for r, _, _, _ in rel))
        hit = cache.get(key)
        if hit is not None and hit[0] == stamp:
            return hit[1]
        q, kv, ew, col = {}, {}, {}, {}
        for t in self.types:
            rq = [r for r, _, dst, _ in rel if dst == t]
            if rq:
                q[t] = torch.cat([aggs[r].w_q.weight for r in rq], 0)
                for n_, r in enumerate(rq):
                    col[("q", r)] = n_
            rs = [r for r, src, _, _ in rel if src == t]
            if rs:
                kv[t] = torch.cat([w for r in rs for w in (aggs[r].w_ku.weight, aggs[r].w_vu.weight)], 0)
                for n_, r in enumerate(rs):
                    col[("kv", r)] = n_
        for r, _, _, _ in rel:
            ew[r] = torch.cat([aggs[r].w_ke.weight, aggs[r].w_ve.weight], 0)
        out = {"q": q, "kv": kv, "e": ew, "col": col}
        cache[key] = (stamp, out)
        return out

    def _forward_fast(self, x, mask, edge, adj, need=None):
        """_forward 와 같은 값 (추론 전용, forward 참고)."""
        D = self.D
        mk = {t: mask[t].unsqueeze(-1).float() for t in self.types}
        h = {t: self.enc[t](x[t]) * mk[t] for t in self.types}
        h0 = h
        af = {k: adj[k].unsqueeze(-1).float() for k in edge}
        e = {k: self.enc_e[k](edge[k]) * af[k] for k in edge}
        masks = {}                                                       # 관계 -> (전치, ~m, m.float(), has) — 층마다 같음
        for r, src, dst, key in self.rel:
            tr = (dst, src) != self.base[key]
            ad = adj[key].transpose(1, 2) if tr else adj[key]
            m = ad.unsqueeze(-1)
            masks[r] = (tr, ~m, m.float(), ad.any(-1, keepdim=True).float())
        for layer in range(self.L):
            types, rel, e_upd = self.types, self.rel, self.edge_update
            if need is not None and layer == self.L - 1:                 # 마지막 층: 호출부가 쓰는 출력만
                types = tuple(t for t in self.types if t in need[0])
                rel = tuple(r for r in self.rel if r[2] in types)
                e_upd = tuple(k for k in self.edge_update if k in need[1])
                assert all(set(self.base[k]) <= set(types) for k in e_upd), (need, e_upd)
            W = self._fused(layer, rel)
            col = W["col"]
            Q = {t: Fn.linear(h[t], w) for t, w in W["q"].items()}
            KV = {t: Fn.linear(h[t], w) for t, w in W["kv"].items()}
            aggs = {t: [] for t in types}
            for r, src, dst, key in rel:
                tr, nm, mf, has = masks[r]
                ee = e[key].transpose(1, 2) if tr else e[key]
                G, nd, ns, _ = ee.shape
                A = self.agg[layer][r]
                H, dh = A.H, A.dh
                EV = Fn.linear(ee, W["e"][r])
                cq, ckv = col[("q", r)], col[("kv", r)]
                q = Q[dst][..., cq * D:(cq + 1) * D].reshape(G, nd, 1, H, dh)
                ku, vu = KV[src][..., 2 * ckv * D:(2 * ckv + 1) * D], KV[src][..., (2 * ckv + 1) * D:(2 * ckv + 2) * D]
                k = (ku[:, None] + EV[..., :D]).view(G, nd, ns, H, dh)
                v = (vu[:, None] + EV[..., D:]).view(G, nd, ns, H, dh)
                score = (q * k).sum(-1) / math.sqrt(dh)
                score = score.masked_fill(nm, -1e9)
                w = torch.softmax(score, dim=2) * mf
                out = (w.unsqueeze(-1) * v).sum(2).reshape(G, nd, D)
                aggs[dst].append(A.w_o(out) * has)
            h = {t: self.norm[layer][t](h[t] + self.upd[layer][t](torch.cat([h[t]] + aggs[t], -1))) * mk[t]
                 for t in types}
            for k in e_upd:
                a, b = self.base[k]
                ha, hb = h[a][:, :, None].expand(-1, -1, e[k].shape[2], -1), h[b][:, None].expand(-1, e[k].shape[1], -1, -1)
                upd = self.e_upd[layer][k](torch.cat([e[k], ha, hb], -1))
                e = dict(e, **{k: self.e_norm[layer][k](e[k] + upd) * af[k]})
        if need is not None:
            e = {k: v for k, v in e.items() if k in need[1]}
        return h, h0, e


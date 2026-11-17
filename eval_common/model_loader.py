"""모델 경로 하나로 구성요소별 모드 + 가중치를 정하는 공통 로더 — 학습 (구성요소 path 로드) · GUI · main_mc 가
모두 이 함수로 모델을 읽는다.

구성요소 role / rescue / explore, 모드 (COMPONENT_MODES):
    greedy  그리디 규칙 (policies/role_rules.py, 네트워크 호출 · 학습 없음) — role / rescue / explore
    cbba    CBBA 번들 (policies/cbba.py, 네트워크 호출 · 학습 없음) — role / rescue
    learn   학습 (path 가 있으면 그 가중치에서 시작) — 저장된 모델에서는 그 run 이 학습한 구성요소
조합 규칙 (check_modes — config 로드 · 명령줄 · GUI 공통): role greedy -> rescue greedy · explore greedy, role cbba -> rescue cbba ·
    explore greedy, rescue cbba -> role cbba 또는 learn. 학습 (training=True) 은 learn 이 하나 이상.
결정 순서 (그룹 모드) 는 조합이 정한다 (policies/decision_order.py resolve_order, role.yaml order.role 로 role 순서만 덮어씀 — ablation).
    자동 (auto) 과 다른 role 순서로 학습한 모델은 이름에 꼬리 _rf (role_front) / _id (id 오름차순) 가 붙는다 (예: learn_learn_learn_rf).

    spec = load_model(path)        path = best 모델 폴더 (best_model/<이름>/model_vXX), 학습 체크포인트 폴더
                                   (<run>/checkpoints/checkpoint_XXXXXX 또는 checkpoints/best) 또는 checkpoint-* 파일
    spec.components                {"role" | "rescue" | "explore": {"mode": greedy | cbba | learn, "path": 시작 가중치 모델 | None}}
    spec.modes                     {구성요소: 모드}
    spec.order_role                학습 때 config 의 order.role (auto | role_front | id)
    spec.weights                   {파라미터 이름: numpy}
    spec.combo                     이름 "<role 모드>_<rescue 모드>_<explore 모드>[_rf|_id]" (예: learn_cbba_greedy, learn_learn_learn_rf)
    spec.describe()                "role learn(from best_model/learn_greedy_greedy/model_v01) · rescue cbba · explore greedy"
    inspect_model(path)            가중치 없이 같은 판정 (목록 · 요약용)
    env_with_components(env, m, order_role)  env_config 에 구성요소 모드 · order.role 을 넣은 사본 (learn 이 아닌 결정은 env 가)
    combo_name(modes, order_role)  {구성요소: 모드} (+ order.role) -> 이름 (run 폴더 marl_models/<이름>_<시각>, best_model/<이름>/model_vXX)
    combo_of_name(name)            폴더 이름 (<이름> 또는 <이름>_<YYYYMMDD_HHMMSS>[_smoke]) -> {구성요소: 모드} 또는 None
    order_of_name(name)            폴더 이름의 role 순서 꼬리 -> role_front | id | None (꼬리 없음 = auto)
    load_prefixes(model, weights, prefixes)  접두어로 고른 파라미터를 strict 로드 (이름 · shape 불일치는 에러)
    actor_prefixes(modes)          실행에 쓰는 actor 네트워크 접두어 (learn 인 구성요소)
네트워크 단위 (접두어 PREFIXES): role · rescue · explore — 로드 · 고정 · 시작 가중치 모두.
구성요소 판정 순서: 모델 폴더의 meta.json -> run 폴더의 run_meta.json -> 폴더 이름 (best_model/<이름>/model_vXX,
marl_models/<이름>_<시각>) -> 학습 config (params.json) 에 저장된 구성요소 (env_config.components) -> 전부 learn.
로드 불가 (IncompatibleModel, GUI 목록에서는 "(cannot load)"): 모드 이름이 지금 규칙이 아님 (예전 rule) 이거나, learn 구성요소의
U 노드 입력 차원이 지금 그래프 (env/role/graph_obs.py FU) 와 다름 (κ 추가 전 12 차원 모델) — 새로 학습해야 한다.
rescue / explore 를 하나로 쓰던 예전 통합 task 네트워크 (net.task_net.*) 로 학습된 모델도 로드 불가 (UnifiedTaskModel).
"""
import json
import os
import re

from eval_common.checkpoint_policy import find_params_json, read_weights, resolve_checkpoint

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMPONENT_KEYS = ("role", "rescue", "explore")
COMPONENT_MODES = {"role": ("greedy", "cbba", "learn"), "rescue": ("greedy", "cbba", "learn"), "explore": ("greedy", "learn")}
MODES = ("greedy", "cbba", "learn")                                              # 모든 구성요소 모드 (구성요소별은 COMPONENT_MODES)
MODEL_FREE = ("greedy_greedy_greedy", "cbba_cbba_greedy")                        # 모델 없이 도는 조합 (평가 · GUI 목록)
ORDER_TAG = {"role_front": "rf", "id": "id"}                                     # auto 와 다른 role 순서의 이름 꼬리
COMBO_RE = re.compile(r"^(greedy|cbba|learn)_(greedy|cbba|learn)_(greedy|learn)(?:_(rf|id))?(?:_\d{8}_\d{6})?(?:_smoke)?$")
ROLE_PREFIXES = ("net.role_net.", "net.critic_role.", "net.value_norm_role.")    # role 부분 (actor · critic · ValueNorm)
RESCUE_PREFIXES = ("net.rescue_net.", "net.critic_rescue.", "net.value_norm_rescue.")      # rescue 네트워크
EXPLORE_PREFIXES = ("net.explore_net.", "net.critic_explore.", "net.value_norm_explore.")   # explore 네트워크
PREFIXES = {"role": ROLE_PREFIXES, "rescue": RESCUE_PREFIXES, "explore": EXPLORE_PREFIXES}   # 구성요소 -> 접두어
ACTOR = {"role": "net.role_net.", "rescue": "net.rescue_net.", "explore": "net.explore_net."}
UNIFIED_TASK = "net.task_net."                                                   # 예전 통합 task 네트워크 (로드 불가)
META, RUN_META = "meta.json", "run_meta.json"


class UnifiedTaskModel(RuntimeError):
    """rescue / explore 분리 전 통합 task 네트워크로 학습된 모델 (rescue / explore 가 learn)."""


class IncompatibleModel(RuntimeError):
    """지금 코드로 로드할 수 없는 모델 — 예전 모드 이름 (rule) 또는 U 노드 입력 차원이 다름 (κ 추가 전)."""


def check_modes(m, training=False):
    """{구성요소: 모드} 검사 — 키 = COMPONENT_KEYS, 값 = COMPONENT_MODES, 조합 규칙 (role greedy -> rescue · explore greedy,
    role cbba -> rescue cbba · explore greedy, rescue cbba -> role cbba | learn), training 이면 learn 하나 이상. 어기면 ValueError."""
    m = dict(m)
    if set(m) != set(COMPONENT_KEYS) or any(m[k] not in COMPONENT_MODES[k] for k in COMPONENT_KEYS):
        raise ValueError(f"components {m} — 키 {COMPONENT_KEYS}, 값 {COMPONENT_MODES}")
    if m["role"] == "greedy" and (m["rescue"], m["explore"]) != ("greedy", "greedy"):
        raise ValueError(f"components {m} — role greedy 이면 rescue greedy · explore greedy")
    if m["role"] == "cbba" and (m["rescue"], m["explore"]) != ("cbba", "greedy"):
        raise ValueError(f"components {m} — role cbba 이면 rescue cbba · explore greedy")
    if m["rescue"] == "cbba" and m["role"] not in ("cbba", "learn"):
        raise ValueError(f"components {m} — rescue cbba 이면 role 은 cbba 또는 learn")
    if training and "learn" not in m.values():
        raise ValueError(f"components {m} — 학습하려면 learn 인 구성요소가 하나 이상 필요")
    return m


def modes_of(components):
    """{구성요소: {mode, path}} 또는 {구성요소: 모드} -> {구성요소: 모드}."""
    return check_modes({k: (v["mode"] if isinstance(v, dict) else v) for k, v in components.items()})


def combo_name(modes, order_role="auto"):
    """{구성요소: 모드} (또는 {구성요소: {mode, path}}) -> "<role>_<rescue>_<explore>" (learn 에 path 가 있어도 learn). order_role 이
    조합의 자동 순서와 다르면 꼬리 _rf / _id (policies/decision_order.py resolve_order — 조합에 허용되지 않는 순서면 ValueError)."""
    from policies.decision_order import resolve_order
    m = modes_of(modes)
    name = "_".join(m[k] for k in COMPONENT_KEYS)
    role = resolve_order(m, order_role)["role"]
    return name + (f"_{ORDER_TAG[role]}" if role != resolve_order(m, "auto")["role"] else "")


def combo_of_name(name):
    """폴더 이름 -> {구성요소: 모드} (이름 · <이름>_<YYYYMMDD_HHMMSS>[_smoke] 가 아니거나 조합 규칙에 안 맞으면 None)."""
    mt = COMBO_RE.match(name or "")
    if not mt:
        return None
    try:
        return check_modes(dict(zip(COMPONENT_KEYS, mt.groups()[:3])))
    except ValueError:
        return None


def order_of_name(name):
    """폴더 이름의 role 순서 꼬리 (_rf / _id) -> role_front | id, 꼬리 없거나 이름이 아니면 None."""
    mt = COMBO_RE.match(name or "")
    tag = mt.group(4) if mt else None
    return {v: k for k, v in ORDER_TAG.items()}.get(tag)


def combo_of_path(path, levels=4):
    """path 와 그 위 폴더들 (levels 단계) 중 처음 나오는 조합 이름 폴더의 {구성요소: 모드} (없으면 None)."""
    d = os.path.abspath(path)
    for _ in range(levels):
        m = combo_of_name(os.path.basename(d))
        if m:
            return m
        d = os.path.dirname(d)
    return None


def modes_from_params(train_cfg):
    """학습 config (params.json) 에 저장된 구성요소 모드 (env_config.components). 없으면 None."""
    env = (train_cfg or {}).get("env_config") or {}
    c = env.get("components")
    if isinstance(c, dict) and set(c) == set(COMPONENT_KEYS):
        return modes_of(c)
    return None


def order_from_params(train_cfg):
    """학습 config (params.json) 의 env_config.order.role (없으면 auto)."""
    return str((((train_cfg or {}).get("env_config") or {}).get("order") or {}).get("role") or "auto")


def describe_components(components):
    """{구성요소: {mode, path}} -> "role learn(from best_model/learn_greedy_greedy/model_v01) · rescue learn · explore greedy"
    (learn 인데 path 에서 시작했으면 "learn(from ...)")."""
    out = []
    for k in COMPONENT_KEYS:
        c = components[k]
        p = c.get("path")
        tag = f"(from {p.replace('marl_models/', '')})" if p and c["mode"] == "learn" else ""
        out.append(f"{k} {c['mode']}{tag}")
    return " · ".join(out)


def components_from_meta(meta, path=None, train_cfg=None):
    """meta.json / run_meta.json -> {구성요소: {mode, path}}. 구성요소 정보가 없으면 path 의 폴더 이름
    (combo_of_path) -> train_cfg (params.json) 에 저장된 구성요소 -> 전부 learn."""
    comp = (meta or {}).get("components")
    if isinstance(comp, dict) and set(comp) == set(COMPONENT_KEYS) and all(isinstance(v, dict) for v in comp.values()):
        out = {k: {"mode": comp[k]["mode"], "path": comp[k].get("path")} for k in COMPONENT_KEYS}
    else:
        m = (combo_of_path(path) if path else None) or modes_from_params(train_cfg) or {k: "learn" for k in COMPONENT_KEYS}
        out = {k: {"mode": m[k], "path": None} for k in COMPONENT_KEYS}
    check_modes({k: v["mode"] for k, v in out.items()})
    return out


def actor_prefixes(modes):
    """실행에 쓰는 actor 접두어 (learn 인 구성요소) — 가중치 로드는 이 부분만 strict."""
    return tuple(ACTOR[k] for k in COMPONENT_KEYS if modes[k] == "learn")


def env_with_components(env_config, modes, order_role="auto"):
    """env_config 사본에 구성요소 모드 ({구성요소: 모드}) 와 order.role (env/role/simulation.py) 을 넣는다."""
    return dict(env_config, components=check_modes(modes), order=dict(env_config.get("order") or {}, role=order_role))


def rel(path):
    """레포 기준 상대 경로 (레포 밖이면 절대 경로)."""
    p = os.path.abspath(path)
    return os.path.relpath(p, REPO_ROOT) if p.startswith(REPO_ROOT + os.sep) else p


def abs_path(path):
    return path if os.path.isabs(path) else os.path.join(REPO_ROOT, path)


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def find_checkpoint(path):
    """모델 경로 -> checkpoint-* 파일. 폴더면 best_info.json 의 checkpoint, 없으면 가장 큰 checkpoint_XXXXXX, 없으면 그 폴더."""
    path = abs_path(path)
    if os.path.isdir(path) and not os.path.basename(path).startswith("checkpoint_"):
        info = _read_json(os.path.join(path, "best_info.json")) or {}
        named = os.path.join(path, str(info.get("checkpoint") or ""))
        dirs = sorted((d for d in os.listdir(path) if d.startswith("checkpoint_") and os.path.isdir(os.path.join(path, d))),
                      key=lambda d: int(re.sub(r"\D", "", d) or 0))
        if info.get("checkpoint") and os.path.isdir(named):
            path = named
        elif dirs:
            path = os.path.join(path, dirs[-1])
    return resolve_checkpoint(path)


def find_meta(checkpoint):
    """checkpoint-* 파일에서 위로 올라가며 meta.json (모델 폴더) -> run_meta.json (run 폴더). 반환 (meta, 종류, 폴더) 또는
    (None, None, None)."""
    d = os.path.dirname(os.path.abspath(checkpoint))
    for name in (META, RUN_META):
        cur = d
        for _ in range(4):
            m = _read_json(os.path.join(cur, name))
            if m is not None:
                return m, name, cur
            cur = os.path.dirname(cur)
    return None, None, None


def iteration_of(checkpoint):
    m = re.search(r"checkpoint[-_]0*(\d+)", os.path.basename(os.path.dirname(checkpoint)) or "")
    return int(m.group(1)) if m else None


class ModelSpec:
    def __init__(self, path, checkpoint, components, meta, meta_kind, weights, train_cfg):
        self.path, self.checkpoint, self.components = path, checkpoint, components
        self.modes = {k: v["mode"] for k, v in components.items()}
        self.order_role = order_from_params(train_cfg)
        self.combo = combo_name(self.modes, self.order_role)
        self.meta, self.meta_kind, self.weights, self.train_cfg = meta, meta_kind, weights, train_cfg
        self.iteration = iteration_of(checkpoint)

    def describe(self):
        return describe_components(self.components)


def inspect_model(path, with_weights=False, use=COMPONENT_KEYS):
    """모델 경로 -> ModelSpec. with_weights=False 면 가중치를 읽지 않는다 (조합 요약 · 목록용). 구성요소: meta.json -> run_meta.json
    -> 폴더 이름 -> params.json (components_from_meta). 모드 이름이 지금 규칙이 아니면 IncompatibleModel, with_weights 면 learn
    구성요소 (use 중) 의 U 노드 입력 차원도 확인 (다르면 IncompatibleModel). use = 쓸 구성요소 (학습의 path 로드는 그 구성요소
    하나) — 그중 rescue / explore 가 learn 인데 통합 task 네트워크 구조면 UnifiedTaskModel."""
    ck = find_checkpoint(path)
    meta, kind, _ = find_meta(ck)
    pj = find_params_json(ck)
    train_cfg = _read_json(pj) if pj else None
    if train_cfg is None:
        raise FileNotFoundError(f"params.json (학습 config) 을 찾지 못함: {ck}")
    try:
        comp = components_from_meta(meta, ck, train_cfg)
    except ValueError as e:
        raise IncompatibleModel(f"cannot load: {rel(path)} — 지금 모드 이름 · 조합 규칙 ({COMPONENT_MODES}) 이 아닌 예전 모델 "
                                f"({str(e).splitlines()[0]}) — 새로 학습하세요") from None
    cmc = (train_cfg.get("model") or {}).get("custom_model_config") or {}
    task_net = any(comp[k]["mode"] == "learn" for k in ("rescue", "explore") if k in use)
    if task_net and not {"rescue", "explore"} <= set(cmc):
        raise UnifiedTaskModel(f"structure mismatch: {rel(path)} 은 예전 통합 task 네트워크 (rescue / explore 분리 전) 로 학습된 "
                               f"모델 — 지금 코드 (rescue / explore 네트워크 분리) 로는 로드할 수 없습니다 (새로 학습하세요)")
    weights = None
    if with_weights:
        weights = read_weights(ck)
        if task_net and any(k.startswith(UNIFIED_TASK) for k in weights):
            raise UnifiedTaskModel(f"structure mismatch: {rel(path)} 의 가중치가 예전 통합 task 네트워크 ({UNIFIED_TASK}*) — "
                                   f"rescue / explore 분리 구조로는 로드할 수 없습니다 (새로 학습하세요)")
        from env.role.graph_obs import FU
        for k in use:
            w = weights.get(f"{ACTOR[k]}gnn.enc.U.0.weight") if comp[k]["mode"] == "learn" else None
            if w is not None and tuple(w.shape)[-1] != FU:
                raise IncompatibleModel(f"cannot load: {rel(path)} — {k} 네트워크의 U 노드 입력이 {tuple(w.shape)[-1]} 차원, 지금 그래프는 "
                                        f"{FU} 차원 (κ 추가 전 모델) — 새로 학습하세요")
    return ModelSpec(rel(path), ck, comp, meta, kind, weights, train_cfg)


def load_model(path, use=COMPONENT_KEYS):
    """모델 경로 -> ModelSpec (구성요소 모드 · 가중치 · 학습 config). use 는 inspect_model 과 같다."""
    return inspect_model(path, with_weights=True, use=use)


def _pick(weights, prefixes):
    return {k: v for k, v in weights.items() if k.startswith(tuple(prefixes))}


def same_names_shapes(target, source, label):
    """target / source ({이름: 텐서 | 배열}) 의 이름 집합 · shape 가 같은지 (다르면 RuntimeError)."""
    ta = {k: tuple(getattr(v, "shape", ())) for k, v in target.items()}
    sb = {k: tuple(getattr(v, "shape", ())) for k, v in source.items()}
    if set(ta) != set(sb):
        raise RuntimeError(f"{label}: 파라미터 이름 불일치 — 대상에만 {sorted(set(ta) - set(sb))[:5]}, "
                           f"원본에만 {sorted(set(sb) - set(ta))[:5]}")
    bad = [(k, sb[k], ta[k]) for k in ta if ta[k] != sb[k]]
    if bad:
        raise RuntimeError(f"{label}: shape 불일치 " + ", ".join(f"{k} {s} -> {t}" for k, s, t in bad[:5]))


def load_prefixes(model, weights, prefixes, label="weights"):
    """torch 모델에 weights 중 prefixes 부분을 strict 로드 (모델의 같은 부분과 이름 · shape 가 전부 같아야 함)."""
    import numpy as np
    import torch
    target = model.state_dict()
    tsub, wsub = _pick(target, prefixes), _pick(weights, prefixes)
    same_names_shapes(tsub, wsub, label)
    new = dict(target)
    for k, v in wsub.items():
        new[k] = torch.as_tensor(np.asarray(v.cpu() if hasattr(v, "cpu") else v)).to(target[k].device).to(target[k].dtype)
    model.load_state_dict(new, strict=True)
    return sorted(wsub)

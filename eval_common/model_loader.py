"""모델 경로 하나로 구성요소별 모드 + 가중치를 정하는 공통 로더 — 학습 (구성요소 path 로드) · GUI · main_mc 가
모두 이 함수로 모델을 읽는다.

구성요소 role / rescue / explore, 모드 (COMPONENT_MODES):
    role     learn (역할 네트워크 — 그룹 안 UAV 번호 오름차순으로 결정) | llf | cbba (규칙 role — 할당기가 역할까지 정한다:
             재결정 UAV 중 용량 0 은 RETURN, 나머지는 전부 구조 할당에 참여해 배정받으면 RESCUE, 못 받으면 EXPLORE (탐색할 곳이 없으면
             RETURN). rescue 할당기 = role 과 같은 모드 — env/role/simulation.py _decide)
    rescue   learn (구조 네트워크) | llf (LLF 매칭) | cbba (CBBA 번들) — llf / cbba 는 역할 단계 뒤 env 가 할당
             (policies/rescue_assign.py, 네트워크 호출 · 학습 없음)
    explore  learn (탐색 네트워크) | utility (점수 규칙) | minpos (MinPos) — policies/role_rules.py, 네트워크 호출 · 학습 없음
    learn 은 path 가 있으면 그 가중치에서 시작 — 저장된 모델에서는 그 run 이 학습한 구성요소.
조합 (check_modes — config 로드 · 명령줄 · GUI 공통): COMBOS 5 가지만 (role / rescue / explore)
    llf_minpos (llf / llf / minpos), cbba_utility (cbba / cbba / utility)          모델 없이 실행 (needs_model False — 메모리 노드는
                                                                                   GNN 입력이라 행동과 무관, _nomem 꼬리 없음)
    learn_llf_minpos (learn / llf / minpos), learn_cbba_utility (learn / cbba / utility)   role 만 학습
    learn_learn_learn (learn / learn / learn)                                       세 네트워크 (memory off 면 learn_learn_learn_nomem)
    탐색 모드는 rescue 모드로 정해진다 (EXPLORE_OF: llf -> minpos, cbba -> utility, learn -> learn). 그 밖의 조합은 ValueError.

    spec = load_model(path)        path = best 모델 폴더 (best_model/<이름>/model_vXX), 학습 체크포인트 폴더
                                   (<run>/checkpoints/checkpoint_XXXXXX 또는 checkpoints/best) 또는 checkpoint-* 파일
    spec.components                {"role" | "rescue" | "explore": {"mode": 모드, "path": 시작 가중치 모델 | None}}
    spec.modes                     {구성요소: 모드}
    spec.weights                   {파라미터 이름: numpy}
    spec.combo                     이름 "learn_<rescue 모드>_<explore 모드>[_nomem]" (예: learn_cbba_utility, learn_learn_learn_nomem)
    spec.describe()                "role learn(from best_model/learn_cbba_utility/model_v01) · rescue cbba · explore utility"
    inspect_model(path)            가중치 없이 같은 판정 (목록 · 요약용)
    env_with_components(env, m, memory)  env_config 에 구성요소 모드 · memory.enabled 를 넣은 사본 (learn 이 아닌 결정은 env 가,
                                   memory None = env 의 값 그대로 — 모델 없는 조합)
    combo_name(modes, memory)      {구성요소: 모드} (+ memory) -> 이름 (run 폴더 marl_models/<이름>_<시각>, best_model/<이름>/model_vXX)
    combo_of_name(name)            폴더 이름 (<이름> 또는 <이름>_<YYYYMMDD_HHMMSS>[_smoke]) -> {구성요소: 모드} 또는 None
                                   (COMBOS 밖의 조합, cbba_cbba_utility 처럼 role 규칙 조합을 세 마디로 쓰면 None, 모델 없는 조합의
                                   _nomem 도 None)
    memory_of_name(name)           폴더 이름의 메모리 꼬리 _nomem -> False, 없으면 True
    needs_model(modes)             learn 구성요소가 있는가 (없으면 모델 없이 실행)
    spec.memory_enabled            학습 때 env_config.memory.enabled (메타데이터 memory.enabled), 메타데이터에 없으면 None
    spec.train_seed / seed_label   학습 seed (메타데이터 train_seed, training/seeding.py) — 기록 전 모델은 spec.seed_recorded False
                                   ("seed 미기록", 로드는 막지 않음)
    require_memory(spec)           spec.memory_enabled (None 이면 MissingMemory — 모델을 env 에서 실행하는 곳은 이 값만 쓴다)
    load_prefixes(model, weights, prefixes)  접두어로 고른 파라미터를 strict 로드 (이름 · shape 불일치는 에러)
    actor_prefixes(modes)          실행에 쓰는 actor 네트워크 접두어 (learn 인 구성요소)
네트워크 단위 (접두어 PREFIXES): role · rescue · explore — 로드 · 고정 · 시작 가중치 모두.
구성요소 판정 순서: 모델 폴더의 meta.json -> run 폴더의 run_meta.json -> 폴더 이름 (best_model/<이름>/model_vXX,
marl_models/<이름>_<시각>) -> 학습 config (params.json) 에 저장된 구성요소 (env_config.components) -> 전부 learn.
이름: role learn = learn_<rescue>_<explore>[_nomem], role llf / cbba = <role>_<explore>[_nomem] (run 폴더는 뒤에
_<YYYYMMDD_HHMMSS>[_smoke]). _nomem = 메모리 노드 없이 학습 (env_config.memory.enabled false) — learn 구성요소가 있는 조합만.
메타데이터 (run 폴더 run_meta.json · best 모델 폴더 meta.json, training/train.py 가 저장): memory {"enabled": bool}. 모델을 실행할 때
env 의 memory.enabled 는 이 값 하나로 정한다 (env_with_components — 평가 · GUI yaml 에는 memory.enabled 가 없다). 메타데이터에 memory 가
없는 모델은 실행할 수 없다 (MissingMemory, spec.combo = None).
로드 불가 (IncompatibleModel, GUI 목록에서는 "(cannot load)"): 모드 · 조합이 지금 규칙이 아님 (COMPONENT_MODES 밖의 예전 모드 이름,
COMBOS 밖의 조합), learn 구성요소의 U 노드 입력 차원이 메타데이터 memory.enabled 의 지금 그래프 (env/role/graph_obs.py fu —
memory on 13 / off 11) 와 다름 (κ 추가 전 12 차원 모델, linked · age 를 빼기 전 13 차원 _nomem 모델) — 새로 학습해야 한다.
rescue / explore 를 하나로 쓰던 예전 통합 task 네트워크 (net.task_net.*) 로 학습된 모델도 로드 불가 (UnifiedTaskModel).
"""
import json
import os
import re

from eval_common.checkpoint_policy import find_params_json, read_weights, resolve_checkpoint

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMPONENT_KEYS = ("role", "rescue", "explore")
COMPONENT_MODES = {"role": ("learn", "llf", "cbba"), "rescue": ("learn", "llf", "cbba"), "explore": ("learn", "utility", "minpos")}
RULE_ROLES = ("llf", "cbba")                                                     # 규칙 role (할당기가 역할까지, rescue = role)
EXPLORE_OF = {"llf": "minpos", "cbba": "utility", "learn": "learn"}               # rescue 모드 -> 탐색 모드 (조합 규칙)
COMBOS = (("llf", "llf", "minpos"), ("cbba", "cbba", "utility"), ("learn", "llf", "minpos"), ("learn", "cbba", "utility"),
          ("learn", "learn", "learn"))                                           # 허용 조합 (role, rescue, explore)
COMBO_RE = re.compile(r"^(?:learn_(learn|llf|cbba)|(llf|cbba))_(learn|utility|minpos)(_nomem)?(?:_s\d+)?(?:_\d{8}_\d{6})?(?:_smoke)?$")
NOMEM = "_nomem"                                                                 # 메모리 노드 없이 (memory.enabled false) 이름 꼬리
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
    """지금 코드로 로드할 수 없는 모델 — COMPONENT_MODES 밖의 예전 모드 이름 또는 U 노드 입력 차원이 다름 (κ 추가 전)."""


class MissingMemory(IncompatibleModel):
    """메타데이터 (meta.json / run_meta.json) 에 memory.enabled 가 없는 모델 — 메모리 노드 사용 여부를 정할 수 없어 실행 불가."""


def check_modes(m):
    """{구성요소: 모드} 검사 — 키 = COMPONENT_KEYS, 값 = COMPONENT_MODES, (role, rescue, explore) 가 COMBOS 중 하나. 어기면
    ValueError."""
    m = dict(m)
    if set(m) != set(COMPONENT_KEYS) or any(m[k] not in COMPONENT_MODES[k] for k in COMPONENT_KEYS):
        raise ValueError(f"components {m} — 키 {COMPONENT_KEYS}, 값 {COMPONENT_MODES}")
    if tuple(m[k] for k in COMPONENT_KEYS) not in COMBOS:
        raise ValueError(f"components {m} — 허용 조합 (role, rescue, explore) {COMBOS} 이 아님")
    return m


def needs_model(modes):
    """learn 구성요소가 있는가 ({구성요소: 모드} 또는 {구성요소: {mode, path}}) — 없으면 모델 없이 실행 (네트워크 없음)."""
    return any((v["mode"] if isinstance(v, dict) else v) == "learn" for v in dict(modes).values())


def modes_of(components):
    """{구성요소: {mode, path}} 또는 {구성요소: 모드} -> {구성요소: 모드}."""
    return check_modes({k: (v["mode"] if isinstance(v, dict) else v) for k, v in components.items()})


def combo_name(modes, memory=True):
    """{구성요소: 모드} (또는 {구성요소: {mode, path}}) -> "learn_<rescue>_<explore>" / "<role>_<explore>" (role llf / cbba,
    learn 에 path 가 있어도 learn). memory false 면 꼬리 _nomem — learn 구성요소가 있는 조합만 (모델 없는 조합은 꼬리 없음)."""
    m = modes_of(modes)
    parts = [m[k] for k in COMPONENT_KEYS] if m["role"] == "learn" else [m["role"], m["explore"]]
    return "_".join(parts) + ("" if memory or not needs_model(m) else NOMEM)


def combo_of_name(name):
    """폴더 이름 -> {구성요소: 모드} (이름 · <이름>_<YYYYMMDD_HHMMSS>[_smoke] 가 아니거나 COMBOS 밖이면 None)."""
    mt = COMBO_RE.match(name or "")
    if not mt:
        return None
    rescue, role, explore, nomem = mt.groups()
    m = {"role": "learn", "rescue": rescue, "explore": explore} if role is None else \
        {"role": role, "rescue": role, "explore": explore}
    if nomem and not needs_model(m):
        return None                                          # 모델 없는 조합에는 _nomem 꼬리가 없다
    try:
        return check_modes(m)
    except ValueError:
        return None


def memory_of_name(name):
    """폴더 · 조합 이름의 _nomem 꼬리 -> False (메모리 노드 없음), 없으면 True."""
    mt = COMBO_RE.match(name or "")
    return not (mt and mt.group(4))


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


def describe_components(components):
    """{구성요소: {mode, path}} -> "role learn(from best_model/learn_cbba_utility/model_v01) · rescue cbba · explore utility"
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


def env_with_components(env_config, modes, memory=True):
    """env_config 사본에 구성요소 모드 ({구성요소: 모드}), memory.enabled (env/role/simulation.py) 를 넣는다. memory None 이면
    env_config 의 memory 그대로 (모델 없는 조합 — 평가 · GUI yaml 에는 enabled 가 없으니 env 기본값)."""
    out = dict(env_config, components=check_modes(modes))
    if memory is not None:
        out["memory"] = dict(env_config.get("memory") or {}, enabled=bool(memory))
    return out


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


def memory_of_meta(meta):
    """메타데이터의 memory.enabled (bool), 없으면 None."""
    v = ((meta or {}).get("memory") or {}).get("enabled")
    return None if v is None else bool(v)


def seed_text(recorded, seed):
    """학습 seed 표시: 'seed 0' / 'seed null' (고정 안 하고 학습) / 'seed 미기록' (seed 를 기록하기 전 모델)."""
    return "seed 미기록" if not recorded else f"seed {'null' if seed is None else seed}"


def require_memory(spec):
    """spec.memory_enabled — 메타데이터에 없으면 MissingMemory."""
    if spec.memory_enabled is None:
        raise MissingMemory(f"cannot load: {spec.path} — 메타데이터 (meta.json / run_meta.json) 에 memory.enabled 가 없음 "
                            f"(메모리 노드 사용 여부를 정할 수 없음) — 새로 학습하세요")
    return spec.memory_enabled


class ModelSpec:
    def __init__(self, path, checkpoint, components, meta, meta_kind, weights, train_cfg):
        self.path, self.checkpoint, self.components = path, checkpoint, components
        self.modes = {k: v["mode"] for k, v in components.items()}
        self.memory_enabled = memory_of_meta(meta)
        self.combo = None if self.memory_enabled is None else combo_name(self.modes, self.memory_enabled)
        self.meta, self.meta_kind, self.weights, self.train_cfg = meta, meta_kind, weights, train_cfg
        self.iteration = iteration_of(checkpoint)
        self.seed_recorded = "train_seed" in (meta or {})
        self.train_seed = (meta or {}).get("train_seed")

    @property
    def seed_label(self):
        return seed_text(self.seed_recorded, self.train_seed)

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
        raise IncompatibleModel(f"cannot load: {rel(path)} — 지금 모드 이름 · 허용 조합 ({COMBOS}) 이 아닌 모델 "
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
        from env.role.graph_obs import fu
        mem = memory_of_meta(meta)
        want = None if mem is None else fu(mem)                  # memory 메타데이터가 없으면 require_memory 가 MissingMemory
        for k in use:
            w = weights.get(f"{ACTOR[k]}gnn.enc.U.0.weight") if comp[k]["mode"] == "learn" else None
            if w is not None and want is not None and tuple(w.shape)[-1] != want:
                raise IncompatibleModel(
                    f"cannot load: {rel(path)} — {k} 네트워크의 U 노드 입력이 {tuple(w.shape)[-1]} 차원, 지금 그래프는 memory "
                    f"{'on' if mem else 'off'} 에서 {want} 차원 (memory off = linked · age 를 뺀 11 차원, 예전 _nomem 모델은 13 차원 · "
                    f"κ 추가 전 모델은 12 차원) — 새로 학습하세요")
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

"""학습 엔트리포인트.

    python -m training.train -t 10                  # training/config/env.yaml + role.yaml + task.yaml, 10M steps
    python -m training.train --role_path marl_models/best_model/learn_llf_utility/model_v01 --rescue learn --explore learn
    python -m training.train --rescue llf --explore utility       # role 만 학습 (learn_llf_utility)
    python -m training.train --rescue cbba --explore minpos         # role 만 학습, 구조 할당 CBBA, 탐색 MinPos (learn_cbba_minpos)
    (env.yaml components.role.mode: cbba, explore.mode: learn)       # 규칙 role CBBA, explore 만 학습 (cbba_learn)
    python -m training.train --smoke                # 1 iteration 만
    python -m training.train --local --smoke --run_root /tmp/scratch   # 워커 없이, run 폴더를 다른 곳에

학습 구성요소 (env.yaml components, 명령줄 --<role|rescue|explore> / --<...>_path 가 우선) — role learn | llf | cbba,
rescue learn | llf | cbba, explore learn | utility | minpos (learn_<rescue>_<explore> 9 가지 + <role>_<explore> 6 가지):
    role llf / cbba (규칙 role — 할당기가 역할까지) 면 rescue = role (yaml 의 components.rescue.mode 는 쓰지 않음, 명령줄 --rescue 가
                          role 과 다르면 SystemExit). 학습하는 네트워크는 explore 뿐 (<role>_learn — role · rescue 네트워크는 학습 ·
                          호출 없음, critic 도 explore 만). learn 구성요소가 없는 조합 (cbba_utility 등) 은 학습할 네트워크가 없다
                          (SystemExit)
    llf / cbba (구조)  역할 단계 뒤 LLF 매칭 / CBBA, utility / minpos (탐색)  점수 규칙 / MinPos (env 안의 결정적 계산 — 네트워크
                          호출 · 학습 없음)
    learn   학습 (rollout 은 샘플링). path 가 있으면 그 모델의 그 구성요소 가중치로 시작 (접두어 strict), 없으면 무작위 초기화
    시작 검증 (SystemExit): 모드 값 (eval_common/model_loader.py check_modes), path 가 없는 경로이거나 path 모델에서 그 구성요소가
    learn 이 아니거나 구조 불일치
    이름 (eval_common/model_loader.py combo_name) = learn_<rescue 모드>_<explore 모드> / <role 모드>_<explore 모드> (learn 에 path 가
    있어도 learn), env.yaml env_config.memory.enabled false 면 그 뒤에 _nomem (예: learn_learn_learn_nomem, cbba_learn)
    -> run 폴더 marl_models/<이름>_s<seed>_<시각> (env.yaml seed, null 이면 _s<seed> 없음) · best 모델 best_model/<이름>/model_vXX (seed 는 메타데이터 train_seed)
best 기준 = 고정 seed 평가 (eval.every iteration 마다, main_mc 와 같은 seed 설정, 모든 네트워크 argmax) 의 구조율 최대,
          같으면 에피소드 길이가 짧은 쪽 (training/fixed_seed_eval.py, training/callbacks.py). 평가는 학습 중인 모델만 실행하고,
          기준선 (eval.baselines: 조합 이름별 구조율, 예 learn_cbba_utility) 은 config 숫자로 로그 · 그림에만 쓴다.

이어서 학습: --resume <run>/checkpoints/checkpoint_XXXXXX. run_meta.json 이 있는 run 의 체크포인트면 그 run 폴더에 이어 쓰고
그 run 의 구성요소 설정을 쓴다 (지금 config 와 다르면 경고, 폴더 이름과 무관 — 옮겨진 run 도 됨). 그 밖의 체크포인트 (run_meta.json
없음) 는 지금 config 로 새 run 폴더를
만든다 (기존 폴더는 건드리지 않음).

저장 구조 (새 학습은 항상 새 폴더 — 기존 run 을 지우거나 덮어쓰지 않는다):
    marl_models/<이름>_<YYYYMMDD_HHMMSS>[_smoke]/   (예: learn_cbba_utility_20261111_220048, --run_root 로 바꿈)
        run_meta.json                           combo, 구성요소별 {mode, path, path_abs, source}, memory
                                                {enabled}, 시작 시각, config 사본 — best 모델 meta.json 도 같은 키 (로드할 때
                                                memory 자동 적용)
        checkpoints/checkpoint_XXXXXX/          CHECKPOINT_FREQ(10) iteration 마다 저장, 전부 유지
        checkpoints/best/checkpoint_XXXXXX/     eval 기준 best (갱신될 때마다 교체, best_info.json 포함)
        fig_*.png / .pdf (--plot-every 마다), eval_latest.json,
        progress.csv, result.json, events.out.tfevents.*, params.json
    marl_models/best_model/<이름>/model_vXX/   이번 학습의 best (그 폴더의 다음 빈 버전 번호, 학습마다 새 버전)
        checkpoint_XXXXXX/, params.json, best_info.json, meta.json (run_meta + run 경로 + iteration + eval rescue), fig_*.png
체크포인트를 저장할 때마다 바로 디스크에 남으므로 학습이 중간에 멈춰도 그때까지의 체크포인트와 best 모델은 남는다.
Ctrl+C 로 멈추면 그 시점도 한 번 더 저장한다. --smoke 는 best_model/ 에 승격하지 않는다 (checkpoints/best/ 는 저장).
"""
import os
import sys

# 스크립트를 직접 실행해도 (python training/train.py, IDE 실행 버튼) 패키지를 찾도록 레포 루트를 경로에 추가.
# Ray 워커 프로세스도 같은 경로를 쓰도록 PYTHONPATH 에도 넣고, 상대 경로(maps/, config)를 위해 루트로 이동한다.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ["PYTHONPATH"] = ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")
os.chdir(ROOT)

import argparse
import csv
import glob
import json
import shutil
import time

import ray
from ray.tune.logger import UnifiedLogger

from training.callbacks import RoleCallbacks
from training.catalog import register_all
from eval_common.checkpoint_policy import resolve_checkpoint, restore_or_explain
from eval_common.model_loader import (COMPONENT_KEYS, COMPONENT_MODES, PREFIXES, IncompatibleModel, UnifiedTaskModel, abs_path,
                                      check_modes, components_from_meta, combo_name, describe_components, inspect_model,
                                      load_model, load_prefixes, needs_model, rel, RULE_ROLES)
from training.config_loader import load_config, reward_settings_line
from training.role.ppo import RolePPOTrainer
from training.reward_plot import PREV_PROGRESS, read_progress, save_figures

# 이어서 학습할 체크포인트. None = 새로 학습 (항상 새 run 폴더)
# 실행 인자 --resume 을 주면 그쪽이 우선. 예)
#   RESUME = "marl_models/learn_cbba_utility_20261111_220048/checkpoints/checkpoint_000200"
#   RESUME = "marl_models/best_model/2026-10-16_20-50-03_role/checkpoint_000180"
RESUME = None

RUN_ROOT = os.path.join(ROOT, "marl_models")
BEST_ROOT = os.path.join(ROOT, "marl_models", "best_model")
CHECKPOINT_FREQ = 10   # iteration
# Ray object store 크기 (GB). 워커가 보내는 샘플 = 관측 (약 130 KB / step, obs + new_obs 면 2 배) x rollout_fragment_length
# x num_envs_per_worker -> 워커 하나가 한 번에 약 100 MB. num_workers 를 늘리면 이 값도 키울 것 (모자라면 ObjectStoreFullError,
# 2 GB 면 워커 8 개까지만 버팀)
OBJECT_STORE_GB = 10


def _ray_init(num_gpus):
    """대시보드 끄고 object store 를 작게 잡아 Windows 에서 기동을 가볍게 한다.
    참고: 'Redis has started but no raylets have registered yet' 가 나고 raylet.err 에
    'node_manager_hostname contains invalid UTF-8' 가 쌓이면 컴퓨터 이름에 한글이 있는 것 -> PC 이름을 영문으로 변경."""
    try:
        ray.init(num_gpus=num_gpus,
                 include_dashboard=False,
                 object_store_memory=int(OBJECT_STORE_GB * 1e9))   # 기본 (RAM 의 30%) 보다 작게, 워커 수에 맞춰 OBJECT_STORE_GB
    except RuntimeError:
        tmp = os.path.join(os.environ.get("TEMP", "/tmp"), "ray", "session_latest", "logs")
        print(f"[train] ray.init 실패. raylet 로그 확인: {tmp}  (raylet.out / raylet.err)\n"
              f"        raylet.err 에 'invalid UTF-8' 이 보이면 Windows 컴퓨터 이름을 영문으로 바꾸고 재부팅.")
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="*",
                    help="config yaml (생략하면 training/config/env.yaml + role.yaml + task.yaml)")
    ap.add_argument("-t", "--timesteps", type=float, default=10, help="총 step 수 (백만)")
    ap.add_argument("--smoke", action="store_true", help="1 iteration 만 돌려 파이프라인 점검")
    ap.add_argument("--smoke-iters", type=int, default=1, help="--smoke 일 때 돌릴 iteration 수")
    ap.add_argument("--resume", "--restore", dest="restore", default=RESUME,
                    help="이 체크포인트에서 이어서 학습 (checkpoint_XXXXXX 폴더 또는 checkpoint-XX 파일)")
    ap.add_argument("--local", action="store_true", help="num_workers=0 로컬 디버그")
    for k in COMPONENT_KEYS:                               # env.yaml components 보다 우선
        ap.add_argument(f"--{k}", choices=COMPONENT_MODES[k], default=None, help=f"{k} 구성요소 모드 (env.yaml components.{k}.mode)")
        ap.add_argument(f"--{k}_path", default=None, help=f"{k} 구성요소 path 모델 (env.yaml components.{k}.path)")
    ap.add_argument("--run_root", default=RUN_ROOT, help="run 폴더를 만들 곳 (기본 marl_models/)")
    ap.add_argument("--plot-every", type=int, default=10,
                    help="학습 그래프 (fig_training_performance / fig_rewards / fig_learning / fig_behavior / fig_undiscovered) "
                         "저장 주기 (iteration)")
    args = ap.parse_args()

    config = load_config(args.config)                      # 여러 파일이면 앞에서부터 합침
    print(f"[train] config {', '.join(args.config) if args.config else 'env.yaml + role.yaml + task.yaml'}")
    yaml_cfg = json.loads(json.dumps(config, default=str))  # run_meta.json 의 config 사본
    seed = config.get("seed")                              # 학습 seed (env.yaml seed, training/seeding.py) — null = 고정 안 함
    if args.restore:
        args.restore = resolve_checkpoint(args.restore)   # checkpoint_XXXXXX 폴더 경로도 받는다
        _check_resume_meta(args.restore, config)
    resume_dir = _run_dir_of(args.restore) if args.restore else None
    comps = setup_components(config, args, resume_dir)
    memory = bool((config["env_config"].get("memory") or {}).get("enabled", True))
    print(f"[train] memory {'on' if memory else 'off'} (env_config.memory.enabled)")

    if config.get("env") != "rescue_role":
        raise SystemExit(f"[train] config env={config.get('env')!r} — 계층 구조 env 'rescue_role' 만 지원")
    print(reward_settings_line(config, "train"))         # 실제 적용 보상 값 (env 기본값 위에 yaml)
    config["callbacks"] = RoleCallbacks          # 에피소드 지표 (custom_metrics). yaml 에는 넣지 않는다
    RoleCallbacks.eval_cfg = config.pop("eval", None)   # 고정 seed 평가 설정 (RLlib 이 모르는 키) -> driver 콜백
    config.pop("role_gamma", None)               # role 할인율 γ_r (RLlib 이 모르는 키) — model.custom_model_config.role_gamma 로 들어가 있음
    plot_cfg = config.pop("plot", None) or {}    # 학습 그래프 설정 (RLlib 이 모르는 키)
    ev = RoleCallbacks.eval_cfg or {}
    print(f"[train] eval: every {ev.get('every')} iterations, {ev.get('n_seeds', 20)} fixed seeds, greedy (best = eval rescue rate, "
          f"tie -> shorter episode)")
    ls = config.get("lr_schedule")
    print(f"[train] lr {config.get('lr')}" + (f", lr_schedule {ls} (linear, then last value)" if ls else " (constant)"))
    if args.local:
        config["num_workers"] = 0
        config["num_envs_per_worker"] = 1
    from training.seeding import provenance, seed_driver
    prov = provenance()
    if seed is not None:
        seed = int(seed)
        seed_driver(seed)                                  # driver random · numpy · torch (모델 초기 가중치)
        config["seed"] = seed                              # RLlib: 워커 w 의 seed = seed + w
        config["env_config"]["train_seed"] = seed          # env 난수: 워커 · env 번호로 파생 (training/catalog.py make_env)
    print(f"[train] train_seed {seed if seed is not None else 'null (고정 안 함)'}  git {(prov['git_commit'] or '?')[:10]}"
          f"{' (dirty)' if prov['dirty'] else ''}  host {prov['hostname']}  python {prov['python']}  torch {prov['torch']}  "
          f"ray {prov['ray']}  numpy {prov['numpy']}")


    # GPU 수를 직접 넘긴다. 안 넘기면 Ray 1.3 이 Windows 에서 WMIC 명령으로 GPU 를 찾는데,
    # Windows 11 최신 버전에는 WMIC 가 없어서 FileNotFoundError 가 난다.
    import torch
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    want = float(config.get("num_gpus", 0) or 0)
    if want > n_gpus:
        print(f"[train] yaml num_gpus={want} 이지만 torch 가 찾은 GPU 는 {n_gpus} 개 -> num_gpus={n_gpus} 로 학습")
        config["num_gpus"] = n_gpus
    print(f"[train] CUDA GPU {n_gpus} 개 감지, 학습 num_gpus={config.get('num_gpus', 0)}")
    _ray_init(num_gpus=n_gpus)
    register_all()

    # run 폴더: 새 학습은 항상 새 폴더 (기존 run 을 지우지 않음). run_meta.json 이 있는 run 의 체크포인트로 이어서 학습하면 그 폴더
    if args.restore:
        print(f"[train] 이어서 학습: {rel(args.restore)}")
    combo = combo_name(comps, memory)                     # run · best_model 폴더 이름 (+ _nomem 꼬리)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    seed_tag = "" if seed is None else f"_s{seed}"
    out_dir = resume_dir or os.path.join(abs_path(args.run_root), f"{combo}{seed_tag}_{stamp}" + ("_smoke" if args.smoke else ""))
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    if resume_dir:    # logger 가 progress.csv 를 열기 전에 기존 기록을 옮겨 둔다
        _archive_progress(out_dir, int(os.path.basename(os.path.dirname(args.restore)).rsplit("_", 1)[1]))
        with open(os.path.join(out_dir, "run_meta.json")) as f:
            run_meta = json.load(f)
        run_meta.setdefault("resumes", []).append(dict(prov, at=time.strftime("%Y-%m-%d %H:%M:%S"), checkpoint=rel(args.restore)))
        with open(os.path.join(out_dir, "run_meta.json"), "w") as f:
            json.dump(run_meta, f, indent=2)
    else:
        run_meta = dict(combo=combo, components=comps, memory={"enabled": memory}, train_seed=seed, provenance=prov,
                        run_dir=rel(out_dir), started_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                        resumed_from=rel(args.restore) if args.restore else None, config=yaml_cfg)
        with open(os.path.join(out_dir, "run_meta.json"), "w") as f:
            json.dump(run_meta, f, indent=2)
    print(f"[train] run 폴더: {rel(out_dir)}")
    best_dir = None if args.smoke else reserve_model_dir(combo, {"combo": combo, "run_dir": rel(out_dir), "train_seed": seed})
    if best_dir:
        print(f"[train] best 모델 버전 예약: {rel(best_dir)}")

    trainer = RolePPOTrainer(config=config, logger_creator=lambda cfg: UnifiedLogger(cfg, out_dir, loggers=None))
    if args.restore:
        restore_or_explain(trainer, args.restore)
    else:
        _init_weights(trainer, comps)

    saver = _Saver(trainer, out_dir, ckpt_dir, best_dir, run_meta)
    learn = [k for k, c in comps.items() if c["mode"] == "learn"]      # [train] 줄의 결정 수 (학습하는 구성요소만)
    stop_steps = int(args.timesteps * 1e6)
    try:
        while True:
            result = trainer.train()
            it = result["training_iteration"]
            cm = result.get("custom_metrics", {})
            extra = f"  rescue {cm.get('rescue_rate_mean', float('nan')):.3f}" + "".join(
                f"  {h} decisions/batch {cm.get(f'decisions_per_batch_{h}', float('nan')):.0f}" for h in learn)
            print(f"[train] iter {it}  steps {result['timesteps_total']:,}  "
                  f"reward {result['episode_reward_mean']:.3f}  len {result['episode_len_mean']:.1f}{extra}  "
                  f"({result['time_this_iter_s']:.1f}s)")
            if "eval/rescue_rate" in cm:
                saver.eval_best(result, cm)
            done = (args.smoke and it >= args.smoke_iters) or result["timesteps_total"] >= stop_steps
            if it % args.plot_every == 0 or done:
                save_figures(out_dir, baselines=ev.get("baselines"), ema_window=plot_cfg.get("ema_window", 10))
            if it % CHECKPOINT_FREQ == 0 or done:
                saver.save(result)
            if done:
                break
    except KeyboardInterrupt:
        print("\n[train] 중단 — 현재 상태를 저장합니다")
        save_figures(out_dir, baselines=ev.get("baselines"), ema_window=plot_cfg.get("ema_window", 10))
        if trainer.iteration > saver.last_saved_iter:
            saver.save(_last_result(out_dir))
    finally:
        trainer.stop()   # logger flush / 워커 종료
        ray.shutdown()


def _read_components(config, args):
    """config components (RLlib 이 모르는 키 — config 에서 뺀다) + 명령줄 --<k> / --<k>_path -> {구성요소: {mode, path}}.
    role 이 llf / cbba (규칙 role) 면 rescue = role (yaml 의 rescue 모드는 쓰지 않음, 명령줄 --rescue 가 다르면 SystemExit)."""
    raw = config.pop("components", None) or {}
    out = {}
    for k in COMPONENT_KEYS:
        c = dict(raw.get(k) or {})
        mode = getattr(args, k) or c.get("mode")
        path = getattr(args, f"{k}_path") if getattr(args, f"{k}_path") is not None else c.get("path")
        if mode not in COMPONENT_MODES[k]:
            raise SystemExit(f"[train] components.{k}.mode {mode!r} — {COMPONENT_MODES[k]}")
        out[k] = {"mode": mode, "path": path or None}
    role = out["role"]["mode"]
    if role in RULE_ROLES:
        if args.rescue is not None and args.rescue != role:
            raise SystemExit(f"[train] role {role} 이면 rescue 할당기도 {role} (rescue = role) — --rescue {args.rescue} 를 빼세요")
        out["rescue"] = {"mode": role, "path": None}
    return out


def check_components(comps):
    """시작 검증 (SystemExit) -> run_meta 의 구성요소 {mode, path (레포 상대), path_abs, source (path 모델의 그 구성요소 모드)}."""
    try:
        check_modes({k: c["mode"] for k, c in comps.items()})
    except ValueError as err:
        raise SystemExit(f"[train] {err} ({describe_components(comps)})")
    if not needs_model(comps):
        raise SystemExit(f"[train] {combo_name(comps)}: 학습할 네트워크가 없다 (learn 구성요소 없음 — 모델 없이 실행하는 조합)")
    out = {}
    for k, c in comps.items():
        e = {"mode": c["mode"], "path": None, "path_abs": None, "source": None}
        if c["path"] and c["mode"] == "learn":
            p = abs_path(c["path"])
            if not os.path.exists(p):
                raise SystemExit(f"[train] components.{k}: path {c['path']} 가 없습니다")
            try:
                spec = inspect_model(p, use=(k,))
            except (UnifiedTaskModel, IncompatibleModel, FileNotFoundError, ValueError) as err:
                raise SystemExit(f"[train] components.{k}: path {c['path']} 를 쓸 수 없음 — {err}")
            if spec.modes[k] != "learn":
                raise SystemExit(f"[train] components.{k}: path {c['path']} 모델의 {k} 는 {spec.modes[k]} ({spec.describe()}) — 가중치가 없습니다")
            e.update(path=rel(p), path_abs=p, source={"component": k, "mode": spec.modes[k], "model": spec.describe()})
        out[k] = e
    return out


def setup_components(config, args, resume_dir=None):
    """구성요소 설정을 정해 env_config.components · 모델 옵션 (custom_model_config.components) 에 넣는다. resume_dir (run_meta.json 이
    있는 run 을 이어 학습) 면 그 run 의 설정을 쓰고 지금 config 와 다르면 경고. 반환 run_meta 의 components."""
    now = _read_components(config, args)
    if resume_dir:
        with open(os.path.join(resume_dir, "run_meta.json")) as f:
            run = json.load(f)
        base, saved = components_from_meta(run), run.get("components") or {}
        comps = {}
        for k in COMPONENT_KEYS:
            r, p = saved.get(k) if isinstance(saved.get(k), dict) else {}, base[k]["path"]
            comps[k] = {"mode": base[k]["mode"], "path": p, "path_abs": r.get("path_abs") or (abs_path(p) if p else None),
                        "source": r.get("source")}
        diff = [k for k in COMPONENT_KEYS if (now[k]["mode"], now[k]["path"]) != (comps[k]["mode"], comps[k]["path"])]
        if diff:
            print(f"[warn] 이어서 학습: run 의 구성요소 설정 ({describe_components(comps)}) 이 지금 config "
                  f"({describe_components(now)}) 와 다름 ({', '.join(diff)}) — run 의 설정을 씁니다")
    else:
        comps = check_components(now)
    modes = {k: c["mode"] for k, c in comps.items()}
    config["env_config"]["components"] = modes
    cmc = config.setdefault("model", {}).setdefault("custom_model_config", {})
    cmc["components"] = modes
    print(f"[train] components: {describe_components(comps)} (decision order: UAV id within each group)")
    return comps


def _init_weights(trainer, comps):
    """새 학습 시작 가중치: path 가 있는 learn 구성요소마다 그 모델의 그 구성요소 부분 (접두어, strict). 로컬 policy 에 싣고
    rollout 워커에 동기화."""
    model = trainer.get_policy().model
    loaded = []
    for k, c in comps.items():
        if not c.get("path_abs") or c["mode"] != "learn":
            continue
        spec = load_model(c["path_abs"], use=(k,))
        try:
            loaded += load_prefixes(model, spec.weights, PREFIXES[k], f"components.{k} path {c['path']}")
        except RuntimeError as err:
            raise SystemExit(f"[train] components.{k}: path {c['path']} 구조 불일치 — {err}")
        print(f"[train] {k}: {c['path']} 의 {k} 가중치로 시작")
    if loaded:
        trainer.workers.sync_weights()
        print(f"[train] 시작 가중치 {len(loaded)} 개 로드")


def _check_resume_meta(checkpoint, config):
    """이어서 학습할 체크포인트의 메타데이터 (run_meta.json / meta.json) 의 memory.enabled (없으면 on) 가 지금 config (env.yaml
    env_config.memory.enabled) 와 다르거나, train_seed (없으면 null — seed 를 기록하기 전 run) 가 env.yaml seed 와 다르면 SystemExit
    (조용히 덮지 않음 — 이어서 학습은 run 의 train_seed 로)."""
    from eval_common.model_loader import find_meta
    meta = find_meta(checkpoint)[0] or {}
    saved_seed, now_seed = meta.get("train_seed"), config.get("seed")
    if saved_seed != now_seed:
        raise SystemExit(f"[train] 이어서 학습 불가: run 의 train_seed {saved_seed} (null = 기록 없음), 지금 env.yaml seed {now_seed} — "
                         f"env.yaml seed 를 run 과 같게")
    saved = bool((meta.get("memory") or {}).get("enabled", True))
    now = bool((config["env_config"].get("memory") or {}).get("enabled", True))
    if saved != now:
        raise SystemExit(f"[train] 이어서 학습 불가: run 은 memory.enabled {saved}, 지금 env.yaml 은 {now} — env.yaml 을 run 과 같게")


def _run_dir_of(checkpoint):
    """체크포인트가 run_meta.json 이 있는 run (<run>/checkpoints/[best/]checkpoint_X/checkpoint-X) 의 것이면 그 run 폴더."""
    d = os.path.dirname(os.path.abspath(checkpoint))
    for _ in range(4):
        if os.path.isfile(os.path.join(d, "run_meta.json")) and os.path.isdir(os.path.join(d, "checkpoints")):
            return d
        d = os.path.dirname(d)
    return None


def reserve_model_dir(combo, info=None, root=None):
    """best_model/<조합>/model_vXX 번호를 학습 시작 때 바로 예약 — 다음 번호 폴더를 os.mkdir 로 만든다 (이미 있으면 다음 번호, 같은 조합을
    동시에 여러 개 시작해도 겹치지 않음 — mkdir 은 원자적). 폴더에 reserved.json (info: 조합 · run · train_seed · 시각) 을 남긴다
    (첫 best 저장 때 checkpoint · meta.json 이 들어간다 — best 가 없이 끝난 run 의 폴더는 체크포인트 없는 빈 버전으로 남는다).
    반환 예약한 폴더."""
    base = os.path.join(root or BEST_ROOT, combo)
    os.makedirs(base, exist_ok=True)
    nums = [int(n[7:]) for n in os.listdir(base) if n.startswith("model_v") and n[7:].isdigit()]
    v = max(nums, default=0) + 1
    while True:
        path = os.path.join(base, f"model_v{v:02d}")
        try:
            os.mkdir(path)
        except FileExistsError:
            v += 1
            continue
        with open(os.path.join(path, "reserved.json"), "w") as f:
            json.dump(dict(info or {}, reserved_at=time.strftime("%Y-%m-%d %H:%M:%S")), f, indent=2)
        return path


def _last_result(out_dir):
    """progress.csv 의 마지막 행 (Ctrl+C 시점의 지표)."""
    rows = read_progress(out_dir)
    return rows[-1] if rows else {}


def _archive_progress(out_dir, iteration):
    """이어서 학습할 때 기존 기록 (result.json / progress.csv + 예전 progress_prev.csv) 을 progress_prev.csv 하나로 합쳐 옮긴다.
    - 되돌아간 체크포인트 뒤의 iteration 기록은 잘라 곡선이 겹치지 않게 한다.
    - 새 기록은 logger 가 새 progress.csv 에 쓴다. 코드가 바뀌어 열 구성이 달라져도 (예: custom_metrics 추가)
      한 파일에 섞이지 않아 깨지지 않는다. 읽을 때는 reward_plot.read_progress 가 두 파일을 이어 붙인다."""
    rows = [r for r in read_progress(out_dir) if int(float(r["training_iteration"])) <= iteration]
    for fn in ("progress.csv", "result.json", PREV_PROGRESS):         # result.json 은 logger 가 이어 쓰므로 지운다
        if os.path.isfile(os.path.join(out_dir, fn)):
            os.remove(os.path.join(out_dir, fn))
    if rows:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(out_dir, PREV_PROGRESS), "w", newline="") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerows(rows)


class _Saver:
    """체크포인트 저장 (지우지 않고 전부 유지) + eval 기준 best 를 checkpoints/best/ 에 저장
    (best_model/<조합>/model_vXX/ 에도 복사 + meta.json)."""

    def __init__(self, trainer, out_dir, ckpt_dir, best_dir, run_meta):
        self.trainer, self.out_dir, self.ckpt_dir, self.best_dir = trainer, out_dir, ckpt_dir, best_dir
        self.run_meta = run_meta
        self.best_key = None                                  # (eval 구조율, -에피소드 길이) — 클수록 좋음
        self.last_saved_iter = trainer.iteration
        info = os.path.join(ckpt_dir, "best", "best_info.json")
        if os.path.isfile(info):                              # 이어서 학습: 기존 best 를 기준으로 (더 좋을 때만 교체)
            with open(info) as f:
                b = json.load(f)
            self.best_key = (b["eval_rescue_rate"], -b["eval_episode_len"])

    def save(self, result):
        path = self.trainer.save(self.ckpt_dir)
        self.last_saved_iter = self.trainer.iteration
        print(f"[train] checkpoint: {os.path.relpath(path, ROOT)}")

    def eval_best(self, result, cm):
        """eval 구조율 최대, 같으면 에피소드 길이가 짧은 쪽이 best. 갱신되면 checkpoints/best/ 를 이 체크포인트로 교체."""
        key = (cm["eval/rescue_rate"], -cm["eval/episode_len"])
        if self.best_key is not None and key <= self.best_key:
            return
        self.best_key = key
        best = os.path.join(self.ckpt_dir, "best")
        tmp = best + "_tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        path = self.trainer.save(tmp)                          # 새 best 를 먼저 쓴 뒤 교체 (중간에 멈춰도 best 가 비지 않게)
        shutil.rmtree(best, ignore_errors=True)
        os.rename(tmp, best)
        src = os.path.join(best, os.path.basename(os.path.dirname(path)))
        info = {"checkpoint": os.path.basename(src), "training_iteration": self.trainer.iteration,
                "timesteps_total": result.get("timesteps_total"), "best_metric": "eval/rescue_rate (tie: shorter eval/episode_len)",
                "eval_rescue_rate": cm["eval/rescue_rate"], "eval_episode_len": cm["eval/episode_len"],
                "eval_expired_rate": cm["eval/expired_rate"], "eval_explored_rate": cm["eval/explored_rate"],
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(os.path.join(best, "best_info.json"), "w") as f:
            json.dump(info, f, indent=2)
        print(f"[train] best 갱신 (iter {self.trainer.iteration}, eval rescue {cm['eval/rescue_rate']:.3f}, "
              f"len {cm['eval/episode_len']:.1f}): {os.path.relpath(src, ROOT)}")
        if self.best_dir:
            self._update_best(src, info)

    def _update_best(self, src, info):
        """best_model/<조합>/model_vXX/ 에 복사 (+ meta.json): 새 best 를 먼저 복사한 뒤 예전 best 를 지운다."""
        os.makedirs(self.best_dir, exist_ok=True)
        old = glob.glob(os.path.join(self.best_dir, "checkpoint_*"))
        dst = os.path.join(self.best_dir, os.path.basename(src))
        if os.path.abspath(dst) in map(os.path.abspath, old):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        for d in old:
            if os.path.abspath(d) != os.path.abspath(dst):
                shutil.rmtree(d, ignore_errors=True)
        for fn in ("params.json", "params.pkl", "fig_training_performance.png", "fig_rewards.png", "fig_learning.png",
                   "fig_behavior.png", "fig_undiscovered.png"):
            if os.path.isfile(os.path.join(self.out_dir, fn)):
                shutil.copy2(os.path.join(self.out_dir, fn), self.best_dir)
        with open(os.path.join(self.best_dir, "best_info.json"), "w") as f:
            json.dump(info, f, indent=2)
        meta = dict(self.run_meta, source_run=rel(self.out_dir), checkpoint=info["checkpoint"],
                    iteration=info["training_iteration"], eval_rescue_rate=info["eval_rescue_rate"])
        with open(os.path.join(self.best_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()

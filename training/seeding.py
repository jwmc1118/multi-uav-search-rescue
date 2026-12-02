"""학습 seed (env.yaml seed) — driver · RLlib · env 난수를 한 값에서 정한다 (training/train.py).

    seed_driver(seed)                  driver 프로세스의 random · numpy · torch (모델 초기 가중치는 driver 의 local worker 에서 만든다)
    RLlib config["seed"] = seed        RLlib 1.3 규칙: worker w 의 seed = seed + w (random · numpy · torch, 그 워커 첫 env 의 env.seed)
    env_seed(seed, w, v)               env 난수 (맵 · 생존자 · 시작 위치): worker w 의 env v — v = 0 은 seed + w (RLlib 이 첫 env 에
                                       env.seed(seed + w) 를 부르는 값과 같음), v >= 1 은 SeedSequence([seed, w, v]) 에서 파생
                                       (워커 · env 끼리 겹치지 않게). env_config["train_seed"] 가 있을 때만 (training/catalog.py)
    provenance()                       train_seed 와 함께 메타데이터에 남기는 실행 정보 (git commit · dirty, hostname, 버전)
seed 가 null 이면 아무것도 고정하지 않는다 (예전 동작 — 운영체제 난수). 학습 중 고정 seed 평가 (eval.n_seeds) 는 학습 seed 와 무관하게
seed 0 .. n - 1 (training/fixed_seed_eval.py).
재현 범위: 같은 seed 라도 워커 결과가 driver 에 도착하는 순서 (멀티프로세스) 와 GPU 연산 (scatter / index_put 의 atomic 덧셈) 은
비결정적일 수 있다.
"""
import os
import platform
import random
import socket


def seed_driver(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def env_seed(seed, worker_index, vector_index):
    import numpy as np
    if vector_index == 0:
        return int(seed) + int(worker_index)
    return int(np.random.SeedSequence([int(seed), int(worker_index), int(vector_index)]).generate_state(1)[0])


def provenance():
    import numpy
    import ray
    import torch
    from eval_common.io import git_info
    g = git_info()
    return {"git_commit": g["commit"], "git_branch": g["branch"], "dirty": g["dirty"], "hostname": socket.gethostname(),
            "python": platform.python_version(), "torch": torch.__version__, "ray": ray.__version__, "numpy": numpy.__version__,
            "pid": os.getpid()}

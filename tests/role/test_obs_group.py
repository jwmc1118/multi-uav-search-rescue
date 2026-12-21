"""η (미관측 비율) 정의 · 그래프 U 노드 = 현재 통신 그룹 점검 — ray 불필요.

    python -m tests.role.test_obs_group

[1] η = 1 - (그룹 지식이 관측한 free + 장애물 셀) / (N_r · N_c): 아무것도 관측하지 않으면 1, 일부 관측이면 정의대로, 전부 관측하면 0
[2] 모델 그래프의 U 노드 = 결정 UAV 의 현재 그룹 멤버만 (그룹 밖 UAV 없음), U 입력 10 차원 (κ 마지막)
"""
import torch

from tests.role.test_cbba import _model, as_torch
from tests.role.test_events_targeted import add_victim, fresh
from tests.role.test_explore import ROWS, COLS, connect, line, place, set_front, tick

LLL = {"role": "learn", "rescue": "learn", "explore": "learn"}


def check_eta():
    sim = fresh(1)
    kn = sim.knowledge
    kn.known_free[0][:] = False
    kn.known_obstacle[0][:] = False
    assert sim.uav_beliefs()["team_eta"][0] == 1.0
    kn.known_free[0][:5, :20] = True                                  # 100 셀
    kn.known_obstacle[0][10, :20] = True                              # 20 셀
    want = 1 - 120 / (ROWS * COLS)
    assert abs(float(sim.uav_beliefs()["team_eta"][0]) - want) < 1e-6
    kn.known_free[0][:] = True
    kn.known_obstacle[0][10, :20] = True
    kn.known_free[0][10, :20] = False
    assert sim.uav_beliefs()["team_eta"][0] == 0.0
    print(f"[1] eta: nothing observed 1.0, 120 / {ROWS * COLS} cells observed {want:.4f}, all observed 0.0")


def scene():
    sim = fresh(5, components=LLL)
    place(sim, [(15, 10), (15, 14), (15, 18), (15, 22), (2, 38)])
    connect(sim, [[0, 1, 2, 3], [4]])
    set_front(sim, line(25, 5, 30))
    add_victim(sim, (15, 8), deadline=100)
    tick(sim)
    return sim


def u_mask(sim):
    from models.role.net import stack_role_obs
    sim.events = [{"periodic"}] * 4 + [set()]
    sim._set_decide_order()
    ob = sim.rl_observation()
    model = _model(sim)
    model.net.debug_trace = []
    with torch.no_grad():
        model.net(stack_role_obs(as_torch(ob)), taken={"role": torch.tensor([[2, 2, 2, 2, 2]]),
                                                       "task": torch.zeros(1, 5, dtype=torch.long)})
    g = model.net.debug_trace[0]["graph"]
    return ob, g["mask"]["U"][0].numpy(), g["x"]["U"][0].numpy()


def check_graph():
    sim = scene()
    ob, mask, x = u_mask(sim)
    assert not any(k.startswith("mem_") for a in ob["agents"] for k in a), "관측에 mem_* 키"
    assert mask.tolist() == [True, True, True, True, False], mask       # 그룹 밖 UAV 4 없음
    from env.role.graph_obs import FU
    assert x.shape[-1] == FU == 11 and set(x[:4, FU - 1].tolist()) <= {0.0, 1.0}   # 마지막 열 = κ
    print(f"[2] U nodes = group members {mask.astype(int).tolist()} (out-of-group UAV 4 not in the graph), U input 11 (κ last), "
          f"no mem_* observation keys")


if __name__ == "__main__":
    check_eta()
    check_graph()
    print("test_obs_group: all ok")

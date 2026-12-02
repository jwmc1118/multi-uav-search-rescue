"""GUI CBBA 번들 경로 점검 (헤드리스) — learn_cbba_utility 를 모델 없이 (역할 = 대체 규칙) 한 에피소드 끝까지, 매 step 메인 맵을 그려 확인.

    python -m tests.role.gui_bundle_check [seed]        # results/gui_check/cbba_bundle.png

[1] rescue cbba 로 바꾸면 번들 경로 (L) 가 켜진 상태로 시작
[2] 매 step: RESCUE UAV 마다 그린 경로 구간 수 = 번들 길이 (UAV -> 번들[0] -> ... -> 번들[마지막]), 번들 첫 항목 = 지금 목표,
    UAV 카드 글 = 번들 목록 — 번들 길이 2 이상인 step 이 있어야 함
[3] 번들 길이가 가장 긴 step 의 화면을 저장 (실선 = 실행 중인 구간, 점선 = 예약 구간, 생존자 옆 방문 순서 번호)
"""
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame

from env.core.modes import Mode
from env.role.simulation import RoleSimulation
from gui.grid_map import GridMap
from training.config_loader import GUI_FILES, load_config

OUT = "results/gui_check"


def frame(gm):
    gm.draw_grid(); gm.draw_info_panel(); gm.draw_obs_panel(); gm.draw_bottom_panel()


def main(seed=0):
    cfg = load_config(GUI_FILES)["env_config"]
    sim = RoleSimulation(cfg)
    gm = GridMap(sim, cell_size=14)
    gm.set_free("learn_cbba_utility")
    assert gm.show_links, "rescue cbba 조합은 번들 경로가 켜진 상태로 시작"
    sim.keep_map = False                                              # seed 로 맵 · 생존자 새로 (GUI 는 기본으로 맵 유지)
    sim.random_state = np.random.RandomState(seed)
    sim.reset()
    sim.keep_map = True
    best, n_multi, n_check, done = None, 0, 0, False
    while not done:
        gm.step_once()
        done = gm.sim.time >= cfg["max_episode_len"] or not any(t.active for t in sim.targets)
        frame(gm)
        for i, a in enumerate(sim.agents):
            if a.mode is not Mode.RESCUE or a.assigned_target is None:
                continue
            b = sim.bundle[i]
            assert b and b[0] == a.assigned_target, (sim.time, i, b, a.assigned_target)
            assert gm.link_segments.get(i) == len(b), (sim.time, i, gm.link_segments, b)
            n_check += 1
            if len(b) >= 2:
                n_multi += 1
                if best is None or len(b) > best[0]:
                    best = (len(b), sim.time, i, list(b))
                    os.makedirs(OUT, exist_ok=True)
                    pygame.image.save(gm.screen, os.path.join(OUT, "cbba_bundle.png"))
        if gm.status.startswith("episode done"):
            break
    assert n_multi > 0, "번들 길이 2 이상인 step 없음"
    path = os.path.abspath(os.path.join(OUT, "cbba_bundle.png"))
    print(f"[1] learn_cbba_utility (no model) -> bundle paths on at start")
    print(f"[2] t={sim.time}: segments == bundle length for {n_check} RESCUE UAV-steps ({n_multi} with bundle length >= 2)")
    print(f"[3] longest bundle {best[0]} (t={best[1]}, R{best[2]}, {['T%d' % j for j in best[3]]}) -> {path}")
    pygame.quit()
    print("gui_bundle_check: all ok")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)

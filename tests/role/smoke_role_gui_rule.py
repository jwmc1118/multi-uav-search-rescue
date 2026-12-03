"""GUI Model 창의 구성요소 선택 (헤드리스) — 허용 조합 (COMBOS) 만: Role cbba / llf 면 Rescue 버튼이 음영 (값 = Role), Explore 는
rescue 모드로 정해짐 (나머지 음영), learn 이 없는 조합은 모델 목록 없이 "run <조합> (no model)" 하나 (Memory 음영), 그 조합으로 실행
(CBBA 번들 경로 켜짐 · 상단 조합 표시 새 이름).

    python -m tests.role.smoke_role_gui_rule          # results/gui_check/rule_role_model_window.png, rule_role_cbba_utility.png
"""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from env.role.simulation import RoleSimulation
from gui.grid_map import GridMap
from training.config_loader import load_config


def _buttons(gm):
    gm.draw_overlay()
    out = {}
    for b, (what, val) in gm.overlay_btns:
        out.setdefault(what, {})[val] = (b.enabled, b.on, b.rect.center)
    return out


def _click(gm, center):
    gm._pick_overlay(center)


def main(steps=30):
    cfg = load_config()["env_config"]
    cfg["seed"] = 1
    cfg["global_downsample"] = 1
    gm = GridMap(RoleSimulation(cfg), cell_size=22)
    gm.open_overlay("model")
    gm.sel.update(source="saved")
    gm._fill_model_items()
    b = _buttons(gm)
    assert set(b) >= {"memory", "source", "role", "rescue", "explore"}, b.keys()
    rows = [w for w, _ in ((w, v) for _, (w, v) in gm.overlay_btns)]
    assert rows.index("role") < rows.index("rescue") < rows.index("explore") and rows.index("memory") < rows.index("role"), rows
    assert all(en for en, _, _ in b["rescue"].values()), "role learn 인데 Rescue 가 음영"
    _click(gm, b["role"]["cbba"][2])                          # Role = cbba 클릭
    b = _buttons(gm)
    assert gm.sel["role"] == "cbba" and gm.sel["rescue"] == "cbba", gm.sel
    assert not any(en for en, _, _ in b["rescue"].values()), "Role cbba 인데 Rescue 를 고를 수 있음"
    assert b["rescue"]["cbba"][1] and not b["rescue"]["learn"][1], "Rescue 표시 값 != Role"
    _click(gm, b["rescue"]["learn"][2])                       # 음영 버튼 클릭 -> 무시
    assert gm.sel["rescue"] == "cbba", gm.sel
    assert [v for v, (en, _, _) in b["explore"].items() if en] == ["utility"] and b["explore"]["utility"][1], b["explore"]
    _click(gm, b["explore"]["learn"][2])                      # 허용 조합 밖 (cbba_learn) -> 음영, 무시
    b = _buttons(gm)
    assert gm._sel_modes() == {"role": "cbba", "rescue": "cbba", "explore": "utility"}, gm._sel_modes()
    assert not any(en for en, _, _ in b["memory"].values()), "모델 없는 조합인데 Memory 를 고를 수 있음"
    names = [n for n, _ in gm.overlay_items]
    assert len(names) == 1 and "run cbba_utility (no model" in names[0], names
    pygame.image.save(gm.screen, _save("rule_role_model_window.png"))
    print(f"[1] Role cbba: Rescue buttons disabled (shown = cbba), click on disabled ignored; Explore fixed to utility "
          f"(learn / minpos disabled) -> list {names}, Memory disabled")
    _click(gm, _buttons(gm)["role"]["learn"][2])
    b = _buttons(gm)
    assert all(en for en, _, _ in b["rescue"].values()) and gm.sel["role"] == "learn"
    for resc, exp in (("llf", "minpos"), ("cbba", "utility"), ("learn", "learn")):
        _click(gm, _buttons(gm)["rescue"][resc][2])
        b = _buttons(gm)
        assert [v for v, (en, _, _) in b["explore"].items() if en] == [exp] and b["explore"][exp][1], (resc, b["explore"])
        assert all(en for en, _, _ in b["memory"].values())
    print("[2] Role learn -> Rescue enabled; Rescue llf / cbba / learn -> Explore only minpos / utility / learn (others disabled)")

    gm.overlay = None
    gm.set_free("cbba_utility")
    assert gm.sim.components == {"role": "cbba", "rescue": "cbba", "explore": "utility"} and gm.show_links
    from env.core.modes import Mode
    n_check = n_multi = 0
    for _ in range(steps * 10):                                 # 번들 경로 = learn_cbba 와 같게 (UAV -> 번들 순서, 구간 수 = 번들 길이)
        gm.step_once()
        gm.draw_grid(); gm.draw_info_panel(); gm.draw_obs_panel(); gm.draw_bottom_panel()
        for i, a in enumerate(gm.sim.agents):
            if a.mode is Mode.RESCUE and a.assigned_target is not None:
                bd = gm.sim.bundle[i]
                assert bd and bd[0] == a.assigned_target and gm.link_segments.get(i) == len(bd), (gm.sim.time, i, bd)
                n_check += 1
                n_multi += int(len(bd) >= 2)
        if n_multi and gm.sim.time >= steps:
            break
    assert n_check > 0 and n_multi > 0, (n_check, n_multi)
    segs = f"checked {n_check} RESCUE UAV-steps (bundle >= 2: {n_multi})"
    out = _save("rule_role_cbba_utility.png")
    pygame.image.save(gm.screen, out)
    assert gm.sim_combo() == "cbba_utility" and gm.policy_text().startswith("cbba_utility (no model)"), gm.policy_text()
    print(f"[4] run cbba_utility (no model): t={gm.sim.time}, combo shown {gm.sim_combo()!r}, policy {gm.policy_text()!r}, "
          f"bundle links on, drawn segments = bundle length ({segs}), bundles {[list(x) for x in gm.sim.bundle]}  -> {out}")
    print("smoke_role_gui_rule: all ok")


def _save(name):
    os.makedirs("results/gui_check", exist_ok=True)
    return os.path.join("results/gui_check", name)


if __name__ == "__main__":
    main()

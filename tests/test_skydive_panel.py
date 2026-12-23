"""Button panel: only clicks on buttons move the robot, with the same meaning as the keys."""

import numpy as np
import pytest

from pyrualean.robots import get_adapter
from pyrualean.skydive import SkydiveRuntime
from pyrualean.skydive.hud_canvas import BUTTONS, PANEL_TOP, SIZE, PanelCanvas

CAMERAS = ("cam_head", "cam_right_wrist")


class _Pipe:
    def event(self, _):
        pass


@pytest.fixture
def runtime(station_backend, monkeypatch):
    monkeypatch.setattr("pyrualean.skydive.runtime.send_feedback", lambda pipe, wire: None)
    return SkydiveRuntime(get_adapter("libero_xpl").robot_cls(station_backend("libero_xpl")), control="gui")


def _send(runtime, **command):
    return runtime.dispatch(dict(command_id="t", command=command), _Pipe())


def _centre(button):
    x, y, w, h = button.rect
    return x + w // 2, y + h // 2


def test_buttons_are_inside_the_panel_and_do_not_overlap():
    cover = np.zeros((SIZE[1], SIZE[0]), dtype=int)
    for button in BUTTONS:
        x, y, w, h = button.rect
        assert 0 <= x and x + w <= SIZE[0] and PANEL_TOP <= y and y + h <= SIZE[1]
        cover[y : y + h, x : x + w] += 1
    assert cover.max() == 1 and len({b.key for b in BUTTONS}) == len({b.name for b in BUTTONS}) == len(BUTTONS)


def test_cameras_keep_their_native_pixels_above_the_panel():
    images = {cam: np.full((480, 640, 3), i * 90 + 40, dtype=np.uint8) for i, cam in enumerate(CAMERAS)}
    hud = PanelCanvas(CAMERAS)
    frame = np.asarray(hud.render(images))
    assert np.array_equal(frame[:PANEL_TOP, :640], images["cam_head"])
    assert np.array_equal(frame[:PANEL_TOP, 640:], images["cam_right_wrist"])


@pytest.mark.parametrize("button", BUTTONS, ids=lambda b: b.name)
def test_every_button_does_what_its_key_does(runtime, station_backend, button):
    x, y = _centre(button)
    clicked = runtime._decode(dict(type="computer.click", x=x, y=y))
    keys = SkydiveRuntime(get_adapter("libero_xpl").robot_cls(station_backend("libero_xpl")), control="keys")
    assert clicked == keys._decode(dict(type="computer.press", key=button.key)) and clicked[0] is not None


def test_a_click_reports_its_button_and_moves_the_arm(runtime):
    runtime.tools["move_to"] = lambda **kwargs: {"reached": False, "blocked": True, "xyz": kwargs["xyz"]}
    x, y = _centre(next(b for b in BUTTONS if b.name == "LOWER 10"))
    _send(runtime, type="computer.move", x=x, y=y)
    reply = _send(runtime, type="computer.click")
    assert reply["button"] == "LOWER 10" and reply["button_result"] == reply["status"] == "BLOCKED"
    assert runtime.hud.note == "BLOCKED"


@pytest.mark.parametrize(
    "command",
    [
        dict(type="computer.click", x=300, y=200),
        dict(type="computer.press", key="d"),
        dict(type="computer.text", text="robo.move_to([0, 0, 1])"),
        dict(type="computer.text", text='robo.locate("bowl")'),
    ],
)
def test_everything_else_is_rejected(runtime, command):
    reply = _send(runtime, **command)
    assert reply["status"] == "ERROR" and "panel" in reply["error"] and not runtime.calls


def test_prompt_describes_the_panel(runtime):
    text = runtime.instruction("close the drawer", max_turns=200)
    assert "BUTTON PANEL" in text and "cam_head=(0, 0, 640, 480)" in text and "robo.move_to(" not in text

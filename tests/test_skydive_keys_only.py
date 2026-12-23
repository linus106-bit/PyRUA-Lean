"""Keys-only control: coordinates and perception calls never reach the robot."""

import json

import pytest

from pyrualean.robots import get_adapter
from pyrualean.skydive import SkydiveRuntime


class _Pipe:
    def event(self, _):
        pass


@pytest.fixture
def runtime(station_backend, monkeypatch):
    monkeypatch.setattr("pyrualean.skydive.runtime.send_feedback", lambda pipe, wire: json.dumps(wire))
    return SkydiveRuntime(get_adapter("libero_xpl").robot_cls(station_backend("libero_xpl")), control="keys")


def _send(runtime, **command):
    return runtime.dispatch(dict(command_id="t", command=command), _Pipe())


@pytest.mark.parametrize(
    "command",
    [
        dict(type="computer.click", x=100, y=100),
        dict(type="computer.text", text="robo.move_to([0, 0, 1])"),
        dict(type="computer.text", text='robo.locate("bowl")'),
        dict(type="computer.text", text="robo.set_gripper('right', 1)"),
        dict(type="computer.text", text="robo.state()"),
    ],
)
def test_coordinates_and_text_primitives_are_rejected(runtime, command):
    before = runtime.state["step"]
    reply = _send(runtime, **command)
    assert reply["status"] == "ERROR" and "computer.press" in reply["error"] and not reply["results"]
    assert runtime.state["step"] == before and not runtime.calls


@pytest.mark.parametrize(
    "key, size", [("4", 0.10), ("6", 0.10), ("8", 0.10), ("2", 0.10), ("9", 0.10), ("3", 0.10),
                  ("left", 0.02), ("down", 0.02), ("pageup", 0.01)],
)  # fmt: skip
def test_big_and_small_steps(runtime, key, size):
    seen = {}

    def move_to(**kwargs):
        seen.update(kwargs)
        return {"reached": True}

    runtime.tools["move_to"] = move_to
    start = list(runtime.state["right"]["tcp_pos"])
    reply = _send(runtime, type="computer.press", character=key)
    assert reply["status"] == "SUCCESS" and seen["gripper"] == 0
    moved = sum((a - b) ** 2 for a, b in zip(seen["xyz"], start, strict=True)) ** 0.5
    assert moved == pytest.approx(size, abs=1e-6)


def test_gripper_task_and_finish_still_work(runtime):
    assert _send(runtime, type="computer.press", key="e")["results"][0]["method"] == "set_gripper"
    assert _send(runtime, type="computer.text", text="task()")["status"] == "SUCCESS"
    assert _send(runtime, type="computer.text", text="finish(status='stuck', summary='x')")["status"] == "SUCCESS"
    assert runtime.finish["status"] == "stuck"


def test_prompt_does_not_document_disabled_calls(runtime):
    text = runtime.instruction("close the drawer", max_turns=200)
    assert "KEYS ONLY" in text and "Budget: 200" in text and text.endswith("Task: close the drawer")
    assert "robo.move_to(" not in text and "measure surface XYZ" not in text


def test_big_steps_exist_only_in_keys_only_mode(station_backend):
    full = SkydiveRuntime(get_adapter("libero_xpl").robot_cls(station_backend("libero_xpl")))
    assert "4" not in full.jog_keys and full.text_tools is full.tools

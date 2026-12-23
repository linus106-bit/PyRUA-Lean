"""An open stroke lasts until the fingers have parted, also when they squeeze something first."""

import numpy as np
import pytest

from pyrualean.hosts import libero_dojo_tools as tools
from pyrualean.skydive.runtime import _result

#: Openings measured on LIBERO after each OPEN action (libero_10 task 0).
FROM_A_HELD_CAN = [0.724, 0.726, 0.728, 0.731, 0.752, 0.804, 0.879, 0.932, 0.961, 0.978, 0.987, 0.992, 0.995, 0.997]
FROM_AN_EMPTY_CLOSE = [0.005, 0.021, 0.071, 0.145, 0.233, 0.328, 0.428, 0.530, 0.633, 0.737, 0.842, 0.911, 0.950,
                       0.971, 0.984, 0.990, 0.994]  # fmt: skip


class _Scene:
    def __init__(self, openings):
        self.openings, self.steps = openings, 0

    def opening(self):
        return self.openings[min(self.steps, len(self.openings) - 1)]

    def over(self):
        return False

    def tcp_pose(self):
        return np.eye(4)

    def status(self):
        return {"step": self.steps, "step_limit": 520}


@pytest.fixture
def stroke(monkeypatch):
    def servo(session, carrots, grip, **_):
        session.scene.steps += 1
        return 1, "limit"

    monkeypatch.setattr(tools, "servo", servo)
    return lambda openings, gripper=-1, **kw: tools.grip(tools.Session(_Scene(openings)), "right", gripper, **kw)


def test_open_outlasts_the_squeeze_on_a_held_object(stroke):
    result = stroke(FROM_A_HELD_CAN)
    assert result["opening"] > 0.95 and 2 < result["steps_used"] < tools.GRIP_MAX_ACTIONS


def test_open_from_an_empty_close_is_unchanged(stroke):
    assert stroke(FROM_AN_EMPTY_CLOSE)["opening"] > 0.95


def test_open_when_already_open_stays_short(stroke):
    assert stroke([1.0])["steps_used"] == 2


def test_open_that_cannot_part_ends_at_the_cap(stroke):
    result = stroke([0.72])
    assert result["steps_used"] == tools.GRIP_MAX_ACTIONS and result["opening"] == 0.72


def test_close_still_stops_on_the_object(stroke):
    result = stroke([1.0, 0.9, 0.8, 0.73, 0.728, 0.728], 1)
    assert result["holding"] and result["steps_used"] == 4


def test_a_partial_open_stops_at_its_opening(stroke):
    result = stroke([0.0, 0.02, 0.07, 0.15, 0.24, 0.34, 0.43, 0.48, 0.50, 0.50], opening=0.5)
    assert result["opening"] == 0.5 and result["steps_used"] == 9


def test_skydive_is_told_when_the_fingers_did_not_open():
    shut, wide = {"commanded": "open", "opening": 0.72}, {"commanded": "open", "opening": 0.99}
    full = {"arm": "right", "gripper": -1}
    assert _result("set_gripper", shut, full)[0] == "BLOCKED"
    assert _result("set_gripper", wide, full)[0] == "SUCCESS"
    assert _result("set_gripper", {"commanded": "open", "opening": 0.5}, {**full, "opening": 0.5})[0] == "SUCCESS"
    assert _result("set_gripper", {**shut, "truncated": True}, full)[0] == "TRUNCATED"

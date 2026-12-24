# Copyright 2026 PyRUA-Lean Contributors. Licensed under the Apache License, Version 2.0.
"""The turn-based model links and the talking kitchen, with scripted answers (no model, no simulator)."""

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/skydive"


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))


@pytest.fixture
def codex(tmp_path, monkeypatch):
    """A stand-in for the Codex CLI; returns a function that sets what it does."""
    exe = tmp_path / "bin/codex"
    exe.parent.mkdir()

    def install(body):
        exe.write_text(f"#!{sys.executable}\nimport sys, time\nout = sys.argv[sys.argv.index('-o') + 1]\n{body}\n")
        exe.chmod(0o755)

    monkeypatch.setenv("PATH", str(exe.parent), prepend=":")
    return install


def test_ask_codex_returns_the_answer_and_reports_errors(scripts, codex):
    from step_model import ask_codex

    codex("open(out, 'w').write('{\"prompt\": \"%s\"}' % sys.stdin.read())")
    image = Image.new("RGB", (4, 4))
    assert ask_codex("hello", [image], {}, model="m", effort="low") == {"prompt": "hello"}
    codex("sys.exit('no login')")
    with pytest.raises(RuntimeError, match="no login"):
        ask_codex("hello", [], {}, model="m", effort="low")


def test_a_new_message_cancels_the_call(scripts, codex):
    from step_model import ask_codex

    codex("time.sleep(30)")
    stop, started = threading.Event(), time.monotonic()
    threading.Timer(0.3, stop.set).start()
    assert ask_codex("hello", [], {}, model="m", effort="low", stop=stop) is None
    assert time.monotonic() - started < 5


def test_step_model_moves_clicks_and_remembers_the_result(scripts, tmp_path):
    from step_model import StepModel

    prompts, buttons = [], iter(["OPEN", "FINISH"])

    def ask(prompt, images, schema, *, model, effort):
        prompts.append((prompt, len(images)))
        return {"seen": "s", "reason": "r", "button": next(buttons)}

    state = {"status": "", "detail": "", "steps": 0, "limit": 520}
    page = SimpleNamespace(centre=lambda name: (100, 200))
    screen = SimpleNamespace(image=Image.new("RGB", (8, 8)))
    link = StepModel(page, screen, state, "task", tmp_path, model="m", effort="low", buttons=["OPEN", "FINISH"], ask=ask)
    with link:
        move, click = link.read(), link.read()
        assert move["command"] == {"type": "computer.move", "x": {"absolute": 100}, "y": {"absolute": 200}}
        assert click["command"] == {"type": "computer.click"}
        state.update(status="BLOCKED", steps=9)
        link.append("a reminder that is not JSON")
        assert not link.answered.is_set()
        link.append(json.dumps({"command_id": click["command_id"]}))
        link.read()
    assert "1. OPEN -> BLOCKED | r" in prompts[1][0] and "9 of 520" in prompts[1][0]
    assert [n for _, n in prompts] == [1, 2]


def test_harness_model_sends_primitives_and_clicks(scripts, tmp_path):
    from harness_model import ModelPipe

    prompts, answers = [], iter([("text", "robo.home()", 0, 0), ("click", "", 30, 40)])

    def ask(prompt, images, schema, *, model, effort):
        prompts.append((prompt, images[-1].size))
        action, text, x, y = next(answers)
        return {"seen": "s", "reason": "r", "action": action, "text": text, "x": x, "y": y}

    config = tmp_path / "session.json"
    config.write_text(json.dumps({"context": "REFERENCE"}))
    pipe = ModelPipe("freefall", session_config=config)
    pipe.ask = ask
    pipe.frame(bytes([128]) * (1280 * 720 * 3 // 2), b"I420")
    assert pipe.read()["command"] == {"type": "computer.text", "text": "robo.home()"}
    pipe.feedback({"results": [{"status": "SUCCESS"}], "state": {"z": 1, "error": None}})
    assert pipe.read()["command"] == {"type": "computer.click", "x": {"absolute": 30}, "y": {"absolute": 40}}
    assert prompts[0][0].startswith("REFERENCE") and prompts[0][1] == (1280, 720)
    assert '1. robo.home() | r -> {"results": [{"status": "SUCCESS"}]}' in prompts[1][0]


TALK = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import talk_kitchen as K, talk_live as L
K.out, K.started = Path(sys.argv[2]), 0.0
K.say("first")
assert not K.stop.is_set()
K.moving.set()
K.say("second")
assert K.stop.is_set() and [m["text"] for m in K.unread] == ["first", "second"]
assert K.lines().splitlines() == ['PERSON: "first"', 'PERSON: "second"']
sent = []
live = object.__new__(L.Live)
live.link = type("Link", (), {"event": lambda self, e: sent.append(e), "append": lambda self, t: sent.append(json.loads(t))})()
live.answer({"command_id": "c1"}, "SUCCESS")
assert sent[0]["succeeded"] and sent[1]["job"] == ["first", "second"]
L.CONTEXT.format(ix=0, ix2=1, iy=0, iy2=1, base=[0], heading=90, tcp=[0], history="")
assert K.under(100, 100) == ("view", 100, 100) and K.under(1012, 8) == ("wrist", 0, 0) and K.under(1271, 267)[0] == "wrist"
north = [0, 0, 0.5**0.5, 0.5**0.5]  # facing +y
at = lambda x, y, q=north: {"base_pos": [x, y, 0.7], "base_quat": q}
went = lambda name, kw, end: K.driven(name, kw, at(0, 0), end)[1]
assert abs(K.heading(north) - 90) < 1e-6
assert not went("move_base", {"forward": 1.0}, at(0, 0.3)) and went("move_base", {"forward": 1.0}, at(0, 0.01))
assert not went("move_base", {"lateral": 1.0}, at(-0.3, 0)) and went("move_base", {"lateral": 1.0}, at(0.3, 0))
assert went("move_base", {"turn": 1.0}, at(0, 0)) and not went("move_base", {"turn": 1.0}, at(0, 0, [0, 0, 0.9, 0.436]))
assert not went("move_base", {}, at(0, 0))
assert not went("navigate_to", {"xy": [1, 1]}, at(1, 0.99)) and went("navigate_to", {"xy": [1, 1]}, at(1, 0.5))
"""


def test_a_message_stops_the_arm_and_results_repeat_the_job(tmp_path):
    """In a subprocess: talk_kitchen selects the EGL renderer on import."""
    done = subprocess.run(
        [sys.executable, "-c", TALK, str(SCRIPTS), str(tmp_path)], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr

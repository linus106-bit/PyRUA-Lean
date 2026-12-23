# Copyright 2026 PyRUA-Lean Contributors. Licensed under the Apache License, Version 2.0.
"""Run ``pyrualean play --runtime skydive`` with a turn-based model in Skydive's place.

The host, the primitives, SAM3 and the 1280x720 screen are the ones Skydive gets; the model answers with one
computer.text primitive or one computer.click per call (step_model.ask_codex), and keeps no video between calls.
Needs what a Skydive run needs (docs/skydive/RECIPE.md) except Freefall, plus a signed-in Codex CLI.
usage: python scripts/skydive/harness_model.py --model NAME [--effort LEVEL] [--prompt FILE] -- <pyrualean arguments>
       --prompt: use this saved prompt.txt instead of the one built for the episode
"""

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from importlib.metadata import entry_points
from pathlib import Path

import numpy as np
from PIL import Image
from step_model import ask_codex

from pyrualean.skydive import runtime as R

SCHEMA = {
    "type": "object",
    "properties": {
        "seen": {"type": "string"},
        "reason": {"type": "string"},
        "action": {"type": "string", "enum": ["text", "click"]},
        "text": {"type": "string"},
        "x": {"type": "integer"},
        "y": {"type": "integer"},
    },
    "required": ["seen", "reason", "action", "text", "x", "y"],
    "additionalProperties": False,
}
TURN = """{reference}

# How you are connected
You are called once per command and get still pictures of the screen instead of live video. The robot stands still while you think. \
Answer with exactly one command:
- action "text": put one primitive in "text", for example robo.locate("the red mug"); set x and y to 0.
- action "click": the pixel (x, y) of the 1280x720 screen to measure in 3D; leave "text" empty.
There is no keyboard. Do not run shell commands or read files; answer only from the pictures and the text here.
"seen": one short sentence about the scene. "reason": one short sentence in Korean: why this command.

# Commands so far (command | your reason -> result)
{history}
{notice}
Commands used: {used}. Current state: {state}
Attached: {pictures}."""


def _without_keys(text):
    """The model has no keyboard: drop the key shortcuts from the runtime's controls section."""
    text = re.sub(r" computer\.press: .*", "", text)
    return re.sub(r"(?m)^Use computer\.text move_to for long moves\..*\n", "", text)


def _short(value):
    """Drop empty fields so that the history stays readable."""
    if isinstance(value, dict):
        return {k: _short(v) for k, v in value.items() if v is not None}
    return value


class ModelPipe:
    """Same interface as SimPipe."""

    loopback = False
    model, effort, prompt, ask = None, "medium", None, staticmethod(ask_codex)

    def __init__(self, binary, *, loopback=False, timeout=None, stderr_log=None, session_config=None):
        self.out = Path(session_config).parent
        built = json.loads(Path(session_config).read_text(encoding="utf-8"))["context"]
        self.reference = self.prompt or _without_keys(built)
        self.cond, self.closed = threading.Condition(), False
        self.latest, self.arrived, self.quiet_since = None, 0, 0.0
        self.history, self.pending, self.state, self.notice = [], False, None, ""
        self.before, self.n = None, 0
        (self.out / "screens").mkdir(exist_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        with self.cond:
            self.closed = True
            self.cond.notify_all()

    def frame(self, data, kind):
        with self.cond:
            if data != self.latest:
                self.latest, self.quiet_since = data, time.monotonic()
            self.arrived += 1
            self.cond.notify_all()

    def event(self, event):
        pass

    def append(self, text):
        if "the episode is over" in text or "budget exhausted" in text:
            with self.cond:
                self.notice = f"NOTICE: {text}\n"

    def feedback(self, wire):
        with self.cond:
            self.state = wire.get("state")
            kept = {k: v for k, v in wire.items() if k in ("results", "status", "error", "xyz_m", "episode_finished")}
            self.history[-1]["result"] = json.dumps(_short(kept), ensure_ascii=False)
            self.pending, self.answered = False, time.monotonic()
            self.cond.notify_all()

    def _screen(self):
        """The picture after the last command: wait until the stream has stood still for a moment."""
        with self.cond:
            self.cond.wait_for(lambda: self.closed or not self.pending)
            start = time.monotonic()
            while not self.closed:
                now = time.monotonic()
                if self.latest and now - max(self.quiet_since, start) > 0.5:
                    break
                self.cond.wait(0.1)
            if self.closed:
                raise EOFError
            data = np.frombuffer(self.latest, np.uint8).astype(np.float32)
        y = data[: 1280 * 720].reshape(720, 1280) - 16
        u, v = (p.reshape(360, 640).repeat(2, 0).repeat(2, 1) - 128 for p in np.split(data[1280 * 720 :], 2))
        rgb = np.stack([1.164 * y + 1.596 * v, 1.164 * y - 0.392 * u - 0.813 * v, 1.164 * y + 2.017 * u], -1)
        return Image.fromarray(rgb.clip(0, 255).astype(np.uint8))

    def read(self):
        now = self._screen()
        history = "\n".join(f"{i}. {h['command']} | {h['reason']} -> {h['result']}" for i, h in enumerate(self.history, 1))
        prompt = TURN.format(
            reference=self.reference, history=history or "none", notice=self.notice, used=self.n,
            state=json.dumps(_short(self.state), ensure_ascii=False) if self.state else "as in the task card",
            pictures="the screen BEFORE your last command, then the screen NOW" if self.before else "the screen NOW",
        )  # fmt: skip
        images = [im for im in (self.before, now) if im is not None]
        for attempt in range(3):
            started = time.monotonic()
            try:
                answer = self.ask(prompt, images, SCHEMA, model=self.model, effort=self.effort)
                break
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                print(f"model call failed ({attempt + 1}/3): {type(exc).__name__}: {exc}", flush=True)
                if attempt == 2 or self.closed:
                    raise RuntimeError(str(exc)) from exc
        self.n += 1
        if answer["action"] == "click":
            command = {"type": "computer.click", "x": {"absolute": answer["x"]}, "y": {"absolute": answer["y"]}}
            shown = f"click({answer['x']}, {answer['y']})"
        else:
            command = {"type": "computer.text", "text": answer["text"]}
            shown = answer["text"]
        now.save(self.out / "screens" / f"{self.n:03d}.jpg", quality=90)
        record = {"n": self.n, "command_id": f"m{self.n}", "seconds": round(time.monotonic() - started, 1), **answer}
        with (self.out / "decisions.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(record, ensure_ascii=False), file=f)
        print(f"{self.n:3} {record['seconds']:5}s {shown} | {answer['reason']}", flush=True)
        with self.cond:
            self.history.append({"command": shown, "reason": answer["reason"], "result": ""})
            self.pending, self.before = True, now
        return {"kind": "action", "command_id": f"m{self.n}", "command": command, "frame": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--prompt", type=Path)
    args, rest = parser.parse_known_args()
    ModelPipe.model, ModelPipe.effort = args.model, args.effort
    if args.prompt:
        ModelPipe.prompt = args.prompt.read_text(encoding="utf-8")
    R.SimPipe, R.send_feedback = ModelPipe, lambda pipe, wire: pipe.feedback(wire)
    R._fit_session_context = lambda prompt: prompt  # the model reads the whole reference in every call
    sys.argv = ["pyrualean", *(a for a in rest if a != "--")]
    next(e for e in entry_points(group="console_scripts") if e.name == "pyrualean").load()()


if __name__ == "__main__":
    main()

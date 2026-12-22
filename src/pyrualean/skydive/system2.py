# Copyright 2026 PyRUA-Lean Contributors. Licensed under the Apache License, Version 2.0.
# Added in the linus106-bit fork (2026-12); not part of the upstream project.
"""Slow reviewer (System 2) for the Skydive runtime.

Called when the fast agent wants to finish, or after repeated failed motions. It only sees
camera images and the command log, never the simulator's success signal. Enabled with
PYRUA_SYSTEM2=codex; without it no review runs.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image

_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["verdict", "confidence", "subgoals", "diagnosis", "next_steps"],
    "properties": {
        "verdict": {"type": "string", "enum": ["success", "failure"]},
        "confidence": {"type": "number"},
        "subgoals": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["subgoal", "satisfied", "evidence"],
                "properties": {
                    "subgoal": {"type": "string"},
                    "satisfied": {"type": "boolean"},
                    "evidence": {"type": "string"},
                },
            },
        },
        "diagnosis": {"type": "string"},
        "next_steps": {"type": "array", "items": {"type": "string"}},
    },
}

_FAILED = ("BLOCKED", "EMPTY", "MISSED", "ERROR")
_MOTION = ("move_to", "jog", "set_gripper")


def _r(xyz):
    return [round(x, 3) for x in (xyz or [])]


def describe(method, value):
    """One-line outcome of a primitive, without any benchmark verdict."""
    if not isinstance(value, dict):
        return ""
    if method in ("move_to", "jog"):
        s = "reached" if value.get("reached") else ("blocked" if value.get("blocked") else "not reached")
        d = value.get("dist_to_target_m")
        if isinstance(d, (int, float)):
            s += f", {100 * d:.1f} cm from target"
        if value.get("final_xyz"):
            s += f", now at {_r(value['final_xyz'])} yaw {value.get('yaw')}"
        return s
    if method == "set_gripper":
        w = value.get("width_m")
        s = f"{value.get('commanded')}, holding={value.get('holding')}"
        return s + (f", width {100 * w:.1f} cm" if isinstance(w, (int, float)) else "")
    if method == "locate":
        if not value.get("found"):
            return "not found"
        return f"found score={value.get('score') or 0:.2f} at {_r(value.get('center_xyz'))}"
    if method == "back_project":
        return f"point {_r(value.get('xyz'))}"
    return ""


class System2:
    """Review the scene with a frontier model through the Codex CLI."""

    def __init__(self, task, controls, out_dir, *, start_head):
        self.task, self.controls = task, controls
        self.dir = Path(out_dir) / "system2"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.schema = self.dir / "schema.json"
        self.schema.write_text(json.dumps(_SCHEMA), encoding="utf-8")
        self.start = self.dir / "start_head.png"
        Image.fromarray(start_head).save(self.start)
        self.model = os.environ.get("PYRUA_SYSTEM2_MODEL", "gpt-6.3-astra")
        self.effort = os.environ.get("PYRUA_SYSTEM2_EFFORT", "high")
        self.max_reviews = int(os.environ.get("PYRUA_SYSTEM2_MAX_REVIEWS", "8"))
        self.stuck_after = int(os.environ.get("PYRUA_SYSTEM2_STUCK_AFTER", "3"))
        self.log, self.recent, self.reviews = [], [], []

    def note(self, command, method, status, value):
        kind = command.get("type", "")
        if method is None or method == "finish":
            return
        if kind == "computer.click":
            text = f"click ({command.get('x')},{command.get('y')}) on screen (measure 3D point)"
        elif kind == "computer.press":
            text = f"key press '{command.get('key') or command.get('character')}' ({method})"
        else:
            text = str(command.get("text") or "").strip()[:200]
        self.log.append(f"{len(self.log) + 1}. {text} -> {status} {describe(method, value)}".rstrip())
        if method in _MOTION:
            self.recent = [*self.recent, status in _FAILED][-6:]

    @property
    def available(self):
        return len(self.reviews) < self.max_reviews

    @property
    def stuck(self):
        return self.available and sum(self.recent) >= self.stuck_after

    def _prompt(self, trigger, budget):
        why = {
            "finish": "The fast agent believes it is done or cannot continue and asked to stop. Its own report is hidden.",
            "stuck": "The fast agent has failed several motions in a row and needs a better plan.",
        }[trigger]
        past = "\n".join(
            f"- review {r['index']} ({r['trigger']}): {r['verdict']}; next_steps given: {r['next_steps']}"
            for r in self.reviews
            if not r.get("error")
        )
        return f"""You are System 2: the slow reviewer and planner for a robot arm in a LIBERO tabletop simulation.
A fast low-level agent drives the robot. {why}

TASK INSTRUCTION: "{self.task}"

Attached images:
1) head camera at the START of the episode
2) head camera NOW
3) wrist camera NOW
4) the 1280x720 screen the fast agent sees NOW (its click coordinates refer to this image)

First judge whether the task instruction is fully satisfied NOW:
- judge every subgoal in the instruction; use the images first, the log only as support
  (a command that reported success may still not have had the intended effect);
- an object placed "in" or "on" something must rest there on its own; its orientation does not matter;
- a door or drawer to be closed must be fully closed; a device to be turned on must visibly be on.
If anything is missing or cannot be confirmed, the verdict is failure.

Then, on failure, write "diagnosis" (one or two sentences: what is wrong and why the attempts failed) and
"next_steps": at most 5 short, concrete, ordered instructions for the fast agent. It can follow only simple motions.
Leave finished subgoals alone. Say what to watch for so that it knows when a step is done, and change the approach
when the log shows the same approach failing. Quote coordinates from the log when they are useful (metres, z up).
On success, leave diagnosis and next_steps empty.
Do not run shell commands or read files; answer only from the images and the text here.

FAST AGENT CONTROLS:
{self.controls}

REMAINING BUDGET: {budget}

EARLIER REVIEWS:
{past or "none"}

COMMAND LOG:
{chr(10).join(self.log)}
"""

    def review(self, trigger, *, head, wrist, screen, budget):
        index = len(self.reviews) + 1
        paths = [self.start]
        for name, image in (("head", head), ("wrist", wrist), ("screen", screen)):
            path = self.dir / f"{index:02d}_{name}.png"
            Image.fromarray(image).save(path)
            paths.append(path)
        prompt = self._prompt(trigger, budget)
        (self.dir / f"{index:02d}_prompt.txt").write_text(prompt, encoding="utf-8")
        answer = self.dir / f"{index:02d}_answer.json"
        record = {"index": index, "trigger": trigger, "n_log": len(self.log)}
        started = time.monotonic()
        try:
            with tempfile.TemporaryDirectory() as empty:
                cmd = [
                    "codex", "exec", "--ignore-user-config", "--ignore-rules", "--ephemeral",
                    "--skip-git-repo-check", "--no-subagents", "-s", "read-only", "-C", empty,
                    "-m", self.model, "-c", f"model_reasoning_effort={self.effort}",
                    "--output-schema", str(self.schema.resolve()), "-o", str(answer.resolve()),
                ]  # fmt: skip
                for path in paths:
                    cmd += ["-i", str(path.resolve())]
                done = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=120)
            (self.dir / f"{index:02d}_stderr.txt").write_text(done.stderr, encoding="utf-8")
            if done.returncode:
                raise RuntimeError(f"codex exited {done.returncode}: {done.stderr[-300:]}")
            record.update(json.loads(answer.read_text(encoding="utf-8")))
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        record["elapsed_s"] = round(time.monotonic() - started, 1)
        self.reviews.append(record)
        self.recent = []
        with (self.dir / "reviews.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(record, ensure_ascii=False), file=f)
        return record


def advice(record):
    """The part of a review that is sent to the fast agent."""
    return {
        "verdict": record["verdict"],
        "unmet": [f"{s['subgoal']}: {s['evidence']}" for s in record["subgoals"] if not s["satisfied"]],
        "diagnosis": record["diagnosis"],
        "next_steps": record["next_steps"],
    }


INSTRUCTION = (
    "A slower supervisor (System 2) looks at the cameras when you call finish and after repeated failed motions. "
    "If a result carries a system2 field with verdict failure, or finish returns status REJECTED, the task is NOT done "
    "and the episode continues: carry out system2.next_steps in order, check the cameras, then call finish again."
)

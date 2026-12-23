# Copyright 2026 PyRUA-Lean Contributors. Licensed under the Apache License, Version 2.0.
"""A turn-based vision model in Skydive's place: it gets pictures of the page and names the next button.

One call per button. The simulator stands still while the model thinks. ``ask_codex`` is the only part that knows the
provider (Codex CLI with its own ChatGPT login, so the pictures go to OpenAI); any function with the same arguments
can replace it. Used by web_buttons.py --model, harness_model.py and talk_kitchen.py.
"""

import json
import os
import queue
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path

GUIDE = """You operate a robot arm in a tabletop simulation through a web page. The page has two pictures: the left one is a fixed \
camera facing the robot, the right one is the camera on the gripper. The task is written at the top. You choose one button at a time; \
a program clicks it for you and shows you the page again after the robot has stopped.

BUTTONS
- BIG LEFT / RIGHT / TOP / BOTTOM (10 cm) and SMALL LEFT / RIGHT / TOP / BOTTOM (2 cm): move the gripper towards that side of the \
LEFT picture.
- RAISE 10 / RAISE 1 / LOWER 10 / LOWER 1: height, in cm. TURN +15 / TURN -15: rotate the gripper 15 degrees.
- OPEN / CLOSE: the gripper. HOME: starting pose.
- FINISH: ends the episode and grades it. Choose it only when the task is done, or when the step budget is used up.
The status next to the task shows what the last button did: BLOCKED means something was in the way, EMPTY means the gripper closed on \
nothing.

HOW TO WORK
Approach with big steps while high above the objects, then use small steps. The left camera looks at the table at an angle, so a raised \
gripper does not appear above the point it is over: use the right picture to bring the target between the two fingers, go down, and \
check again. After closing, raise the gripper and check that the object came along. If a grasp fails, open, go up, correct the \
position and try again: keep trying while steps remain.
Do not run shell commands or read files; answer only from the pictures and the text here."""


def schema(buttons):
    text = {"type": "string"}
    return {
        "type": "object",
        "properties": {"seen": text, "reason": text, "button": {"type": "string", "enum": list(buttons)}},
        "required": ["seen", "reason", "button"],
        "additionalProperties": False,
    }


def ask_codex(prompt, images, answer_schema, *, model, effort, timeout=180, stop=None):
    """One stateless call; returns the parsed answer, or None when ``stop`` (an Event) is set meanwhile."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "work").mkdir()
        (tmp / "schema.json").write_text(json.dumps(answer_schema), encoding="utf-8")
        cmd = [
            "codex", "exec", "--ignore-user-config", "--ignore-rules", "--ephemeral", "--skip-git-repo-check",
            "--no-subagents", "-s", "read-only", "-C", str(tmp / "work"), "-m", model,
            "-c", f"model_reasoning_effort={effort}",
            "--output-schema", str(tmp / "schema.json"), "-o", str(tmp / "answer.json"),
        ]  # fmt: skip
        for i, image in enumerate(images):
            image.save(tmp / f"{i}.png")
            cmd += ["-i", str(tmp / f"{i}.png")]
        with (tmp / "prompt").open("w+", encoding="utf-8") as question, (tmp / "log").open("w+", encoding="utf-8") as log:
            question.write(prompt)
            question.seek(0)
            process = subprocess.Popen(cmd, stdin=question, stdout=log, stderr=log, start_new_session=True)
            deadline = time.monotonic() + timeout
            while process.poll() is None:
                cancelled = stop is not None and stop.is_set()
                if cancelled or time.monotonic() > deadline:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait()
                    if cancelled:
                        return None
                    raise subprocess.TimeoutExpired(cmd[0], timeout)
                time.sleep(0.05)
            if process.returncode:
                log.seek(0)
                raise RuntimeError(f"codex exited {process.returncode}: {log.read()[-400:]}")
        return json.loads((tmp / "answer.json").read_text(encoding="utf-8"))


def build_prompt(task, history, steps, limit):
    log = "\n".join(f"{i}. {h['button']} -> {h['result']} | {h['reason']}" for i, h in enumerate(history, 1))
    pictures = "the page BEFORE your last button, then the page NOW" if history else "the page NOW"
    return f"""{GUIDE}

TASK: {task}
STEP BUDGET: {steps} of {limit} used

YOUR BUTTONS SO FAR (button -> result | your reason):
{log or "none"}

Attached: {pictures}.
Answer with "seen" (one short sentence: where the gripper is relative to the target, and whether it holds something), "reason" (one \
short sentence in Korean: why this button) and "button" (the next button)."""


class StepModel:
    """Same interface as the Skydive connection in web_buttons.operate, one model call per button."""

    def __init__(self, page, screen, state, task, out, *, model, effort, buttons, ask=ask_codex):
        self.page, self.screen, self.state, self.task, self.out = page, screen, state, task, Path(out)
        self.model, self.effort, self.buttons, self.ask = model, effort, buttons, ask
        self.history, self.before, self.n = [], None, 0
        self.packets, self.answered, self.closed = queue.Queue(), threading.Event(), threading.Event()
        self.waiting_for = None
        (self.out / "screens").mkdir(parents=True, exist_ok=True)

    def __enter__(self):
        self.answered.set()
        return self

    def __exit__(self, *exc):
        self.closed.set()
        self.answered.set()

    def read(self):
        if self.packets.empty():
            self.answered.wait()
            if self.history and self.history[-1]["button"] == "FINISH":
                self.closed.wait()
            if self.closed.is_set():
                raise EOFError
            self._decide()
        return self.packets.get()

    def _decide(self):
        if self.history:
            self.history[-1]["result"] = " ".join(x for x in (self.state["status"], self.state["detail"]) if x)
        now = self.screen.image.copy()
        prompt = build_prompt(self.task, self.history, self.state["steps"], self.state["limit"])
        images = [im for im in (self.before, now) if im is not None]
        for attempt in range(3):
            started = time.monotonic()
            try:
                answer = self.ask(prompt, images, schema(self.buttons), model=self.model, effort=self.effort)
                break
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                print(f"model call failed ({attempt + 1}/3): {type(exc).__name__}: {exc}", flush=True)
                if attempt == 2 or self.closed.is_set():
                    raise
        self.n += 1
        record = {"n": self.n, "seconds": round(time.monotonic() - started, 1), "steps": self.state["steps"], **answer}
        now.save(self.out / "screens" / f"{self.n:03d}.jpg", quality=90)
        with (self.out / "decisions.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(record, ensure_ascii=False), file=f)
        self.history.append({"button": answer["button"], "reason": answer["reason"], "result": ""})
        self.before = now
        x, y = self.page.centre(answer["button"])
        self.answered.clear()
        self.waiting_for = f"m{self.n}c"
        self.packets.put({"kind": "action", "command_id": f"m{self.n}", "command": {
            "type": "computer.move", "x": {"absolute": x}, "y": {"absolute": y}}})
        self.packets.put({"kind": "action", "command_id": self.waiting_for, "command": {"type": "computer.click"}})

    def append(self, text):
        try:
            reply = json.loads(text)
        except ValueError:
            return  # a reminder meant for Skydive
        if isinstance(reply, dict) and reply.get("command_id") == self.waiting_for:
            self.answered.set()

    def frame(self, *args):
        pass

    def event(self, event):
        pass

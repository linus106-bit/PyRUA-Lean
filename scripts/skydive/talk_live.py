# Copyright 2026 PyRUA-Lean Contributors. Licensed under the Apache License, Version 2.0.
"""The kitchen of talk_kitchen.py with Skydive on the line: it watches the picture live and hears the person at once.

The session with OpenAI (Freefall, ChatGPT login) opens with the first message and closes after a minute without work.
Needs the RoboCasa environment, ffmpeg and the freefall client on PATH (docs/skydive/RECIPE.md).
usage: python scripts/skydive/talk_live.py [--task ENV] [--seed N] [--fake]
       --fake: scripted commands instead of Skydive, no OpenAI connection
"""
# ruff: noqa: E501
import json
import queue
import subprocess
import threading
import time

import talk_kitchen as K
from PIL import Image

from pyrualean.skydive import runtime as R
from pyrualean.skydive.hud_canvas import i420
from pyrualean.skydive.sim_pipe import SimPipe

IDLE_S, NUDGE_S, IN_FLIGHT_S = 60, 6, 0.3
CONTEXT = """# Who you are
You control a kitchen robot, one Franka arm on a mobile base, for a person who talks to you while you work. There is no benchmark. The \
person's messages arrive as text lines that start with PERSON. They are your only goals (every result repeats the last ones in "job", newest last), \
and the NEWEST message wins: if it cancels or changes the job, drop the old job at once. When a message comes, the arm stops where it is, possibly holding something. If the person wants \
something else while you hold an object, first put that object down in a safe free place, unless they say otherwise.

# The screen (1280x720)
The robot's head camera, live. Inset at the top right, x {ix}-{ix2}, y {iy}-{iy2}: the camera on the gripper; the two fingers are at its \
bottom edge.

# Your actions
- computer.click(x, y): MEASURES the 3D point of the surface at that pixel, in the big picture or in the inset. The answer has xyz in metres. \
It does not move the robot. This is how you find positions. Measure again after anything moved.
- computer.text with exactly ONE call, without Enter, literals only:
  robo.move_to([x, y, z], pitch=90, yaw=0, roll=0)   move the grasp point (the middle of the finger pads) there in a straight line. \
pitch=90 points straight down; yaw turns the fingers. Always give pitch, yaw and roll. path='joint' swings the joints instead.
  robo.set_gripper('right', -1) opens, robo.set_gripper('right', 1) closes; the answer says holding true or false.
  robo.home()   the arm back to its starting pose; the base stays.
  robo.navigate_to([x, y])   drive the wheels in a straight line until the base stands at that floor point. The base keeps facing the same way.
  robo.move_base(forward=1.0, lateral=0.0, turn=0.0)   one small wheel step, values -1 to 1: forward=1 is about 30 cm ahead, lateral=1 about 30 cm \
to the left, turn=1 about 40 degrees to the left. Use one of the three at a time.
  robo.state()   read the pose.
  say('...')   one short friendly sentence to the person, in the person's language, while you go on working.
  wait('...')   the job is done, or you need an answer: tell the person in one short sentence. Then do nothing until the next PERSON line.
- computer.press does nothing.
World frame: metres, z up. The base is at {base} and faces {heading} degrees (0 is +x, 90 is +y); the grasp point is at {tcp}.

# How to work
Start every new job with one say(...), so that the person knows you understood. Then measure the target, move about 15 cm above it with the \
gripper open, go down so that the fingers are around it (z at or slightly below the measured top), close, raise 15 cm and look whether it \
came along. To put something down, move above the place, go down, open, then raise the gripper about 25 cm. Wait for pyrua.result after \
every action and look at the picture before the next one. BLOCKED means something is in the way: stay below shelves and wall cabinets; after \
two BLOCKED results go home and take another way. \
The arm reaches about 70 cm from the base: for anything farther, or when the person asks you to go somewhere, drive. Raise the arm first. Pick a \
free floor point about 60 cm in front of the thing (never its own position) and navigate_to it, then turn to face it with move_base. Nothing avoids \
obstacles for you: if a drive is BLOCKED, back off and go around in several straight drives. The camera moves with the base, so measure again \
after every drive. To look for something you cannot see, turn. EMPTY means the gripper closed on nothing: open, measure again, correct. When the job is \
done, call wait(...).
{history}"""


class FakeLink:
    """Scripted Skydive for tests."""

    PLAN = [("text", "say('네, 해 볼게요.')"), ("click", 790, 530), ("text", "robo.set_gripper('right', -1)"), ("text", "robo.move_to([2.2, -0.5, 1.2], pitch=90, yaw=0, roll=0)"),
            ("text", "say('바꿀게요.')"), ("click", 1100, 100), ("text", "robo.home()"), ("text", "wait('다 했어요.')")]

    def __init__(self):
        self.q, self.n, self.frames = queue.Queue(), 0, 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.q.put(None)

    def read(self):
        p = self.q.get()
        if p is None:
            raise EOFError
        return p

    def frame(self, *a):
        self.frames += 1

    def event(self, e):
        pass

    def append(self, text):
        if text.startswith("PERSON") or '"pyrua.result"' in text and '"waiting"' not in text and "IGNORED" not in text:
            if self.PLAN:
                kind, *a = self.PLAN.pop(0)
                c = {"type": "computer.text", "text": a[0]} if kind == "text" else {"type": "computer.click", "x": {"absolute": a[0]}, "y": {"absolute": a[1]}}
                self.n += 1
                threading.Timer(0.6, self.q.put, ({"kind": "action", "command_id": f"f{self.n}", "command": c},)).start()


class Live:
    """One open session: pictures out at 15 Hz, commands in."""

    def __init__(self, fake, context):
        config = K.out / f"session_{int(time.monotonic() - K.started)}.json"
        config.write_text(json.dumps({"context": context}, ensure_ascii=False), encoding="utf-8")
        self.link = FakeLink() if fake else SimPipe("freefall", timeout=1500, stderr_log=K.out / "freefall_stderr.log", session_config=config)
        self.link.__enter__()
        self.inbox, self.done = queue.Queue(), threading.Event()
        threading.Thread(target=self._send, daemon=True).start()
        threading.Thread(target=self._receive, daemon=True).start()

    def _send(self):
        seen, data = -1, None
        while not self.done.wait(1 / 15):
            if K.S["frame"] != seen:
                seen, data = K.S["frame"], i420(K.latest)
            try:
                self.link.frame(data, b"I420")
            except (OSError, ValueError):
                return

    def _receive(self):
        try:
            while True:
                packet = self.link.read()
                if packet["kind"] == "action":
                    self.inbox.put((time.monotonic(), packet))
        except Exception as exc:  # noqa: BLE001 - the session is over, whatever the reason
            self.inbox.put((time.monotonic(), exc))

    def answer(self, packet, status, **more):
        # Skydive forgets a request after a minute of pictures: repeat it with every result.
        if "note" not in more:
            more["job"] = [m["text"] for m in K.S["log"] if m["who"] == "you"][-3:]
        cid = packet["command_id"]
        self.link.event({"type": "sim.result", "command_id": cid, "succeeded": status.startswith("SUCCESS")})
        self.link.append(json.dumps({"type": "pyrua.result", "command_id": cid, "status": status, **more}, ensure_ascii=False))

    def close(self):
        self.done.set()
        try:
            self.link.__exit__(None, None, None)
        except (OSError, RuntimeError) as exc:
            print("session closed:", exc, flush=True)


def record():
    """The picture as it is, in real time, for the video."""
    movie = subprocess.Popen(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "10", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                              "-crf", "20", "-pix_fmt", "yuv420p", str(K.out / "live.mp4")], stdin=subprocess.PIPE)
    (K.out / "live_start.txt").write_text(f"{time.monotonic() - K.started:.3f}")
    tick = time.monotonic()
    while not K.shutdown.is_set():
        movie.stdin.write(K.latest.tobytes())
        tick += 0.1
        time.sleep(max(0.0, tick - time.monotonic()))
    movie.stdin.close()
    movie.wait()


def measure(x, y):
    return K.surface(*K.under(x, y))


def converse(kit, robo, reference, run, args):
    def say(text):
        K.note("robot", str(text), did="", seconds=0)
        return {}

    def wait(text=""):
        if text:
            K.note("robot", str(text), did="wait", seconds=0)
        return {"waiting": True}

    tools = {**K.tools_of(robo, kit, run), "say": say, "wait": wait}
    recorder = threading.Thread(target=record, daemon=True)
    recorder.start()
    ix, iy, side = K.INSET
    live, cursor, heard, active = None, (640, 360), 0.0, time.monotonic()
    working = False
    try:
        while not K.shutdown.is_set():
            with K.cond:
                fresh = list(K.unread)
                K.unread.clear()
            if fresh:
                history = K.lines()
                if live is None:
                    K.update(phase="connecting")
                    s = R._round4(R._plain(robo.state()))
                    context = CONTEXT.format(ix=ix, ix2=ix + side, iy=iy, iy2=iy + side, base=s.get("base_pos"), heading=round(K.heading(kit.motion.state()["base_quat"])), tcp=s["right"]["tcp_pos"],
                                             history=f"\n# Earlier in this conversation (oldest first)\n{history[-6000:]}" if len(K.S["log"]) > 2 else "")
                    t = time.monotonic()
                    live = Live(args.fake, context)
                    K.note("system", f"Skydive와 연결됐습니다 ({time.monotonic() - t:.1f}초).")
                while True:  # commands chosen before Skydive heard this
                    try:
                        _, old = live.inbox.get_nowait()
                    except queue.Empty:
                        break
                    if isinstance(old, Exception):
                        live.inbox.put((0.0, old))
                        break
                    live.answer(old, "IGNORED: a new PERSON message arrived first")
                for m in fresh:
                    where = f" [the person points at xyz {m['xyz']}]" if m.get("xyz") else ""
                    live.link.append(f'PERSON: "{m["text"]}"{where}')
                heard = active = time.monotonic()
                working = True
                K.update(phase="thinking")
            if live is None:
                with K.cond:
                    if K.S["phase"] != "waiting":
                        K.S["phase"] = "waiting"
                        K.S["v"] += 1
                        K.cond.notify_all()
                    K.cond.wait_for(lambda: K.unread or K.shutdown.is_set(), timeout=5)
                continue
            try:
                arrived, packet = live.inbox.get(timeout=0.05)
            except queue.Empty:
                quiet = time.monotonic() - active
                if working and quiet > NUDGE_S:
                    live.link.append(f"Continue: look at the picture and send the next action, or call wait(...). The person's last messages: {json.dumps([m['text'] for m in K.S['log'] if m['who'] == 'you'][-3:], ensure_ascii=False)}")
                    active = time.monotonic()
                elif not working and quiet > IDLE_S:
                    live.close()
                    live = None
                    K.note("system", "한동안 지시가 없어 연결을 닫았습니다. 말을 걸면 다시 연결합니다.")
                continue
            if isinstance(packet, Exception):
                print("session ended:", type(packet).__name__, packet, flush=True)
                live.close()
                live, working = None, False
                K.note("system", "Skydive 연결이 끊겼습니다. 말을 걸면 다시 연결합니다.")
                continue
            command, kind = packet["command"], packet["command"].get("type")
            waited = round(arrived - active, 2)
            if arrived - heard < IN_FLIGHT_S:
                live.answer(packet, "IGNORED: a new PERSON message arrived first")
                continue
            if not working:
                live.answer(packet, "SUCCESS", note="waiting: nothing to do until the next PERSON message")
                continue
            if kind in ("computer.move", "computer.hover", "computer.click"):
                try:
                    cursor = R._axis(command, "x", cursor[0], 1280), R._axis(command, "y", cursor[1], 720)
                except ValueError as exc:
                    live.answer(packet, "ERROR", error=str(exc))
                    continue
                if kind == "computer.click":
                    xyz = measure(*cursor)
                    K.note("act", f"measure ({cursor[0]}, {cursor[1]}) -> {xyz}", seconds=waited)
                    live.answer(packet, "SUCCESS" if xyz else "MISSED", xyz=xyz)
                else:
                    live.answer(packet, "SUCCESS")
            elif kind == "computer.text":
                try:
                    name, kwargs = R.parse_call(command.get("text"), tools)
                    if name not in ("say", "wait"):
                        K.note("act", command["text"], seconds=waited)
                        K.update(phase="moving")
                    value = R._plain(tools[name](**kwargs))
                    status, _ = R._result(name, value, kwargs)
                    if run.stopped:
                        run.stopped, status = False, "STOPPED by a new PERSON message; the arm holds its position"
                    keep = {k: v for k, v in R._round4(value).items() if v is not None and k in ("final_xyz", "pitch", "yaw", "dist_to_target_m", "reached", "blocked", "ik_error", "holding", "opening", "width_m", "base_pos", "moved_m", "turned_deg", "heading_deg", "right")}
                    if name not in ("say", "wait", "state"):
                        K.note("result", f"{status} {json.dumps(keep)}")
                        K.settle(kit)
                    working = name != "wait"
                    K.update(phase="thinking" if working else "waiting")
                    live.answer(packet, status, **keep)
                except (ValueError, TypeError, KeyError, SyntaxError, RuntimeError, ArithmeticError) as exc:
                    K.note("result", f"ERROR {command.get('text')!r}: {exc}")
                    live.answer(packet, "ERROR", error=f"{type(exc).__name__}: {exc}")
                    K.update(phase="thinking")
            else:
                live.answer(packet, "ERROR", error="use computer.click to measure and computer.text for robot commands")
            active = time.monotonic()
    finally:
        if live is not None:
            live.close()
        recorder.join(5)


if __name__ == "__main__":
    K.converse = converse
    K.PAGE = K.PAGE.replace("<title>주방 로봇과 대화", "<title>Skydive 주방 로봇과 대화").replace("thinking:'생각하는 중'", "thinking:'Skydive가 보는 중',connecting:'Skydive에 연결하는 중'")
    K.latest = Image.new("RGB", (1280, 720))
    K.main()

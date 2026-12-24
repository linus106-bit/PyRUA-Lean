# Copyright 2026 PyRUA-Lean Contributors. Licensed under the Apache License, Version 2.0.
"""Talk to a kitchen robot while it works: a new message stops the arm at once and the model replans.

A RoboCasa kitchen, a turn-based vision model (step_model.ask_codex) and a chat page on http://localhost:8768 (this PC only).
The user can point at things by clicking the picture. The episode never ends by itself; nothing is graded.
The reset button builds the same scene again and starts a new conversation.
Run it from the repository root in the RoboCasa environment (docs/skydive/RECIPE.md); SAM3 is not used. Runs go to runs/talk/.
usage: python scripts/skydive/talk_kitchen.py [--task ENV] [--seed N] [--model NAME] [--effort LEVEL] [--fake]
       --fake: scripted answers instead of the model
"""
# ruff: noqa: E402, E501
import argparse
import functools
import io
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

os.environ["MUJOCO_GL"] = os.environ["PYOPENGL_PLATFORM"] = "egl"
from step_model import ask_codex

from pyrualean.harness import render_card
from pyrualean.hosts import robocasa_coder as host
from pyrualean.prompt import api_reference
from pyrualean.robocasa_coder import RobocasaCoderRobot
from pyrualean.skydive import runtime as R

PORT = 8768
VIEW, WRIST = ("robot0_agentview_center", 1280, 720), ("robot0_eye_in_hand", 640, 640)
TOOLS = ("move_to", "set_gripper", "home", "navigate_to", "move_base", "state")
LIVE_EVERY = 4  # native actions between live pictures
INSET = (1012, 8, 260)  # the wrist picture on the page: left, top, side
FULL_DRIVE, FULL_TURN = 0.28, 38.0  # one free move_base at full speed: metres, degrees
SCHEMA = {
    "type": "object",
    "properties": {
        "seen": {"type": "string"},
        "say": {"type": "string"},
        "action": {"type": "string", "enum": ["robot", "measure", "wait"]},
        "command": {"type": "string"},
        "picture": {"type": "string", "enum": ["view", "wrist"]},
        "x": {"type": "integer"},
        "y": {"type": "integer"},
    },
    "required": ["seen", "say", "action", "command", "picture", "x", "y"],
    "additionalProperties": False,
}
PROMPT = """{reference}

# This session
You operate this robot for a person who talks to you while you work. There is no benchmark task and no finish(): the person's messages \
are the only goals. The NEWEST message wins. If it cancels or changes the job, drop the old job at once; if it only adds a detail, keep \
going with it. A message may arrive in the middle of a motion: the arm then stops where it is, possibly holding something. If the person \
wants something else while you hold an object, first put that object down in a safe free place, unless they say otherwise.
You are called once per action and get still pictures. The robot stands still while you think. Answer with exactly one action:
- "robot": one call in "command", literals only (write -1 to open and 1 to close, not robo.OPEN), for example robo.move_to([2.1, -0.5, 1.1], pitch=90, yaw=0, roll=0). Available: {tools}. \
locate, segment, back_project, image and show are NOT available here.
- "measure": the 3D surface point at pixel (x, y) of "picture": "view" (picture 1, 1280x720) or "wrist" (picture 2, 640x640). This is how \
you find positions. Measure an object again after anything moved it.
- "wait": the job is done, or you need an answer from the person. The robot then waits for the next message.
Unused fields: empty string, "view", 0.
"say": one short, friendly sentence in the person's language about what you are doing now, or your question. "seen": one short sentence: \
what the pictures show about the job.

Working hints: point the gripper straight down for table objects and give pitch, yaw and roll in every move_to, or the arm may twist. If \
the arm is BLOCKED twice, go home() and take another way; stay below shelves and wall cabinets. Go to about 15 cm above the target, open, go down so that the \
fingers are around the object (the grasp point at or slightly below its measured top), close, raise 15 cm and check in the pictures that \
the object came along. After letting go of something, raise the gripper about 30 cm. If a target is far to the side, move the base first: \
raise the arm, then navigate_to([x, y]) drives straight there without turning and without avoiding anything, or move_base for a small step. BLOCKED after either means \
that something held the base back: go around it in several drives.

# Conversation and actions so far (oldest first)
{history}

Current state: {state}
Pictures: 1) the robot's head view NOW, 2) the wrist camera NOW{extra}."""

cond = threading.Condition()
S = dict(v=0, frame=0, scene=0, phase="loading", steps=0, log=[], error=None)
stop, moving = threading.Event(), threading.Event()
shutdown, again = threading.Event(), threading.Event()  # this scene ends; and a fresh one follows
unread, jpeg, snap, ask_now, latest = [], None, {}, None, None


def update(**kw):
    with cond:
        S.update(kw)
        S["v"] += 1
        cond.notify_all()


def note(who, text, **extra):
    with cond:
        entry = {"t": round(time.monotonic() - started, 1), "step": S["steps"], "who": who, "text": text, **extra}
        S["log"] = [*S["log"], entry]
        S["v"] += 1
        with (out / "talk.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(entry, ensure_ascii=False), file=f)
        cond.notify_all()


def show(image):
    global jpeg, latest
    latest = image
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=88)
    jpeg = buf.getvalue()
    update(frame=S["frame"] + 1)


def say(text, point=None):
    """A message from the person: it stops a running motion or a running model call."""
    global ask_now
    extra = {}
    if point is not None and snap:
        x, y = (min(max(int(p), 0), n - 1) for p, n in zip(point, VIEW[1:], strict=True))
        picture, x, y = under(x, y)
        extra = {"picture": picture, "pixel": [x, y], "xyz": surface(picture, x, y)}
    note("you", text, **extra)  # first, so that the next prompt contains it
    with cond:
        unread.append({"text": text, **extra})
        if moving.is_set():
            stop.set()
        if ask_now is not None:
            ask_now.set()


# -- pictures ----------------------------------------------------------------------------------------


def render(sim, camera, w, h, depth=False):
    got = sim.render(camera_name=camera, width=w, height=h, depth=depth)
    if not depth:
        return got[::-1], None
    rgb, z = got
    model = sim.model
    near, far = (float(v * model.stat.extent) for v in (model.vis.map.znear, model.vis.map.zfar))
    metric = near / (1 - z[::-1].astype(np.float64) * (1 - near / far))
    metric[z[::-1] >= 1] = np.nan
    cid = model.camera_name2id(camera)
    focal = h / 2 / math.tan(math.radians(model.cam_fovy[cid]) / 2)
    pose = sim.data.cam_xmat[cid].reshape(3, 3).copy(), sim.data.cam_xpos[cid].copy()
    return rgb[::-1], (metric, focal, *pose)


def leave(restart):
    """End this scene, whatever is running; with ``restart`` the same scene is built again."""
    with cond:
        (again.set if restart else again.clear)()
        shutdown.set()
        stop.set()
        if ask_now is not None:
            ask_now.set()
        cond.notify_all()


def surface(picture, x, y):
    """World point seen at one pixel of the last still picture."""
    depth, focal, rot, pos = snap[picture][1]
    h, w = depth.shape
    x, y = min(max(int(x), 0), w - 1), min(max(int(y), 0), h - 1)
    d = depth[y, x]
    if not np.isfinite(d):
        return None
    ray = np.array([(x + 0.5 - w / 2) / focal * d, -(y + 0.5 - h / 2) / focal * d, -d])
    return [round(float(v), 4) for v in rot @ ray + pos]


def under(x, y):
    """Which camera picture, and which of its pixels, is shown at one pixel of the page."""
    left, top, side = INSET
    if left <= x < left + side and top <= y < top + side:
        return "wrist", (x - left) * WRIST[1] // side, (y - top) * WRIST[2] // side
    return "view", x, y


def page(view):
    """The head view with the last wrist picture in its corner."""
    whole = Image.fromarray(view)
    whole.paste(Image.fromarray(snap["wrist"][0]).resize((INSET[2], INSET[2])), INSET[:2])
    return whole


def settle(kit):
    """Take the still pictures the model and the pointing use."""
    sim = kit.scene.env.sim
    snap["view"] = render(sim, *VIEW, depth=True)
    snap["wrist"] = render(sim, *WRIST, depth=True)
    show(page(snap["view"][0]))


def hook(kit):
    """Live pictures during a motion, and a stop that leaves the episode alive."""
    scene, step, over, execute = kit.scene, kit.scene.step, kit.scene.over, kit.motion.execute

    def stepped(action):
        step(action)
        S["steps"] = scene.steps
        if scene.steps % LIVE_EVERY == 0:
            show(page(render(scene.env.sim, *VIEW)[0]))

    def run(name, kwargs):
        moving.set()
        try:
            result = execute(name, kwargs)
            if stop.is_set() and isinstance(result, dict):
                result["truncated"] = False
            return result
        finally:
            with cond:
                moving.clear()
                run.stopped = stop.is_set()
                stop.clear()

    run.stopped = False
    first = scene.views()
    scene.views = lambda: first  # the harness's own small pictures are not used here: do not draw them after every motion
    scene.step, scene.over, kit.motion.execute = stepped, lambda: over() or stop.is_set(), run
    return run


def heading(quat):
    """Direction the base faces, in degrees counter-clockwise from world +x."""
    x, y, z, w = quat
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def driven(name, kwargs, before, after):
    """How far the base went, and whether something held it back."""
    (dx, dy), start, end = (after["base_pos"][i] - before["base_pos"][i] for i in (0, 1)), heading(before["base_quat"]), heading(after["base_quat"])
    turned = (end - start + 180) % 360 - 180
    moved = {"moved_m": round(math.hypot(dx, dy), 3), "turned_deg": round(turned, 1), "heading_deg": round(end, 1)}
    if name == "navigate_to":
        return moved, math.dist(after["base_pos"][:2], kwargs["xy"]) > 0.03
    forward, lateral, turn = (min(max(float(kwargs.get(k, 0)), -1.0), 1.0) for k in ("forward", "lateral", "turn"))
    if turn:  # the reported base point is not the turning centre, so only the angle counts
        return moved, turned * math.copysign(1, turn) < 0.4 * FULL_TURN * abs(turn)
    asked = math.hypot(forward, lateral)
    if not asked:
        return moved, False
    c, s = math.cos(math.radians(start)), math.sin(math.radians(start))
    along = (dx * (c * forward - s * lateral) + dy * (s * forward + c * lateral)) / asked
    return moved, along < 0.4 * FULL_DRIVE * asked


def tools_of(robo, kit, run):
    """The robot's commands; the two that drive also report what the base really did."""

    def watched(name, call):
        @functools.wraps(call)
        def drive(**kwargs):
            before = kit.motion.state()
            value = R._plain(call(**kwargs))
            if isinstance(value, dict) and not value.get("error"):
                moved, blocked = driven(name, kwargs, before, kit.motion.state())
                value.update(moved)
                if not run.stopped:
                    value.update(blocked=blocked, reached=not blocked)
            return value

        return drive

    return {name: watched(name, getattr(robo, name)) if name in ("navigate_to", "move_base") else getattr(robo, name) for name in TOOLS}


# -- the conversation loop ---------------------------------------------------------------------------


def lines():
    rows = []
    for e in S["log"][-60:]:
        if e["who"] == "you":
            where = f' [the person points at xyz {e["xyz"]}]' if e.get("xyz") else ""
            rows.append(f'PERSON: "{e["text"]}"{where}')
        elif e["who"] == "robot":
            rows.append(f'YOU: "{e["text"]}" | {e["did"]}')
        elif e["who"] == "act":
            rows.append(f"YOU: {e['text']}")
        elif e["who"] == "result":
            rows.append(f"  -> {e['text']}")
    return "\n".join(rows)


def think(reference, state, args):
    """Ask the model; a new message cancels the call and asks again."""
    global ask_now
    while not shutdown.is_set():
        with cond:
            ask_now = threading.Event()
            fresh = list(unread)
            unread.clear()
        images, extra = [Image.fromarray(snap["view"][0]), Image.fromarray(snap["wrist"][0])], ""
        pointed = next((m for m in reversed(fresh) if m.get("pixel")), None)
        if pointed:
            wrist = pointed["picture"] == "wrist"
            marked, (x, y) = images[wrist].copy(), pointed["pixel"]
            g = ImageDraw.Draw(marked)
            g.ellipse((x - 16, y - 16, x + 16, y + 16), outline=(255, 0, 0), width=4)
            g.line((x - 24, y, x + 24, y), fill=(255, 0, 0), width=2)
            g.line((x, y - 24, x, y + 24), fill=(255, 0, 0), width=2)
            images.append(marked)
            extra = f", 3) the {'wrist' if wrist else 'head'} view with a red mark where the person points"
        prompt = PROMPT.format(reference=reference, tools=", ".join(TOOLS), history=lines(), state=state, extra=extra)
        update(phase="thinking")
        t = time.monotonic()
        answer = args.ask(prompt, images, SCHEMA, model=args.model, effort=args.effort, stop=ask_now)
        with cond:
            again = answer is None or bool(unread)
            ask_now = None
            if again:
                unread[:0] = fresh  # keep the pointing for the next call
        if not again:
            return answer, round(time.monotonic() - t, 1)
    return None, 0


def scripted(prompt, images, schema, *, model, effort, stop=None):
    """--fake: one fixed action per call, to check the window without a model."""
    if stop is not None and stop.wait(1.0):
        return None
    action, command, x, y = scripted.plan.pop(0) if scripted.plan else ("wait", "", 0, 0)
    return dict(seen="test", say=f"시험: {action} {command}", action=action, command=command, picture="view", x=x, y=y)


scripted.plan = [
    ("measure", "", 640, 600),
    ("robot", "robo.set_gripper('right', -1)", 0, 0),
    ("robot", "robo.move_to([2.4, -0.5, 1.25], pitch=90, yaw=0, roll=0)", 0, 0),
    ("robot", "robo.home()", 0, 0),
]


def converse(kit, robo, reference, run, args):
    tools = tools_of(robo, kit, run)
    failures = 0
    while not shutdown.is_set():
        with cond:
            if not unread and S["phase"] != "thinking":
                S["phase"] = "waiting"
                S["v"] += 1
                cond.notify_all()
                cond.wait_for(lambda: unread or shutdown.is_set())
        if shutdown.is_set():
            break
        state = {k: v for k, v in R._round4(R._plain(robo.state()))["right"].items() if k in ("tcp_pos", "pitch", "yaw", "roll", "gripper")}
        state["base_pos"] = R._round4(R._plain(robo.state())).get("base_pos")
        try:
            answer, seconds = think(reference, json.dumps(state), args)
            failures = 0
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            failures += 1
            print("model call failed:", type(exc).__name__, exc, flush=True)
            if failures >= 3:
                note("system", "모델 연결에 실패했습니다. 메시지를 다시 보내면 이어집니다.")
                update(phase="waiting")
                failures = 0
            continue
        if answer is None:
            break
        action = answer["action"]
        did = {"robot": answer["command"], "wait": "wait"}.get(action, f"measure {answer['picture']} ({answer['x']}, {answer['y']})")
        note("robot", answer["say"], did=did, seconds=seconds, seen=answer["seen"])
        if action == "wait":
            update(phase="waiting")
            continue
        if action == "measure":
            xyz = surface(answer["picture"], answer["x"], answer["y"])
            note("result", f"xyz {xyz}" if xyz else "no surface there")
            continue
        update(phase="moving")
        try:
            name, kwargs = R.parse_call(answer["command"], tools)
            value = R._plain(tools[name](**kwargs))
            status, _ = R._result(name, value, kwargs)
            if name != "state" and run.stopped:
                run.stopped, status = False, "STOPPED by the person's message; the arm holds its position"
            keep = {k: v for k, v in R._round4(value).items() if v is not None and k not in ("arm", "start_xyz", "task", "truncated")}
            note("result", f"{status} {json.dumps(keep)}")
        except (ValueError, TypeError, KeyError, SyntaxError, RuntimeError, ArithmeticError) as exc:
            note("result", f"ERROR {type(exc).__name__}: {exc}")
        settle(kit)
        update(phase="thinking")


# -- the page ----------------------------------------------------------------------------------------

PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>주방 로봇과 대화</title><style>
*{box-sizing:border-box}body{margin:0;background:#15171c;color:#e8eaf0;font:16px/1.45 "Malgun Gothic",sans-serif;height:100vh;display:flex}
#l{flex:1;min-width:0;display:flex;flex-direction:column;justify-content:center;background:#000;position:relative}#img{width:100%;display:block;cursor:crosshair}
#st{position:absolute;left:12px;top:12px;padding:3px 12px;border-radius:8px;background:#5ac878;color:#111;font-weight:700}#hint{padding:8px 14px;color:#969caa;font-size:14px;display:flex;gap:12px;align-items:center;justify-content:space-between}#rst{background:#444b5a;white-space:nowrap}button:disabled{opacity:.45;cursor:default}
#r{width:430px;display:flex;flex-direction:column;border-left:1px solid #333}#log{flex:1;overflow:auto;padding:12px}
.m{margin:0 0 10px;padding:8px 12px;border-radius:12px;max-width:92%;width:fit-content}.you{background:#2f6fde;margin-left:auto}.robot{background:#2a2e38}
.robot small{display:block;color:#969caa;font:12px/1.4 Consolas,monospace;word-break:break-all;margin-top:3px}.result,.system,.act{color:#969caa;font:12px/1.4 Consolas,monospace;padding:0 12px;word-break:break-all}
form{display:flex;gap:8px;padding:12px;border-top:1px solid #333}input{flex:1;min-width:0;font:inherit;padding:8px 12px;border-radius:8px;border:1px solid #555;background:#1f222a;color:#fff}
button{font:inherit;color:#fff;background:#3a5482;border:0;border-radius:8px;padding:8px 14px;cursor:pointer}#stop{background:#d0463c;font-weight:700}
#pt{padding:0 12px 10px;color:#ffc46b;display:none}@media(max-width:800px){body{flex-direction:column}#r{width:100%;flex:1;min-height:0}#l{flex:none}}
</style><div id="l"><img id="img"><span id="st"></span><div id="hint">사진을 누르면 그 지점을 "이거"라고 가리킬 수 있습니다.<button type="button" id="rst" title="같은 장면을 처음 상태로 되돌리고 대화도 새로 시작합니다">↺ 다시 시작</button></div></div>
<div id="r"><div id="log"></div><div id="pt">📍 가리킨 지점이 메시지와 함께 전달됩니다. <a href="#" id="clr" style="color:#969caa">취소</a></div>
<form id="f"><input id="t" autocomplete="off" placeholder="예: 크루아상을 도마 위에 올려 줘"><button>보내기</button><button type="button" id="stop">멈춰</button></form></div>
<script>
const $=i=>document.getElementById(i),N={loading:'주방을 준비하는 중',waiting:'지시를 기다리는 중',thinking:'생각하는 중',moving:'움직이는 중',closed:'꺼짐'};let v=-1,fr=-1,n=0,pt=null,sc=-1;
const post=(p,b)=>fetch(p,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});
const point=p=>{pt=p;$('pt').style.display=p?'block':'none'};
$('img').onclick=e=>{const r=$('img').getBoundingClientRect();point([Math.round((e.clientX-r.left)/r.width*1280),Math.round((e.clientY-r.top)/r.height*720)]);$('t').focus()};
$('clr').onclick=e=>{e.preventDefault();point(null)};$('stop').onclick=()=>post('/say',{text:'멈춰. 다음 지시를 기다려 줘.'});
$('rst').onclick=()=>{point(null);post('/reset',{})};
$('f').onsubmit=e=>{e.preventDefault();const t=$('t').value.trim();if(!t)return;post('/say',{text:t,point:pt});$('t').value='';point(null)};
function show(s){v=s.v;$('rst').disabled=s.phase==='loading';if(s.scene!==sc){sc=s.scene;n=0;$('log').textContent=''}
 $('st').textContent=N[s.phase]||s.phase;$('st').style.background={moving:'#ffa028',thinking:'#aab4ff'}[s.phase]||'#5ac878';
 if(s.frame!==fr){fr=s.frame;$('img').src='/frame.jpg?f='+fr}
 for(;n<s.log.length;n++){const e=s.log[n],d=document.createElement('div');d.className=(e.who==='you'||e.who==='robot'?'m ':'')+e.who;d.textContent=e.text+(e.xyz?' 📍':'');
  if(e.did&&e.seconds){const m=document.createElement('small');m.textContent=e.did+' · '+e.seconds+'초';d.append(m)}$('log').append(d);$('log').scrollTop=1e9}}
(async()=>{for(;;){try{show(await(await fetch('/state?v='+v)).json())}catch(e){$('st').textContent='꺼짐';await new Promise(r=>setTimeout(r,1500))}}})();
</script></html>"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def reply(self, body, kind="application/json; charset=utf-8", code=200):
        try:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def local(self):
        ok = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in ok and (origin is None or origin.removeprefix("http://") in ok)

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if not self.local():
            return self.reply(b"{}", code=403)
        if path == "/":
            return self.reply(PAGE.encode(), "text/html; charset=utf-8")
        if path == "/state":
            seen = int(query.removeprefix("v=") or -1)
            with cond:
                cond.wait_for(lambda: S["v"] != seen, timeout=10)
                body = json.dumps(S, ensure_ascii=False).encode()
            return self.reply(body)
        if path == "/frame.jpg" and jpeg:
            return self.reply(jpeg, "image/jpeg")
        self.reply(b"{}", code=404)

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        if not self.local() or self.headers.get("Content-Type") != "application/json" or size > 5000:
            self.close_connection = True
            return self.reply(b"{}", code=403)
        data = json.loads(self.rfile.read(size) or b"{}")
        if self.path == "/say" and isinstance(data.get("text"), str) and data["text"].strip() and S["phase"] != "loading":
            p = data.get("point")
            say(data["text"].strip()[:1000], p if isinstance(p, list) and len(p) == 2 else None)
            return self.reply(b'{"ok": true}')
        if self.path == "/quit":
            leave(restart=False)
            return self.reply(b'{"ok": true}')
        if self.path == "/reset" and S["phase"] != "loading":
            leave(restart=True)
            return self.reply(b'{"ok": true}')
        self.reply(b'{"ok": false}')


def episode(args):
    """One scene and its conversation, from a fresh kitchen to a reset or the end."""
    global out, started
    with cond:
        for event in (stop, moving, shutdown, again):
            event.clear()
        unread.clear()
    update(phase="loading", scene=S["scene"] + 1, steps=0, log=[])
    out = Path(f"runs/talk/{time.strftime('%m%d-%H%M%S')}-{args.task}-s{args.seed}").resolve()
    out.mkdir(parents=True)
    started = time.monotonic()
    cell = host.Cell("target", args.task, args.seed, 1_000_000)
    kit, _ = host.boot(cell, out, sam3_endpoint=None, render="egl", episode_end="finish")
    robo = RobocasaCoderRobot(host.make_backend(kit))
    card = render_card(replace(host.dump_card(kit, cell, out), images={}), max_calls=None, episode_end="finish")
    card = re.sub(r"(?m)^- (task instruction|done when|budgets).*\n?", "", card)
    reference = f"{api_reference(RobocasaCoderRobot)}\n\n{card}"
    (out / "session.json").write_text(json.dumps({**vars(args), "ask": None, "benchmark_task": kit.scene.instruction}), encoding="utf-8")
    run = hook(kit)
    settle(kit)
    note("system", "주방이 준비됐습니다. 무엇을 할까요?")
    update(phase="waiting")
    print("ready", kit.scene.instruction, flush=True)
    try:
        converse(kit, robo, reference, run, args)
    finally:
        update(phase="loading" if again.is_set() else "closed")
        kit.close()
        print("closed", out, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="BreadSelection")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--model", default="gpt-6.1-terra")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    args.ask = scripted if args.fake else ask_codex
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"open http://localhost:{PORT}", flush=True)
    episode(args)
    while again.is_set():
        episode(args)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

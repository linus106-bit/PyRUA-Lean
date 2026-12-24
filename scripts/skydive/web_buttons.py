# Copyright 2026 PyRUA-Lean Contributors. Licensed under the Apache License, Version 2.0.
"""Skydive operates a real browser page: it sees the page, and its clicks are browser mouse events that press HTML buttons.

Opens its own Chrome window (temporary profile, nothing signed in). Mouse input goes to that window only, through
Chrome's debugging connection, so the Windows cursor stays free. Serves http://localhost:8767 only on this PC.
Needs WSL with Google Chrome installed on Windows, and ffmpeg. Run it from the repository root in the LIBERO
environment (docs/skydive/RECIPE.md); Skydive's runs go to runs/browser/. Close the window to stop the program.
The restart button, or the R key at any time, puts the same task back to its first scene and ends a running session.
usage: python scripts/skydive/web_buttons.py [task] [--fake | --model NAME [--effort LEVEL]]
       --fake: scripted clicks instead of Skydive, no OpenAI connection
       --model: a turn-based model (step_model.py, through the Codex CLI) instead of Skydive
"""
# ruff: noqa: E402, E501
import base64
import io
import json
import os
import queue
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import button_window as P
from step_model import StepModel

from pyrualean.skydive.hud_canvas import BUTTONS, i420
from pyrualean.skydive.sim_pipe import SimPipe, send_instruction

FAKE = "--fake" in sys.argv
if FAKE:
    sys.argv.remove("--fake")


def _option(name, default):
    if name not in sys.argv:
        return default
    i = sys.argv.index(name)
    value = sys.argv[i + 1]
    del sys.argv[i : i + 2]
    return value


MODEL, EFFORT = _option("--model", None), _option("--effort", "medium")
WHO = "fake" if FAKE else MODEL or "skydive"
P.PORT = 8767
P.S.update(ai=False, presses=0, untrusted=0)
CENTRE = {b.name: (b.rect[0] + b.rect[2] // 2, b.rect[1] + b.rect[3] // 2) for b in BUTTONS}
POWERSHELL = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
# Starts Chrome on Windows and carries its debugging connection over stdin/stdout. Single quotes only.
RELAY = r"""
$ErrorActionPreference='Stop'; $d=Join-Path $env:TEMP ('skydive-chrome-'+[guid]::NewGuid().ToString('N'));
New-Item -ItemType Directory $d | Out-Null; $c=Join-Path $env:ProgramFiles 'Google\Chrome\Application\chrome.exe';
$a=@('--user-data-dir='+$d,'--remote-debugging-port=0','--app=http://localhost:8767/','--window-size=1300,780','--no-first-run',
'--no-default-browser-check','--disable-sync','--disable-extensions','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding','--disable-background-timer-throttling');
Start-Process $c -ArgumentList $a; $f=Join-Path $d 'DevToolsActivePort'; $n=0;
while(-not(Test-Path $f) -and $n -lt 100){Start-Sleep -Milliseconds 100;$n++}; Start-Sleep -Milliseconds 200; $l=[IO.File]::ReadAllLines($f);
$t=New-Object Net.Sockets.TcpClient('127.0.0.1',[int]$l[0]); $t.NoDelay=$true; $s=$t.GetStream();
$o=[Console]::OpenStandardOutput(); $b=[Text.Encoding]::ASCII.GetBytes($l[0]+' '+$l[1]+[char]10); $o.Write($b,0,$b.Length); $o.Flush();
$null=[Console]::OpenStandardInput().CopyToAsync($s); try{$s.CopyTo($o)}catch{}; Start-Sleep 3; Remove-Item -Recurse -Force $d -ErrorAction SilentlyContinue
""".replace("\n", " ").strip()


class Chrome:
    """Minimal DevTools client (WebSocket frames over the relay)."""

    def __init__(self):
        self.proc = subprocess.Popen([POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", RELAY],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd="/mnt/c")
        head = self.proc.stdout.readline().decode().split()
        if len(head) != 2:
            raise RuntimeError("Chrome did not start")
        port, path = head
        key = base64.b64encode(os.urandom(16)).decode()
        self._raw(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                  f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
        status = self.proc.stdout.readline()
        while self.proc.stdout.readline() not in (b"\r\n", b""):
            pass
        if b"101" not in status:
            raise RuntimeError(f"DevTools refused the connection: {status!r}")
        self.lock, self.n, self.waiting, self.session, self.closed = threading.Lock(), 0, {}, None, threading.Event()
        self.mouse = (640.0, 360.0)
        threading.Thread(target=self._read, daemon=True).start()
        for _ in range(50):
            pages = [t for t in self.call("Target.getTargets")["targetInfos"] if t["type"] == "page" and "8767" in t["url"]]
            if pages:
                break
            time.sleep(0.1)
        self.target = pages[0]["targetId"]
        self.session = self.call("Target.attachToTarget", targetId=self.target, flatten=True)["sessionId"]

    def _raw(self, data):
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def _frame(self, op, data):
        n = len(data)
        size = bytes([0x80 | n]) if n < 126 else b"\xfe" + struct.pack(">H", n) if n < 65536 else b"\xff" + struct.pack(">Q", n)
        mask = os.urandom(4)
        self._raw(bytes([0x80 | op]) + size + mask + bytes(c ^ mask[i % 4] for i, c in enumerate(data)))

    def _read(self):
        f, parts = self.proc.stdout, []
        try:
            while True:
                a, b = f.read(2)
                n = b & 127
                n = struct.unpack(">H", f.read(2))[0] if n == 126 else struct.unpack(">Q", f.read(8))[0] if n == 127 else n
                data = f.read(n)
                op = a & 15
                if op == 8:
                    break
                if op == 9:
                    with self.lock:
                        self._frame(10, data)
                if op in (0, 1, 2):
                    parts.append(data)
                    if a & 128:
                        msg, parts = json.loads(b"".join(parts)), []
                        box = self.waiting.pop(msg.get("id"), None)
                        if box:
                            box.put(msg)
        except (ValueError, struct.error, OSError):
            pass
        self.closed.set()
        for box in list(self.waiting.values()):
            box.put({"error": {"message": "window closed"}})

    def call(self, method, **params):
        if self.closed.is_set():
            raise ConnectionError("window closed")
        box = queue.Queue()
        with self.lock:
            self.n += 1
            msg = {"id": self.n, "method": method, "params": params}
            if self.session and not method.startswith(("Target.", "Browser.")):
                msg["sessionId"] = self.session
            self.waiting[self.n] = box
            self._frame(1, json.dumps(msg).encode())
        try:
            answer = box.get(timeout=20)
        except queue.Empty:
            raise ConnectionError(f"{method}: no answer") from None
        if "error" in answer:
            raise ConnectionError(f"{method}: {answer['error'].get('message')}")
        return answer.get("result", {})

    def js(self, code):
        return self.call("Runtime.evaluate", expression=code, returnByValue=True)["result"].get("value")

    def centre(self, name):
        """Where a button is on the page, in 1280x720 screen pixels."""
        return self.js(f"(()=>{{const r=document.querySelector('[data-n=\"{name}\"]').getBoundingClientRect();"
                       "return[(r.left+r.width/2)*1280/innerWidth,(r.top+r.height/2)*720/innerHeight]})()")

    def fit(self):
        """Make the page area 16:9 so the screen Skydive sees has no distortion."""
        w = self.call("Browser.getWindowForTarget", targetId=self.target)
        iw, ih, aw, ah = self.js("[innerWidth,innerHeight,screen.availWidth,screen.availHeight]")
        dw, dh = w["bounds"]["width"] - iw, w["bounds"]["height"] - ih
        width = min(1280, aw - dw, (ah - dh) * 16 // 9)
        self.call("Browser.setWindowBounds", windowId=w["windowId"],
                  bounds={"left": 0, "top": 0, "width": int(width + dw), "height": int(width * 9 // 16 + dh)})
        time.sleep(0.5)
        self.size = self.js("[innerWidth,innerHeight]")

    def shot(self):
        data = self.call("Page.captureScreenshot", format="jpeg", quality=85, optimizeForSpeed=True)["data"]
        return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB").resize((1280, 720), Image.Resampling.BILINEAR)

    def _mouse(self, kind, x, y, **kw):
        self.call("Input.dispatchMouseEvent", type=kind, x=x * self.size[0] / 1280, y=y * self.size[1] / 720, **kw)

    def move(self, x, y):
        x0, y0 = self.mouse
        steps = 1 if abs(x - x0) + abs(y - y0) < 3 else 10
        for k in range(1, steps + 1):
            self._mouse("mouseMoved", x0 + (x - x0) * k / steps, y0 + (y - y0) * k / steps)
            time.sleep(0.015)
        self.mouse = (x, y)

    def click(self):
        self._mouse("mousePressed", *self.mouse, button="left", buttons=1, clickCount=1)
        time.sleep(0.12)
        self._mouse("mouseReleased", *self.mouse, button="left", buttons=0, clickCount=1)


CONTEXT = """# The screen
This replaces any earlier description of the screen and the controls. The screen is an ordinary web page in a browser. \
The page remotely controls a robot arm: the left picture is a fixed camera facing the robot, the right picture is the camera on \
the gripper. You use the page like a person with a mouse: computer.click(x,y) is a normal left mouse click at that pixel. It does \
not measure anything. There is no keyboard control and no robot command language: computer.press and computer.text do nothing here.

# The page
The task is written at the top. The blue buttons at the bottom move the robot, one step per click:
- 10 cm arrows and 2 cm arrows: move the gripper towards that side of the LEFT picture.
- UP / DOWN 10 cm and 1 cm: height. TURN: rotate the gripper 15 degrees. OPEN / CLOSE: the gripper. HOME: starting pose.
- The status next to the task shows what the last button did: BLOCKED means something was in the way, EMPTY means the gripper closed \
on nothing.
- The green FINISH button ends the episode and grades it. Click it only when the task is done, or when the step budget is used up.

# How to work
Click one button, wait for pyrua.result, look at the pictures again, choose the next button. pyrua.result only says that the click \
was delivered and the robot has stopped: judge the effect from the page. Approach with big steps while high above the objects, then \
use small steps. The left camera looks at the table at an angle, so a raised gripper does not appear above the point it is over: use \
the right picture to bring the target between the two fingers, go down, and check again. After closing, raise the gripper and check \
that the object came along. If a grasp fails, open, go up, correct the position and try again: keep trying while steps remain.
Do not wait for user input."""


class FakeSkydive:
    """Scripted mouse that looks up button positions on the page (test only)."""

    PLAN = ["BIG BOTTOM", "SMALL LEFT", "LOWER 10", "CLOSE", (300, 250), "OPEN", "FINISH"]

    def __init__(self, chrome):
        self.chrome, self.q, self.n, self.plan = chrome, queue.Queue(), 0, list(self.PLAN)

    def __enter__(self):
        self._next()
        return self

    def __exit__(self, *exc):
        self.q.put(None)

    def _next(self):
        if not self.plan:
            return
        t = self.plan.pop(0)
        if isinstance(t, str):
            t = self.chrome.centre(t)
        for c in ({"type": "computer.move", "x": {"absolute": t[0]}, "y": {"absolute": t[1]}}, {"type": "computer.click"}):
            self.n += 1
            self.q.put({"kind": "action", "command_id": f"f{self.n}", "command": c})

    def read(self):
        p = self.q.get()
        if p is None:
            raise EOFError
        return p

    def frame(self, *a):
        pass

    def append(self, text):
        if '"click"' in text:
            self._next()

    def event(self, e):
        pass


class Screen:
    """Latest page picture, for Skydive and for the recording."""

    def __init__(self, chrome):
        self.chrome, self.image, self.n = chrome, None, 0
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self.chrome.closed.is_set():
            started = time.monotonic()
            try:
                self.image = self.chrome.shot()
                self.n += 1
            except (ConnectionError, OSError):
                time.sleep(0.2)
            time.sleep(max(0.0, 0.08 - (time.monotonic() - started)))

    def fresh(self, k=2):
        want, end = self.n + k, time.monotonic() + 3
        while self.n < want and time.monotonic() < end:
            time.sleep(0.02)


def operate(chrome, screen, task):
    """One Skydive session on the page, until the page is graded."""
    out = Path(f"runs/browser/{time.strftime('%m%d-%H%M%S')}-{WHO}-t{task}").resolve()
    out.mkdir(parents=True)
    (out / "session.json").write_text(json.dumps({"context": CONTEXT}), encoding="utf-8")
    if FAKE:
        link = FakeSkydive(chrome)
    elif MODEL:
        link = StepModel(chrome, screen, P.S, ENGLISH[task], out, model=MODEL, effort=EFFORT, buttons=[*CENTRE, "FINISH"])
    else:
        link = SimPipe("freefall", timeout=1500, stderr_log=out / "freefall_stderr.log", session_config=out / "session.json")
    stop, inbox = threading.Event(), queue.Queue()
    movie = subprocess.Popen(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "10", "-i", "-",
                              "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", str(out / "browser.mp4")], stdin=subprocess.PIPE)

    def record():
        tick = time.monotonic()
        while not stop.is_set():
            movie.stdin.write(screen.image.tobytes())
            tick += 0.1
            time.sleep(max(0.0, tick - time.monotonic()))

    def send():
        seen, data = -1, None
        while not stop.wait(1 / 15):
            if screen.n != seen:
                seen, data = screen.n, i420(screen.image)
            try:
                link.frame(data, b"I420")
            except (OSError, ValueError):
                return

    def receive():
        try:
            while True:
                packet = link.read()
                if packet["kind"] == "action":
                    inbox.put(packet)
        except Exception as exc:  # noqa: BLE001 - the session is over, whatever the reason
            inbox.put(exc)

    recorder = threading.Thread(target=record, daemon=True)
    recorder.start()
    started, commands, clicks = time.monotonic(), 0, 0
    try:
        with link, (out / "clicks.jsonl").open("w", encoding="utf-8") as log:
            threading.Thread(target=send, daemon=True).start()
            threading.Thread(target=receive, daemon=True).start()
            send_instruction(link, "Do the task written at the top of the page by clicking the page's buttons. Start now.")
            active = time.monotonic()
            while P.S["phase"] == "playing" and commands < 500 and not chrome.closed.is_set():
                try:
                    packet = inbox.get(timeout=0.25)
                except queue.Empty:
                    if time.monotonic() - active > 6:
                        send_instruction(link, "Continue the task on the page: look at the pictures and click the next button.")
                        active = time.monotonic()
                    continue
                if isinstance(packet, Exception):
                    raise packet
                commands += 1
                c, kind = packet["command"], packet["command"].get("type")
                reply, before = {"type": "pyrua.result", "command_id": packet["command_id"], "status": "SUCCESS"}, P.S["presses"]
                if kind in ("computer.move", "computer.hover", "computer.click"):
                    x, y = (int(v) for v in chrome.mouse)
                    try:
                        chrome.move(P.R._axis(c, "x", x, 1280), P.R._axis(c, "y", y, 720))
                    except ValueError as exc:
                        reply.update(status="ERROR", error=str(exc))
                    if kind == "computer.click" and reply["status"] == "SUCCESS":
                        clicks += 1
                        chrome.click()
                        end = time.monotonic() + 0.6
                        while P.S["presses"] == before and time.monotonic() < end:
                            time.sleep(0.02)
                        hit = P.S["presses"] != before
                        while P.S["busy"] and P.S["phase"] == "playing" and not chrome.closed.is_set():
                            time.sleep(0.03)
                        screen.fresh()
                        reply["click"] = "delivered; the robot has stopped" if hit else "delivered, but no button is there"
                elif kind in ("computer.text", "computer.press"):
                    reply.update(status="ERROR", error="no keyboard here; click the buttons on the page with the mouse")
                link.event({"type": "sim.result", "command_id": packet["command_id"], "succeeded": reply["status"] == "SUCCESS"})
                link.append(json.dumps(reply))
                active = time.monotonic()
                print(json.dumps({"t": round(active - started, 2), "command": c, "mouse": chrome.mouse, "pressed": P.S["presses"] != before,
                                  "button": P.S["last"] if P.S["presses"] != before else None, "status": P.S["status"], "steps": P.S["steps"],
                                  "reply": reply}, ensure_ascii=False), file=log, flush=True)
    except Exception as exc:  # noqa: BLE001 - show the reason in the window
        if P.S["phase"] == "playing":
            print("skydive session ended:", type(exc).__name__, exc, flush=True)
            P.update(note=f"Skydive 연결이 끝났습니다: {exc}")
    end = time.monotonic() + 15
    while P.S["phase"] == "playing" and P.S["last"] == "FINISH" and time.monotonic() < end:
        time.sleep(0.1)
    P.update(ai=False)
    time.sleep(2.5)
    stop.set()
    recorder.join(2)
    movie.stdin.close()
    movie.wait()
    print(json.dumps({"out": str(out), "clicks": clicks, "commands": commands, "seconds": round(time.monotonic() - started),
                      "verdict": P.S["verdict"], "steps": P.S["steps"], "untrusted_clicks": P.S["untrusted"]}), flush=True)


def _button(name, big, small, area):
    return f'<button class="b" data-n="{name}" style="grid-area:{area}"><b>{big}</b><i>{small}</i></button>'


GRID = "".join(_button(*a) for a in [
    ("BIG TOP", "▲", "10 cm", "1/2"), ("BIG LEFT", "◀", "10 cm", "2/1"), ("BIG RIGHT", "▶", "10 cm", "2/3"), ("BIG BOTTOM", "▼", "10 cm", "3/2"),
    ("SMALL TOP", "▲", "2 cm", "1/5"), ("SMALL LEFT", "◀", "2 cm", "2/4"), ("SMALL RIGHT", "▶", "2 cm", "2/6"), ("SMALL BOTTOM", "▼", "2 cm", "3/5"),
    ("RAISE 10", "UP", "10 cm", "1/7"), ("RAISE 1", "UP", "1 cm", "1/8"), ("LOWER 10", "DOWN", "10 cm", "3/7"), ("LOWER 1", "DOWN", "1 cm", "3/8"),
    ("TURN +15", "TURN", "+15°", "1/9"), ("TURN -15", "TURN", "-15°", "3/9"),
    ("OPEN", "OPEN", "그리퍼 열기", "1/10"), ("CLOSE", "CLOSE", "그리퍼 닫기", "2/10"), ("HOME", "HOME", "처음 자세", "3/10")])

P.PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>Skydive 로봇 조작</title><style>
*{box-sizing:border-box}html,body{margin:0;height:100%;overflow:hidden;background:#15171c}
#root{width:1280px;height:720px;position:absolute;left:0;top:0;transform-origin:0 0;background:#15171c;color:#e8eaf0;font:16px/1.35 "Malgun Gothic",sans-serif}
#top{height:52px;display:flex;align-items:center;gap:10px;padding:0 12px}#task{font-weight:700;font-size:15px;line-height:1.25;white-space:pre-line;max-height:50px;overflow:hidden;flex:1;min-width:0}
#st{font-weight:700;padding:3px 10px;border-radius:6px;background:#5ac878;color:#111;white-space:nowrap}#st.bad{background:#ffa028}#sp{white-space:nowrap}
#top button,#top select{font:inherit;color:#fff;background:#3a5482;border:1px solid #c8d2e6;border-radius:8px;padding:5px 12px}
#fin{background:#2f9e58!important;font-weight:700!important}#fin:hover{background:#38b968!important}#ai{background:#de9628!important;color:#15171c!important;font-weight:700!important}
#view{position:relative;height:462px;background:#000}#img{display:block;height:462px;margin:0 auto}
#pad{height:206px;padding:7px 10px;display:grid;gap:7px;grid-template-columns:repeat(9,1fr) 1.9fr;grid-template-rows:repeat(3,1fr)}
.b{border:2px solid #c8d2e6;border-radius:10px;background:#3a5482;color:#fff;font:inherit;display:flex;flex-direction:column;align-items:center;justify-content:center;line-height:1.15;padding:0}
.b b{font-size:18px}.b i{font-style:normal;font-size:14px}.b:hover{background:#5474b0}.b:active{background:#de9628;transform:scale(.94)}.b.on{background:#de9628}
.lab{display:flex;align-items:center;justify-content:center;color:#969caa;font-size:14px}
#rst{border:1px solid #969caa;border-radius:10px;background:#444b5a;color:#fff;font:inherit;font-size:15px}
#over{position:absolute;inset:0;display:none;align-items:center;justify-content:center;text-align:center;background:#000b;font-size:28px;font-weight:700;white-space:pre-line}
#cur{position:absolute;left:0;top:0;z-index:9;pointer-events:none;display:none}#cur span{position:absolute;left:20px;top:22px;background:#e8463c;color:#fff;font:700 14px "Malgun Gothic",sans-serif;padding:1px 8px;border-radius:8px}
.ring{position:absolute;z-index:8;width:16px;height:16px;margin:-8px;border:3px solid #ff5a4c;border-radius:50%;pointer-events:none;animation:r .45s ease-out forwards}@keyframes r{to{transform:scale(4.5);opacity:0}}
</style><div id="root"><div id="top"><span id="task"></span><span id="st"></span><span id="sp"></span>
<select id="sel"></select><button id="ai">Skydive에게 맡기기</button><button id="fin" data-n="FINISH">FINISH 끝내고 채점</button></div>
<div id="view"><img id="img"><div id="over"></div></div>
<div id="pad">__GRID__<div class="lab" style="grid-area:2/2">MOVE BIG</div><div class="lab" style="grid-area:2/5">MOVE SMALL</div><div class="lab" style="grid-area:2/7/3/9">HEIGHT</div><button id="rst" style="grid-area:1/1" title="같은 작업을 처음 장면부터 (R 키)">↺ 다시 시작</button></div>
<div id="cur"><svg width="26" height="32" viewBox="0 0 26 32"><path d="M2 2v23l6-5 4 9 5-2-4-9h8z" fill="#fff" stroke="#111" stroke-width="2"/></svg><span>Skydive</span></div></div>
<script>
const $=i=>document.getElementById(i),T=__TASKS__;let s={v:-1,frame:-1},k=1;
const fit=()=>{k=Math.min(innerWidth/1280,innerHeight/720);$('root').style.transform='scale('+k+')'};fit();onresize=fit;
T.forEach((t,i)=>$('sel').add(new Option(i+'. '+t,i)));
const post=(p,b)=>fetch(p,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})});
document.querySelectorAll('[data-n]').forEach(b=>b.onclick=e=>post('/press',{name:b.dataset.n,trusted:e.isTrusted}));
$('ai').onclick=()=>post('/skydive',{task:+$('sel').value});
$('sel').onchange=()=>post('/start',{task:+$('sel').value,limit:520,who:'human'});
const again=()=>{if(s.phase&&s.phase!=='loading')post('/start',{task:s.task,limit:520,who:'human'})};$('rst').onclick=again;
addEventListener('keydown',e=>{if(e.code==='KeyR'&&!e.repeat&&!e.ctrlKey&&!e.metaKey&&!e.altKey)again()});
addEventListener('mousemove',e=>{$('cur').style.transform='translate('+(e.clientX/k-2)+'px,'+(e.clientY/k-2)+'px)'});
addEventListener('mousedown',e=>{if(!s.ai)return;const r=document.createElement('div');r.className='ring';r.style.left=e.clientX/k+'px';r.style.top=e.clientY/k+'px';$('root').append(r);setTimeout(()=>r.remove(),500)});
function show(n){if(n.frame!==s.frame&&n.frame)$('img').src='/frame.jpg?f='+n.frame;if(n.task!==s.task)$('sel').value=n.task;s=n;const play=n.phase==='playing';
 $('task').textContent='TASK: '+(n.instruction||E[n.task])+(n.ai?'':'\\n'+T[n.task]);
 $('st').textContent=n.busy?'움직이는 중 MOVING':[n.last,n.status,n.detail].filter(Boolean).join(' · ')||'READY';$('st').className=n.busy||['SUCCESS','READY',''].includes(n.status)?'':'bad';
 $('sp').textContent=n.steps+' / '+n.limit+' steps';$('cur').style.display=n.ai?'block':'none';$('sel').style.display=$('ai').style.display=$('rst').style.display=n.ai?'none':'';$('ai').disabled=n.phase==='loading';
 document.querySelectorAll('.b').forEach(b=>b.classList.toggle('on',n.busy&&b.dataset.n===n.last));
 const m=n.phase==='loading'?'시뮬레이터를 준비하는 중입니다…':n.phase==='done'?(n.error?'오류: '+n.error:n.verdict?'성공! SUCCESS':'실패 · 작업이 끝나지 않았습니다'):'';
 $('over').textContent=m;$('over').style.display=m?'flex':'none'}
const E=__ENGLISH__;
(async()=>{for(;;){try{show(await(await fetch('/state?v='+s.v)).json())}catch(e){$('over').textContent='프로그램이 꺼졌습니다.';$('over').style.display='flex';await new Promise(r=>setTimeout(r,1500))}}})();
</script></html>""".replace("__GRID__", GRID)


class Handler(P.Handler):
    chrome = screen = None

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):  # the page was closed or reloaded mid-answer
            pass

    def do_GET(self):
        if self.path.startswith("/frame.jpg") and self.local() and P.image is not None:
            buf = io.BytesIO()
            P.image.crop((0, 0, 1280, 480)).save(buf, "JPEG", quality=90)
            return self.reply(buf.getvalue(), "image/jpeg")
        super().do_GET()

    def do_POST(self):
        if self.path == "/quit" and self.local() and self.chrome:
            self.chrome.call("Browser.close")  # closing the window ends the program
            return self.reply(b"{}")
        if self.path not in ("/press", "/skydive"):
            return super().do_POST()
        size = int(self.headers.get("Content-Length") or 0)
        if not self.local() or self.headers.get("Content-Type") != "application/json" or size > 1000:
            self.close_connection = True
            return self.reply(b"{}", code=403)
        data, p, ok = json.loads(self.rfile.read(size) or b"{}"), P.pipe, False
        if self.path == "/press" and p:
            name = data.get("name")
            if data.get("trusted") is not True:
                P.update(untrusted=P.S["untrusted"] + 1)
            if name == "FINISH":
                ok = p.send({"type": "computer.text", "text": "finish(status='success', summary='finished on the page')"}, "FINISH")
            elif name in CENTRE:
                x, y = CENTRE[name]
                ok = p.send({"type": "computer.click", "x": {"absolute": x}, "y": {"absolute": y}}, name)
            if ok:
                P.update(presses=P.S["presses"] + 1)
        elif self.path == "/skydive" and not P.S["ai"] and P.S["phase"] != "loading" and data.get("task") in range(10):
            ok = True
            P.update(ai=True)
            threading.Thread(target=self.session, args=(data["task"],), daemon=True).start()
        self.reply(json.dumps({"ok": bool(ok)}).encode())

    @classmethod
    def session(cls, task):
        P.starts.put((task, 520, "human"))  # a fresh scene for Skydive
        if P.pipe:
            P.pipe.q.put({"kind": "action", "command_id": "restart", "frame": 0,
                          "command": {"type": "computer.text", "text": "finish(status='stuck', summary='restarted')"}})
        with P.cond:
            P.cond.wait_for(lambda: P.S["phase"] == "loading", timeout=30)
            P.cond.wait_for(lambda: P.S["phase"] == "playing", timeout=120)
        cls.chrome.fit()
        cls.screen.fresh(3)
        operate(cls.chrome, cls.screen, task)


ENGLISH = [
    "put both the alphabet soup and the tomato sauce in the basket", "put both the cream cheese box and the butter in the basket",
    "turn on the stove and put the moka pot on it", "put the black bowl in the bottom drawer of the cabinet and close it",
    "put the white mug on the left plate and put the yellow and white mug on the right plate",
    "pick up the book and place it in the back compartment of the caddy",
    "put the white mug on the plate and put the chocolate pudding to the right of the plate",
    "put both the alphabet soup and the cream cheese box in the basket", "put both moka pots on the stove",
    "put the yellow and white mug in the microwave and close it",
]
P.PAGE = P.PAGE.replace("__ENGLISH__", json.dumps(ENGLISH))
if MODEL:
    P.PAGE = P.PAGE.replace("<span>Skydive</span>", f"<span>{MODEL}</span>").replace("Skydive에게", f"{MODEL}에게")
P.Handler = Handler


def window():
    """Open the Chrome window once the server answers; closing the window ends the program."""
    time.sleep(1.0)
    try:
        Handler.chrome = Chrome()
        Handler.chrome.fit()
        Handler.screen = Screen(Handler.chrome)
        print("window ready", Handler.chrome.size, flush=True)
        Handler.chrome.closed.wait()
    except Exception as exc:  # noqa: BLE001 - without its window the program is useless
        print("window failed:", type(exc).__name__, exc, flush=True)
    os._exit(0)


if __name__ == "__main__":
    threading.Thread(target=window, daemon=True).start()
    P.main()

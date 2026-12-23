# Copyright 2026 PyRUA-Lean Contributors. Licensed under the Apache License, Version 2.0.
"""Robot button panel in a browser window: click it yourself, or watch Skydive click it live.

"Skydive" episodes use the ChatGPT login through Freefall; the others make no OpenAI connection.
Serves http://localhost:8766 only on this PC.
Run it from the repository root in the LIBERO environment (docs/skydive/RECIPE.md); runs go to runs/panel/.
usage: python scripts/skydive/button_window.py [task]
"""
# ruff: noqa: E402, E501
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import entry_points
from queue import Queue

from PIL import ImageDraw

os.environ["PYRUA_SKYDIVE_CONTROL"] = "gui"
from pyrualean.skydive import runtime as R
from pyrualean.skydive.hud_canvas import PanelCanvas

PORT = 8766
TASKS = [
    "수프 캔과 토마토소스를 바구니에", "크림치즈와 버터를 바구니에", "스토브 켜고 모카포트 올리기",
    "검은 그릇을 아래 서랍에 넣고 닫기", "흰 머그는 왼쪽 접시, 노란 머그는 오른쪽 접시에", "책을 정리함 뒤 칸에",
    "흰 머그는 접시에, 푸딩은 접시 오른쪽에", "수프 캔과 크림치즈를 바구니에", "모카포트 두 개를 스토브에",
    "노란 머그를 전자레인지에 넣고 닫기",
]
LIMITS = {520, 3000}
FRESH = dict(status="", detail="", last="", steps=0, busy=False, verdict=None, error=None, cursor=None, summary="", stopped=False)

cond = threading.Condition()
S = dict(v=0, frame=0, phase="loading", who="human", task=0, limit=520, instruction="", **FRESH)
starts, image, pipe = Queue(), None, None


def update(**kw):
    with cond:
        S.update(kw)
        S["v"] += 1
        cond.notify_all()


_render, _send_feedback = PanelCanvas.render, R.send_feedback


def render(self, images):
    global image
    canvas = _render(self, images)
    image = canvas.copy()
    update(frame=S["frame"] + 1)
    return canvas


def describe(value):
    if not isinstance(value, dict):
        return ""
    if "holding" in value:
        if value["commanded"] == "open":
            return "그리퍼 열림"
        return f"잡힘 (폭 {100 * (value.get('width_m') or 0):.1f}cm)" if value["holding"] else "빈손"
    if value.get("ik_error"):
        return "팔이 닿지 않는 위치"
    if value.get("blocked"):
        return f"막힘 ({100 * value['dist_to_target_m']:.1f}cm 남기고 멈춤)"
    if "final_xyz" in value:
        return f"그리퍼 높이 {100 * value['final_xyz'][2] - 76.5:.0f}cm (식탁 기준)"
    return ""


class WatchPipe(R.SimPipe):
    """The real Freefall connection to Skydive; its mouse is shown in the window as commands arrive."""

    waiting = 0

    def __enter__(self):
        global pipe
        super().__enter__()
        pipe = self
        update(phase="playing", status="READY")
        return self

    def __exit__(self, *exc):
        global pipe
        pipe = None
        return super().__exit__(*exc)

    def stop(self):
        update(stopped=True)
        self.process.terminate()

    def read(self):
        packet = super().read()
        if packet["kind"] == "action":
            command = packet["command"]
            if command.get("type") in ("computer.move", "computer.hover", "computer.click"):
                x, y = S["cursor"] or (640, 360)
                try:
                    x, y = R._axis(command, "x", x, 1280), R._axis(command, "y", y, 720)
                except ValueError:
                    pass
                update(cursor=[x, y], frame=S["frame"] + 1, busy=command["type"] == "computer.click")
        return packet


class BrowserPipe:
    """The person at the browser takes Skydive's place."""

    loopback = False

    def __init__(self, *args, **kwargs):
        self.q, self.n, self.waiting = Queue(), 0, 0

    def __enter__(self):
        global pipe
        pipe = self
        update(phase="playing", status="READY")
        return self

    def __exit__(self, *exc):
        global pipe
        pipe = None
        self.q.put(None)

    def send(self, command, label):
        with cond:
            if self.waiting >= 3:
                return False
            self.waiting += 1
            self.n += 1
        self.q.put({"kind": "action", "command_id": f"h{self.n}", "command": command, "frame": 0})
        update(busy=True, last=label)
        return True

    def read(self):
        packet = self.q.get()
        if packet is None:
            raise EOFError
        return packet

    def frame(self, *a, **k):
        pass

    append = event = frame


def feedback(p, wire):
    if isinstance(p, WatchPipe):
        _send_feedback(p, wire)
        if wire.get("gesture"):
            return
    else:
        with cond:
            p.waiting = max(0, p.waiting - 1)
    value = ((wire.get("results") or [{}])[0] or {}).get("value")
    used = value.get("steps_used") or 0 if isinstance(value, dict) else 0
    over = bool((wire.get("state") or {}).get("truncated")) or wire["status"] == "TRUNCATED"
    detail = "스텝을 다 썼습니다." if over else wire.get("error") or describe(value)
    update(busy=p.waiting > 0, status=wire["status"], detail=detail, steps=S["steps"] + used,
           last=wire.get("button") or S["last"])


PanelCanvas.render, R.send_feedback = render, feedback

PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>로봇 버튼 조작</title><style>
*{box-sizing:border-box}body{margin:0;background:#15171c;color:#e8eaf0;font:16px/1.45 "Malgun Gothic",sans-serif;height:100vh;display:flex;flex-direction:column}
header,footer{padding:8px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
#line{padding:0 16px 6px}#task{font-weight:700}#who{font-weight:700;color:#ffc46b;margin-left:12px}.sp{flex:1}
#view{flex:1;min-height:0;position:relative;background:#000}#img{width:100%;height:100%;object-fit:contain;display:block}
#over{position:absolute;inset:0;display:none;align-items:center;justify-content:center;text-align:center;background:#000a;font-size:26px;font-weight:700;padding:24px;white-space:pre-line}
button,select{font:inherit;color:#fff;background:#3a5482;border:1px solid #c8d2e6;border-radius:8px;padding:6px 12px;cursor:pointer}
button.q{background:#444b5a}#ai{background:#de9628;color:#15171c;font-weight:700}button:disabled{opacity:.45;cursor:default}
button:focus-visible,select:focus-visible{outline:3px solid #de9628}
#st{font-weight:700;padding:2px 10px;border-radius:6px;background:#5ac878;color:#111}#st.bad{background:#ffa028}#st.wait{background:#aab4ff}
</style><header><label>작업 <select id="sel"></select></label>
<label>스텝 한도 <select id="lim"><option value="520">520 (벤치마크)</option><option value="3000">3000 (연습)</option></select></label>
<button id="go">내가 조작하기</button><button id="ai">Skydive가 조작하기</button><span class="sp"></span>
<button id="fin">끝내고 채점</button><button id="stop" class="q">Skydive 중지</button><button id="quit" class="q">프로그램 끄기</button></header>
<div id="line"><span id="task"></span><span id="who"></span></div>
<div id="view"><img id="img" alt="위는 머리 카메라와 손목 카메라, 아래는 로봇 버튼"><div id="over"></div></div>
<footer><span id="st"></span><span id="dt"></span><span class="sp"></span><span id="ls"></span><span id="sp"></span></footer>
<script>
const $=i=>document.getElementById(i),T=__TASKS__;let s={v:-1,frame:-1};
T.forEach((t,i)=>$('sel').add(new Option(i+'. '+t,i)));
const post=(p,b)=>fetch(p,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})});
const at=e=>{const r=$('img').getBoundingClientRect(),k=Math.min(r.width/1280,r.height/720);
 return[Math.floor((e.clientX-r.left-(r.width-1280*k)/2)/k),Math.floor((e.clientY-r.top-(r.height-720*k)/2)/k)]};
const start=who=>post('/start',{task:+$('sel').value,limit:+$('lim').value,who});
$('img').onclick=e=>{const[x,y]=at(e);if(s.phase==='playing'&&s.who==='human')post('/click',{x,y})};
$('img').onmousemove=e=>{$('img').style.cursor=s.who==='human'&&at(e)[1]>=480?'pointer':'default'};
$('go').onclick=()=>start('human');$('ai').onclick=()=>start('skydive');
$('fin').onclick=()=>post('/finish');$('stop').onclick=()=>post('/stop');$('quit').onclick=()=>post('/quit');
function show(n){const ai=n.who==='skydive',play=n.phase==='playing',think=ai&&play&&!n.busy;
 if(n.frame!==s.frame&&n.frame)$('img').src='/frame.jpg?f='+n.frame;if(n.task!==s.task)$('sel').value=n.task;s=n;
 $('task').textContent='작업: '+T[n.task]+(n.instruction?'  ('+n.instruction+')':'');
 $('who').textContent=!play?'':ai?'● Skydive가 조작 중 (빨간 점이 Skydive의 마우스)':'● 아래 버튼을 마우스로 누르세요';
 $('st').textContent=n.busy?'움직이는 중':think?'Skydive 판단 중':n.status||'-';
 $('st').className=n.busy?'':think?'wait':['SUCCESS','READY',''].includes(n.status)?'':'bad';
 $('dt').textContent=n.busy?'':(think&&n.last?n.status+' · ':'')+n.detail;
 $('ls').textContent=n.last?'마지막 버튼: '+n.last:'';$('sp').textContent='스텝 '+n.steps+' / '+n.limit;
 $('fin').disabled=!play||ai;$('stop').style.display=ai&&play?'':'none';$('go').disabled=$('ai').disabled=n.phase==='loading'||(ai&&play);
 let m='';
 if(n.phase==='loading')m='시뮬레이터를 준비하는 중입니다…';
 if(n.phase==='done')m=n.stopped?'Skydive를 중지했습니다.':n.error?'오류: '+n.error:(n.verdict?'성공! 시뮬레이터가 작업 완료로 판정했습니다.':'실패: 작업이 아직 끝나지 않은 상태입니다.')+(n.summary?'\\n\\nSkydive의 보고: '+n.summary:'');
 $('over').textContent=m;$('over').style.display=m?'flex':'none'}
(async()=>{for(;;){try{show(await(await fetch('/state?v='+s.v)).json())}catch(e){$('over').textContent='프로그램이 꺼졌습니다.';$('over').style.display='flex';await new Promise(r=>setTimeout(r,1500))}}})();
</script></html>"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def reply(self, body, kind="application/json; charset=utf-8", code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        ok = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in ok and (origin is None or origin.removeprefix("http://") in ok)

    def do_GET(self):
        if not self.local():
            return self.reply(b"{}", code=403)
        path, _, query = self.path.partition("?")
        if path == "/":
            return self.reply(PAGE.replace("__TASKS__", json.dumps(TASKS, ensure_ascii=False)).encode(), "text/html; charset=utf-8")
        if path == "/state":
            seen = int(query.removeprefix("v=") or -1)
            with cond:
                cond.wait_for(lambda: S["v"] != seen, timeout=10)
                body = json.dumps(S, ensure_ascii=False).encode()
            return self.reply(body)
        if path == "/frame.jpg" and image is not None:
            shot, cursor, buf = image.copy(), S["cursor"], io.BytesIO()
            if cursor:  # drawn for the viewer only; never part of what Skydive sees
                x, y = cursor
                ImageDraw.Draw(shot).ellipse([x - 11, y - 11, x + 11, y + 11], fill=(235, 50, 50), outline=(255, 255, 255), width=3)
            shot.save(buf, "JPEG", quality=88)
            return self.reply(buf.getvalue(), "image/jpeg")
        self.reply(b"{}", code=404)

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        if not self.local() or self.headers.get("Content-Type") != "application/json" or size > 1000:
            self.close_connection = True
            return self.reply(b"{}", code=403)
        data, p, ok = json.loads(self.rfile.read(size) or b"{}"), pipe, False
        human = isinstance(p, BrowserPipe)
        if self.path == "/click" and human and type(data.get("x")) is int and type(data.get("y")) is int:
            button = PanelCanvas.button_at(None, data["x"], data["y"])
            if button:
                ok = p.send({"type": "computer.click", "x": {"absolute": data["x"]}, "y": {"absolute": data["y"]}}, button.name)
        elif self.path == "/finish" and human:
            ok = p.send({"type": "computer.text", "text": "finish(status='success', summary='played by hand')"}, "끝내기")
        elif self.path == "/stop" and isinstance(p, WatchPipe):
            p.stop()
            ok = True
        elif self.path == "/start" and S["phase"] != "loading" and not isinstance(p, WatchPipe) and starts.empty():
            if data.get("task") in range(10) and data.get("limit") in LIMITS and data.get("who") in ("human", "skydive"):
                starts.put((data["task"], data["limit"], data["who"]))
                if p:
                    p.q.put({"kind": "action", "command_id": "restart", "frame": 0,
                             "command": {"type": "computer.text", "text": "finish(status='stuck', summary='restarted')"}})
                ok = True
        elif self.path == "/quit":
            if isinstance(p, WatchPipe):
                p.stop()
            self.reply(b'{"ok": true}')
            os._exit(0)
        self.reply(json.dumps({"ok": bool(ok)}).encode())


def main():
    cli = next(e for e in entry_points(group="console_scripts") if e.name == "pyrualean").load()
    real_pipe = WatchPipe
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"open http://localhost:{PORT}", flush=True)
    starts.put((int(sys.argv[1]) if len(sys.argv) > 1 else 0, 520, "human"))
    while True:
        task, limit, who = starts.get()
        out = f"runs/panel/{time.strftime('%m%d-%H%M%S')}-{who}-t{task}"
        R.SimPipe = real_pipe if who == "skydive" else BrowserPipe
        update(phase="loading", who=who, task=task, limit=limit, instruction="", **FRESH)
        sys.argv = ["pyrualean", "play", "--runtime", "skydive", "--robot", "libero_xpl", "--suite", "libero_10",
                    "--task", str(task), "--seed", "0", "--max-turns", "400" if who == "skydive" else "100000",
                    "--max-episode-steps", str(limit), "--sam3-endpoint", "localhost:8455", "--out", out]
        try:
            cli()
        except SystemExit:
            pass
        except Exception as exc:  # keep the window alive and show the reason
            update(phase="done", error=f"{type(exc).__name__}: {exc}")
            continue
        r = json.load(open(f"{out}/result.json"))
        update(phase="done", busy=False, verdict=bool(r.get("environment_success")), instruction=r.get("task_language") or "",
               error=(r.get("error") or {}).get("message"),
               summary=(r.get("finish") or {}).get("summary", "") if who == "skydive" else "")


if __name__ == "__main__":
    main()

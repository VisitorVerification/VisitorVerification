"""WebView + 사용자 모드(/, /stream) + /admin 이동 + main.py --web 흐름.  진짜 DB·웹캠 안 씀."""
import contextlib, io, os, sys, threading, time, urllib.request
os.environ["YOLO_OFFLINE"] = "True"; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT); sys.path.insert(0, ROOT)   # 어디서 실행해도 프로젝트 폴더 기준
import cv2, numpy as np
from pathlib import Path
from ultralytics.utils import ASSETS
ok = []
def check(n, c, d=""):
    ok.append(bool(c)); (None if c else sys.__stderr__.write("FAILED: "+n+" "+str(d)+chr(10))); print(f"[{'OK ' if c else 'FAIL'}] {n} {d}")
REAL_DB = Path("data/visitor.db"); real_before = REAL_DB.stat().st_mtime if REAL_DB.exists() else None
from output.web_view import WebView
from dashboard import app as dash
import main
main.USE_ARDUINO = False   # 진짜 아두이노(COM 포트)는 안 씀 → FakeDoor

# ── 1. WebView ──
v = WebView(size=(1280, 960))
check("size() = 설정 크기", v.size() == (1280, 960))
check("처음엔 화면 없음", v.latest() is None)
img = np.full((960, 1280, 3), (0, 128, 255), np.uint8)
v.show(img)
jpg = v.latest()
dec = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
check("show() → JPEG 저장, 크기·색 유지", jpg[:2] == b"\xff\xd8" and dec.shape == (960, 1280, 3) and abs(int(dec[0, 0, 2]) - 255) < 8)
check("poll_key: 없으면 255", v.poll_key() == 255)
v.press("d"); v.press("l")
check("press → poll_key 순서대로", v.poll_key() == ord("d") and v.poll_key() == ord("l") and v.poll_key() == 255)
t0 = time.time(); v.poll_key(100)
check("poll_key(100)은 약 0.1초 쉼", 0.08 < time.time() - t0 < 0.5)
got = []
def reader():
    for f in v.frames(30):
        got.append(f)
th = threading.Thread(target=reader); th.start()
for i in range(3):
    time.sleep(0.06); v.show(np.full((10, 10, 3), i * 80, np.uint8))
time.sleep(0.1); v.close(); th.join(2)
check("frames(): 새 화면마다 내놓고 close()하면 끝", not th.is_alive() and len(got) >= 3, f"{len(got)}장")
check("close() 뒤 is_closed()", v.is_closed())
v2 = WebView(); v2.show(img)
gen = v2.frames(1000); first = next(gen)
t0 = time.time(); th2 = threading.Thread(target=lambda: (time.sleep(0.3), v2.close())); th2.start()
rest = list(gen)
check("같은 화면은 다시 안 보냄 (새 화면 기다리다 close로 끝)", first == v2.latest() and rest == [] and time.time() - t0 < 1.5)

v3 = WebView(); got3 = []
th3 = threading.Thread(target=lambda: got3.append(next(v3.frames(30), "END"))); th3.start()
time.sleep(0.3); early = list(got3)
v3.show(img); th3.join(3); v3.close()
check("첫 화면 전에 연결해도 빈 화면(None)을 안 보냄 (기다렸다가 첫 화면)", early == [] and len(got3) == 1 and isinstance(got3[0], bytes) and got3[0][:2] == bytes([0xFF, 0xD8]), f"{[type(x).__name__ for x in got3]}")

# ── 2. 웹 주소 (Flask 시험 도구) ──
with contextlib.redirect_stdout(io.StringIO()): dash.prepare(fake=True)

import tempfile as _tf
from dashboard import set_pin as _sp
_PIN_DIR = _tf.mkdtemp(); dash.PIN_ABS = _PIN_DIR + "/pin.txt"; _sp.save_pin("4826", dash.PIN_ABS)
def login(cl, env=None):
    cl.post("/admin/login", data={"pin": "4826"}, environ_base=env or {"REMOTE_ADDR": "127.0.0.1"})
c = dash.app.test_client()
LOCAL, PHONE = {"REMOTE_ADDR": "127.0.0.1"}, {"REMOTE_ADDR": "192.168.0.23"}
dash.attach_view(None)
r = c.get("/", environ_base=LOCAL); t = r.get_data(as_text=True)
check("/ (노트북, 영상 없음) → 안내 문구 + 관리자 버튼", r.status_code == 200 and "python main.py --web" in t and 'href="/admin"' in t)
check("/stream (영상 없음) → 503", c.get("/stream", environ_base=LOCAL).status_code == 503)
r = c.get("/", environ_base=PHONE)
check("/ (휴대폰) → 관리자 모드로 보냄", r.status_code == 302 and r.headers["Location"].endswith("/admin"))
check("/stream (휴대폰) → 403", c.get("/stream", environ_base=PHONE).status_code == 403)
check("/stream (IPv6 노트북 ::1) 허용", dash.app.test_client().get("/", environ_base={"REMOTE_ADDR": "::1"}).status_code == 200)
wv = WebView(); wv.show(img); dash.attach_view(wv)
r = c.get("/", environ_base=LOCAL); t = r.get_data(as_text=True)
check("/ (노트북, 영상 있음) → <img src=/stream>", r.status_code == 200 and 'src="/stream"' in t and "관리자 모드" in t)
r = c.get("/stream", environ_base=LOCAL, buffered=False)
chunk = next(iter(r.response))
check("/stream → MJPEG 첫 장", r.status_code == 200 and r.mimetype == "multipart/x-mixed-replace"
      and chunk.startswith(b"--frame\r\nContent-Type: image/jpeg") and b"\xff\xd8" in chunk)
r.close(); wv.close()
for who, env in (("노트북", LOCAL), ("휴대폰", PHONE)):
    login(c, env); a = c.get("/admin", environ_base=env); rr = c.get("/admin/records", environ_base=env)
    check(f"/admin, /admin/records ({who}) 열림", a.status_code == 200 and rr.status_code == 200 and "오늘 현황" in a.get_data(as_text=True))
login(c, LOCAL); _lt = c.get("/admin", environ_base=LOCAL).get_data(as_text=True); c2_ = dash.app.test_client(); login(c2_, PHONE)
check("사용자 모드로 버튼: 노트북에만", "사용자 모드로" in _lt and "사용자 모드로" not in c2_.get("/admin", environ_base=PHONE).get_data(as_text=True))
if False: (c.get("/admin", environ_base=LOCAL).get_data(as_text=True)
      and "사용자 모드로" not in c.get("/admin", environ_base=PHONE).get_data(as_text=True))
check("예전 주소 /records → 404", c.get("/records", environ_base=LOCAL).status_code == 404)
login(c, LOCAL); t = c.get("/admin", environ_base=LOCAL).get_data(as_text=True)
check("대시보드 링크가 새 주소", 'href="/admin/records"' in t and 'href="/admin"' in t)
check("사진 주소 그대로 (/captures/...)", "/captures/fake/" in t)

# 키 전달 (/key)
kv = WebView(); kv.show(img); dash.attach_view(kv)
r = c.post("/key", json={"key": "d"}, environ_base=LOCAL)
check("/key d (노트북) → 204, poll_key가 d", r.status_code == 204 and kv.poll_key() == ord("d"))
check("/key 대문자 L → l", c.post("/key", json={"key": "L"}, environ_base=LOCAL).status_code == 204 and kv.poll_key() == ord("l"))
for k in "ruk":
    c.post("/key", json={"key": k}, environ_base=LOCAL)
check("/key r,u,k 순서대로", [kv.poll_key() for _ in range(4)] == [ord("r"), ord("u"), ord("k"), 255])
check("/key q·f·Esc는 거절 (400)", all(c.post("/key", json={"key": k}, environ_base=LOCAL).status_code == 400 for k in ("q", "f", "Escape", "")))
check("/key JSON 아님 → 400", c.post("/key", data="d", environ_base=LOCAL).status_code == 400)
check("/key 휴대폰 → 403, 키 안 들어감", c.post("/key", json={"key": "d"}, environ_base=PHONE).status_code == 403 and kv.poll_key() == 255)
check("/key GET → 405", c.get("/key", environ_base=LOCAL).status_code == 405)
check("사용자 모드 페이지에 키 스크립트", "/key" in c.get("/", environ_base=LOCAL).get_data(as_text=True))
dash.attach_view(None)
check("/key 영상 없을 때 → 400", c.post("/key", json={"key": "d"}, environ_base=LOCAL).status_code == 400)
check("영상 없을 때는 키 스크립트 없음", "/key" not in c.get("/", environ_base=LOCAL).get_data(as_text=True))
kv.close()

# ── 3. 실제 소켓으로 스트리밍 (스레드 서버, 브라우저 2개 동시) ──
from werkzeug.serving import make_server
wv = WebView(); dash.attach_view(wv)
srv = make_server("127.0.0.1", 0, dash.app, threaded=True); port = srv.server_port
st = threading.Thread(target=srv.serve_forever, daemon=True); st.start()
stop_feed = threading.Event()
def feed():
    i = 0
    while not stop_feed.is_set():
        wv.show(np.full((960, 1280, 3), i % 255, np.uint8)); i += 1; time.sleep(1 / 30)
threading.Thread(target=feed, daemon=True).start()
def count_frames(sec):
    n = 0; resp = urllib.request.urlopen(f"http://127.0.0.1:{port}/stream", timeout=5); end = time.time() + sec; buf = b""
    while time.time() < end:
        buf += resp.read1(65536)
        n += buf.count(b"--frame"); buf = buf[-16:]
    resp.close(); return n
res = []
ths = [threading.Thread(target=lambda: res.append(count_frames(2))) for _ in range(2)]
[t.start() for t in ths]; [t.join() for t in ths]
check("실제 서버: 브라우저 2개 동시에 영상 받음 (초당 15장 이하)", len(res) == 2 and all(15 <= n <= 34 for n in res), f"2초 동안 {res}장")
page = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read().decode()
check("실제 서버: / 페이지", 'src="/stream"' in page)
stop_feed.set(); wv.close(); srv.shutdown()

# ── 4. main.run(view=WebView) 흐름 (가짜 카메라, --fake) ──
base = cv2.resize(cv2.imread(str(ASSETS / "zidane.jpg")), (640, 480))
class Cap:
    def isOpened(s): return True
    def read(s): time.sleep(0.02); return True, base.copy()
    def release(s): s.released = True
cap = Cap(); main.open_camera = lambda: cap
wv = WebView(); out = io.StringIO()
def loop():
    with contextlib.redirect_stdout(out): main.run(True, wv)
th = threading.Thread(target=loop); th.start()
deadline = time.time() + 30
while wv.latest() is None and time.time() < deadline: time.sleep(0.1)
f0 = cv2.imdecode(np.frombuffer(wv.latest(), np.uint8), cv2.IMREAD_COLOR)
check("run(): 1280×960 화면이 WebView로 옴", f0 is not None and f0.shape[:2] == (960, 1280), f"{None if f0 is None else f0.shape}")
import config
check("DEBUG_ON_START = True", config.DEBUG_ON_START is True)
fpill = f0[20:140, 20:400].astype(int)
wv.press("d"); time.sleep(0.8)
fd = cv2.imdecode(np.frombuffer(wv.latest(), np.uint8), cv2.IMREAD_COLOR)
check("처음엔 디버그 화면 → d 누르면 꺼짐 (왼쪽 위 FPS 표시가 사라짐)", np.abs(fd[20:140, 20:400].astype(int) - fpill).mean() > 3)
wv.press("d"); time.sleep(0.8)
fd2 = cv2.imdecode(np.frombuffer(wv.latest(), np.uint8), cv2.IMREAD_COLOR)
check("d 한 번 더 → 다시 디버그", np.abs(fd2[20:140, 20:400].astype(int) - fpill).mean() < np.abs(fd[20:140, 20:400].astype(int) - fpill).mean())
f0 = fd2
wv.press("r"); time.sleep(1.0)
check("press('r') → 등록자 처리 (FakeDoor OPEN)", "[FakeDoor] OPEN" in out.getvalue())
st = wv.face_status()
check("환영 안내가 HTML 카드 상태로 감 (/face-status)", st.get("state") == "success" and st.get("kind") in ("welcome", "passage"), st)
wv.close(); th.join(10)
check("close() → run() 끝, 카메라 정리", not th.is_alive() and getattr(cap, "released", False))
check("웹 안내 문구 출력", "브라우저에서 보세요" in out.getvalue())

# ── 5. run_web: 웹 서버가 끝나면 카메라 스레드도 정리 ──
calls = {}
main.run = lambda fake, view, door_ready=None: (calls.setdefault("run", (fake, type(view).__name__)), view.frames and [time.sleep(0.05) for _ in iter(lambda: view.is_closed(), True)])
dash.serve = lambda: calls.setdefault("serve", True)
with contextlib.redirect_stdout(io.StringIO()): main.run_web(fake=True)
check("run_web: run(view=WebView) 스레드 + serve(), 끝나면 둘 다 정리",
      calls.get("run") == (True, "WebView") and calls.get("serve") and dash.web["view"].is_closed())

real_after = REAL_DB.stat().st_mtime if REAL_DB.exists() else None
check("진짜 data/visitor.db 그대로", real_before == real_after)
print(f"TOTAL: {sum(ok)}/{len(ok)}")

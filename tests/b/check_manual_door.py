"""관리자 수동 문 제어: FakeDoor/Door close_door, ManualDoor(임시 DB), /admin/door, run() 연결, .ino CLOSE."""
import contextlib, io, os, sys, tempfile, time, threading
from pathlib import Path
os.environ["YOLO_OFFLINE"] = "True"; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT); sys.path.insert(0, ROOT)   # 어디서 실행해도 프로젝트 폴더 기준
import numpy as np
ok = []
def check(n, c, d=""):
    ok.append(bool(c)); print(f"[{'OK ' if c else 'FAIL'}] {n} {d}")
REAL_DB = Path("data/visitor.db"); real_before = REAL_DB.stat().st_mtime if REAL_DB.exists() else None
from output import door as door_mod
import main
from db import database as db

# ── 1. FakeDoor.close_door ──
door_mod.FAKE_PASS_SEC, door_mod.FAKE_CLOSE_SEC = 0.3, 0.6
ev = []
fd = door_mod.FakeDoor(); fd.on_event(lambda e, v: ev.append((e, v)))
with contextlib.redirect_stdout(io.StringIO()):
    fd.close_door()
check("닫혀 있을 때 close_door → 아무 이벤트 없음", ev == [])
with contextlib.redirect_stdout(io.StringIO()):
    fd.open(5); fd.close_door(); time.sleep(0.8)
check("열린 직후 close_door → open, close(같은 방문)만, 남은 pass·close 취소", ev == [("open", 5), ("close", 5)], f"{ev}")
ev.clear()
with contextlib.redirect_stdout(io.StringIO()):
    fd.open(6); time.sleep(0.8); fd.close_door()
check("저절로 닫힌 뒤 close_door → 추가 이벤트 없음", ev == [("open", 6), ("pass", 6), ("close", 6)], f"{ev}")
with contextlib.redirect_stdout(io.StringIO()): fd.close()

# ── 2. Door.close_door → CLOSE 전송 ──
class FakeSerial:
    def __init__(s): s.sent = []
    def write(s, b): s.sent.append(b)
    def close(s): pass
d = door_mod.Door.__new__(door_mod.Door)
d._write_lock = threading.Lock(); d._ser = FakeSerial(); d._callback = None; d._current_visit = None
check("Door.close_door → 'CLOSE\\n' 전송", d.close_door() is True and d._ser.sent == [b"CLOSE\n"])
d._ser = None
import logging; logging.disable(logging.WARNING)
check("연결 안 됨 → False (오류로 멈추지 않음)", d.close_door() is False)
logging.disable(logging.NOTSET)

# ── 3. ManualDoor + 임시 DB (진짜 DB 함수) ──
import functools
TMP = Path(tempfile.mkdtemp()) / "visitor.db"; db.init_db(TMP)
save_visit = functools.partial(db.save_visit, db_path=TMP)
save_ev = functools.partial(db.save_door_event, db_path=TMP)
approve = functools.partial(db.decide_approval, db_path=TMP)
fd = door_mod.FakeDoor()
m = main.ManualDoor(fd, save_visit, approve)
saver = main.door_event_saver(save_ev)
fd.on_event(lambda e, v: (saver(e, v), m.on_event(e, v)))
check("처음 상태: 신호 없음", m.status() == {"label": "신호 없음", "at": None, "connected": True})
frame = np.full((480, 640, 3), (10, 200, 30), np.uint8); m.remember_frame(frame)
with contextlib.redirect_stdout(io.StringIO()):
    vid = m.open()
v = db.get_visit(vid, db_path=TMP)
check("open → 방문 1건: 인식 불가·승인·'관리자 수동 열기'·사진", v and v["category"] == "unknown" and v["approval_status"] == "approved"
      and v["message"] == "관리자 수동 열기" and v["image_path"], f"{dict(v) if v else v}")
img = TMP.parent / v["image_path"]
import cv2
saved = cv2.imread(str(img)) if img.exists() else None
check("사진 = 그 순간의 카메라 원본", saved is not None and saved.shape == (480, 640, 3) and abs(int(saved[0, 0, 1]) - 200) < 10)
check("상태: 열림 + 시각", m.status()["label"] == "열림" and m.status()["at"])
time.sleep(0.8)
v = db.get_visit(vid, db_path=TMP)
evs = [e["event"] for e in db.get_door_events(vid, db_path=TMP)]
check("문 열림·통과·닫힘이 그 방문에 기록", v["door_opened"] and v["passed_at"] and evs == ["open", "pass", "close"], f"{evs}")
check("상태: 닫힘", m.status()["label"] == "닫힘")
with contextlib.redirect_stdout(io.StringIO()):
    vid2 = m.open(); m.close()
evs2 = [e["event"] for e in db.get_door_events(vid2, db_path=TMP)]
check("열고 바로 닫기 → open, close 기록 (pass 없음)", evs2 == ["open", "close"], f"{evs2}")
m2 = main.ManualDoor(fd, save_visit, approve)
with contextlib.redirect_stdout(io.StringIO()):
    vid3 = m2.open()
check("카메라 화면이 없어도 기록 (검은 화면)", vid3 is not None and db.get_visit(vid3, db_path=TMP)["image_path"])
bad = main.ManualDoor(fd, lambda *a, **k: (_ for _ in ()).throw(RuntimeError("DB 오류")), approve)
logging.disable(logging.CRITICAL)
opened = []
fd2 = door_mod.FakeDoor(); fd2.open = lambda v: opened.append(v)
bad._door = fd2
check("기록 실패 → None, 문 안 엶", bad.open() is None and opened == [])
logging.disable(logging.NOTSET)
class NoConn: connected = False
check("아두이노 연결 안 됨 표시", main.ManualDoor(NoConn(), None, None).status()["label"] == "아두이노 연결 안 됨")
with contextlib.redirect_stdout(io.StringIO()): fd.close()

# ── 4. /admin/door ──
from dashboard import app as dash, set_pin
with contextlib.redirect_stdout(io.StringIO()): dash.prepare(fake=True)
dash.PIN_ABS = tempfile.mkdtemp() + "/pin.txt"; set_pin.save_pin("4826", dash.PIN_ABS)
LOCAL, PHONE = {"REMOTE_ADDR": "127.0.0.1"}, {"REMOTE_ADDR": "192.168.0.23"}
calls = []
class Spy:
    def status(s): return {"label": "닫힘", "at": "14:32:05", "connected": True}
    def open(s): calls.append("open"); return 42
    def close(s): calls.append("close")
dash.attach_door(None)
c = dash.app.test_client(); c.post("/admin/login", data={"pin": "4826"}, environ_base=LOCAL)
t = c.get("/admin", environ_base=LOCAL).get_data(as_text=True)
check("문이 연결 안 됐으면(대시보드만) 패널 없음", "관리자 수동 문 제어" not in t)
check("문 없이 POST → 400", c.post("/admin/door", data={"action": "open"}, environ_base=LOCAL).status_code == 400)
dash.attach_door(Spy())
t = c.get("/admin", environ_base=LOCAL).get_data(as_text=True)
check("패널 제목 '관리자 수동 문 제어' + 버튼 2개 + 상태", "관리자 수동 문 제어" in t and 'value="open"' in t and 'value="close"' in t and "14:32:05" in t)
anon = dash.app.test_client()
r = anon.post("/admin/door", data={"action": "open"}, environ_base=PHONE)
check("PIN 없이 → 번호 입력으로, 문 안 엶", r.status_code == 302 and "/admin/login" in r.headers["Location"] and calls == [])
r = c.post("/admin/door", data={"action": "open"}, environ_base=LOCAL)
check("열기 → open() 1번, ?door=opened", calls == ["open"] and r.headers["Location"].endswith("/admin?door=opened"))
t = c.get("/admin?door=opened", environ_base=LOCAL).get_data(as_text=True)
check("결과 안내 문구", "문을 열었어요" in t and "기록했어요" in t)
r = c.post("/admin/door", data={"action": "close"}, environ_base=LOCAL)
check("닫기 → close() 1번, ?door=closed", calls == ["open", "close"] and r.headers["Location"].endswith("door=closed"))
check("잘못된 action → 400", c.post("/admin/door", data={"action": "boom"}, environ_base=LOCAL).status_code == 400)
check("GET → 405", c.get("/admin/door", environ_base=LOCAL).status_code == 405)
p = dash.app.test_client(); p.post("/admin/login", data={"pin": "4826"}, environ_base=PHONE)
check("휴대폰도 PIN 후 열기 가능", p.post("/admin/door", data={"action": "open"}, environ_base=PHONE).status_code == 302 and calls[-1] == "open")
class Fail(Spy):
    def open(s): return None
dash.attach_door(Fail())
r = c.post("/admin/door", data={"action": "open"}, environ_base=LOCAL)
check("열기 실패 → ?door=failed 안내", r.headers["Location"].endswith("door=failed")
      and "문을 열지 못했어요" in c.get("/admin?door=failed", environ_base=LOCAL).get_data(as_text=True))
check("알 수 없는 ?door= 값은 무시", "문을 열지" not in c.get("/admin?door=<script>", environ_base=LOCAL).get_data(as_text=True))
dash.attach_door(None)

# ── 5. run()에서 웹 서버로 연결 (--fake, 가짜 카메라) ──
import cv2
from ultralytics.utils import ASSETS
base = cv2.resize(cv2.imread(str(ASSETS / "zidane.jpg")), (640, 480))
class Cap:
    def isOpened(s): return True
    def read(s): return True, base.copy()
    def release(s): pass
got = {}
class View:
    n = 20
    def start(s, fullscreen): pass
    def size(s): return None
    def show(s, img, banner=None, scanning=False):
        s.n -= 1
        if s.n == 10:
            with contextlib.redirect_stdout(io.StringIO()) as o: got["vid"] = got["m"].open()
            got["out"] = o.getvalue()
    def poll_key(s, wait_ms=1): return ord("q") if s.n <= 0 else 255
    def is_closed(s): return False
    def toggle_fullscreen(s): pass
    def close(s): pass
main.open_camera = lambda: Cap(); main.USE_ARDUINO = False
with contextlib.redirect_stdout(io.StringIO()):
    main.run(fake=True, view=View(), door_ready=lambda m: got.setdefault("m", m))
check("run(): door_ready로 ManualDoor 전달", isinstance(got.get("m"), main.ManualDoor))
check("--fake에서 수동 열기 → 콘솔 기록 + 가짜 문 OPEN", got.get("vid") and "관리자 수동 열기" in got.get("out", "") and "[FakeDoor] OPEN" in got.get("out", ""), got.get("out", "")[:120])

# ── 6. 아두이노 ──
ino = Path("arduino/door_controller/door_controller.ino").read_text(encoding="utf-8")
check(".ino: CLOSE 명령 + 열려 있을 때만 beginClose", 'strcmp(command, "CLOSE")' in ino and "!isClose" in ino and "beginClose(now);" in ino)
real_after = REAL_DB.stat().st_mtime if REAL_DB.exists() else None
check("진짜 data/visitor.db 그대로", real_before == real_after)
print(f"TOTAL: {sum(ok)}/{len(ok)}")

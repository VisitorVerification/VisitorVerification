"""대시보드가 C의 DB를 읽는지 (임시 DB, data/ 안 건드림). """
import contextlib, io, logging, os, sys, tempfile
from datetime import datetime
from pathlib import Path
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT); sys.path.insert(0, ROOT)   # 어디서 실행해도 프로젝트 폴더 기준
import numpy as np
import config
from common.types import Decision
from db import database as db
from dashboard import app as dash

ok = []
def check(n, c, d=""):
    ok.append(bool(c)); print(f"[{'OK ' if c else 'FAIL'}] {n} {d}")

real_db = Path(dash.DB_ABS); real_before = real_db.stat().st_mtime if real_db.exists() else None
TMP = Path(tempfile.mkdtemp()) / "visitor.db"
err = io.StringIO(); logging.basicConfig(level=logging.INFO, stream=err)

# 빈 DB
dash.data["get_records"], dash.data["get_today_stats"] = dash.open_db(str(TMP))
dash.CAPTURES_ABS = str(TMP.parent / "captures")

import tempfile as _tf
from dashboard import set_pin as _sp
_PIN_DIR = _tf.mkdtemp(); dash.PIN_ABS = _PIN_DIR + "/pin.txt"; _sp.save_pin("4826", dash.PIN_ABS)
def login(cl, env=None):
    cl.post("/admin/login", data={"pin": "4826"}, environ_base=env or {"REMOTE_ADDR": "127.0.0.1"})
c = dash.app.test_client(); login(c)
r = c.get("/admin"); t = r.get_data(as_text=True)
check("empty DB: / 200, no error", r.status_code == 200 and "기록을 불러오지 못했습니다" not in t)

# 기록 넣기 (C의 함수 그대로)
pid = db.register_person("테스트방문자", [[0.1] * 128], model_key="t", db_path=TMP)
frame = np.full((48, 64, 3), (10, 200, 30), np.uint8)
v1 = db.save_visit(Decision("registered", 1, person_id=pid, name="테스트방문자", distance=0.31), "테스트방문자님 환영합니다.", frame, db_path=TMP)
db.save_door_event("open", v1, db_path=TMP); db.save_door_event("pass", v1, db_path=TMP)
db.save_visit(Decision("unregistered", 2, distance=float("inf"), embedding=np.ones(128, np.float32)), "카운터에 가서 문의하세요.", frame, db_path=TMP)
db.save_visit(Decision("unknown", 3), "카운터에 가서 문의하세요.", frame, db_path=TMP)

r = c.get("/admin"); t = r.get_data(as_text=True)
check("/ 200", r.status_code == 200)
check("/ stats: total 3", "3<small>" in t, "")
check("/ shows name and labels", all(s in t for s in ["테스트방문자", "등록자", "미등록자", "인식 불가", "0.31", "열림"]))
check("/ unregistered inf distance shown as '-'", "inf" not in t)

today = datetime.now().strftime("%Y-%m-%d")
cnt = lambda q: c.get("/admin/records" + q).get_data(as_text=True).count('class="badge"')
check("/records all = 3", cnt("") == 3, str(cnt("")))
check("/records category filter", cnt("?category=registered") == 1 and cnt("?category=unknown") == 1)
check("/records date filter (today / other day)", cnt(f"?date={today}") == 3 and cnt("?date=2000-01-01") == 0)
check("/records name filter", cnt("?name=방문자") == 1 and cnt("?name=없는사람") == 0)
check("/records bad input ignored", c.get("/admin/records?category=x&date=abc").status_code == 200 and cnt("?category=x") == 3)

row = db.get_visit(v1, db_path=TMP)
url = "/captures/" + row["image_path"][len("captures/"):]
r = c.get(url)
check("photo served from captures", r.status_code == 200 and r.data == (TMP.parent / row["image_path"]).read_bytes(), url)
check("photo link in page", url in c.get("/admin").get_data(as_text=True))

(TMP.parent / "faces" / "테스트방문자").mkdir(parents=True); (TMP.parent / "faces" / "테스트방문자" / "1.jpg").write_bytes(b"x")
bad = ["/captures/../faces/테스트방문자/1.jpg", "/captures/..%2Ffaces%2F테스트방문자%2F1.jpg", "/captures/../visitor.db",
       "/captures/%2e%2e/visitor.db", "/captures/x.db"]
codes = [c.get(u).status_code for u in bad]
check("faces/ and DB not reachable", all(code == 404 for code in codes), str(codes))

# run(): 성공 / 실패 / --fake
called = []
dash.app.run = lambda **k: called.append(k)
dash.open_db = (lambda real: (lambda db_path=str(TMP): real(db_path)))(dash.open_db)
out = io.StringIO()
with contextlib.redirect_stdout(out): dash.run(fake=False)
check("run(): prints DB location and starts server", "기록 읽는 위치" in out.getvalue() and len(called) == 1)
check("run(): reads real DB functions", c.get("/admin/records").get_data(as_text=True).count('class="badge"') == 3)

called.clear()
dash.open_db = lambda db_path=None: (_ for _ in ()).throw(PermissionError("locked"))
with contextlib.redirect_stdout(io.StringIO()): dash.run(fake=False)
check("DB open failure -> logged, server not started", "DB를 열지 못했습니다" in err.getvalue() and not called)

dash.CAPTURES_ABS = str(TMP.parent / "captures")
real_root = dash.PROJECT_ROOT; dash.PROJECT_ROOT = str(TMP.parent / "proj")   # 예시 사진도 임시 폴더에
out = io.StringIO()
with contextlib.redirect_stdout(out): dash.run(fake=True)
check("--fake: notice, example records (30)", "예시 기록" in out.getvalue() and len(dash.data["get_records"]()) == 30 and called)
dash.PROJECT_ROOT = real_root

after = real_db.stat().st_mtime if real_db.exists() else None
check("real data/visitor.db untouched", after == real_before, str(real_db))
print(f"TOTAL: {sum(ok)}/{len(ok)}")

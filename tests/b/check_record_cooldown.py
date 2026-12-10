"""기록 쿨다운: 등록자 같은 사람은 처음 기록부터 5분에 1건(문 기록은 이어 붙임), 미등록 5분, 화면·문은 매번."""
import contextlib, functools, io, os, sys, tempfile, time
from pathlib import Path
os.environ["YOLO_OFFLINE"] = "True"; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT); sys.path.insert(0, ROOT)   # 어디서 실행해도 프로젝트 폴더 기준
import numpy as np
ok = []
def check(n, c, d=""):
    ok.append(bool(c)); print(f"[{'OK ' if c else 'FAIL'}] {n} {d}")
import config
from common.types import Decision
from output import announce as a, door as door_mod
from db import database as db
import main
REAL_DB = Path("data/visitor.db"); real_before = REAL_DB.stat().st_mtime if REAL_DB.exists() else None

# ── 1. 단위 ──
check("설정: RECORD_COOLDOWN_SEC 300, UNKNOWN_DEDUP_MIN 5", config.RECORD_COOLDOWN_SEC == 300 and config.UNKNOWN_DEDUP_MIN == 5)
a.reset()
check("처음 → None (새 기록)", a.recent_visit(7, 0.0) is None)
a.remember_visit(7, 101, 0.0)
check("299초 → 같은 방문 101", a.recent_visit(7, 299.0) == 101)
check("300초 → None (새 기록)", a.recent_visit(7, 300.0) is None)
check("다른 사람은 따로", a.recent_visit(8, 10.0) is None)
check("person_id 없음 → None", a.recent_visit(None, 1.0) is None)
a.remember_visit(7, 102, 300.0)
check("새로 기록하면 그때부터 다시 5분 (처음 기록 기준)", a.recent_visit(7, 599.0) == 102 and a.recent_visit(7, 600.0) is None)
a.reset(); check("reset() → 지워짐", a.recent_visit(7, 1.0) is None)

# 미등록 5분
a.reset(); a.recent_unknown_embeddings = None
e = np.ones(128, np.float32); U = Decision("unregistered", 1, embedding=e)
a.remember_unregistered_record(U, 0.0)
a._cleanup(240.0)
check("미등록: 같은 얼굴 4분 → 기록 안 함", not a.should_record_unregistered(U))
a._cleanup(301.0)
check("미등록: 5분 지나면 → 기록", a.should_record_unregistered(U))

# ── 2. handle() + 임시 DB + 가짜 문 ──
door_mod.FAKE_PASS_SEC, door_mod.FAKE_CLOSE_SEC = 0.2, 0.4
TMP = Path(tempfile.mkdtemp()) / "visitor.db"; db.init_db(TMP)
pid = db.register_person("테스트방문자", [[0.1] * 128], model_key="t", db_path=TMP)
save_visit = functools.partial(db.save_visit, db_path=TMP)
saver = main.door_event_saver(functools.partial(db.save_door_event, db_path=TMP))
fd = door_mod.FakeDoor(); fd.on_event(saver)
frame = np.full((48, 64, 3), 128, np.uint8)
R = lambda tid: Decision("registered", tid, person_id=pid, name="테스트방문자", distance=0.3)
a.reset()
opens = []
orig_open = fd.open
fd.open = lambda v: (opens.append(v), orig_open(v))
banners = []
with contextlib.redirect_stdout(io.StringIO()):
    for t, tid in ((0.0, 1), (120.0, 1), (200.0, 5), (310.0, 9)):
        banners.append(main.handle(R(tid), frame, t, fd, save_visit, a)[1])
        time.sleep(0.6)
rows = sorted(db.get_records(category="registered", db_path=TMP), key=lambda r: r["id"])
check("0·120·200초 → 기록 1건, 310초 → 새 기록 (총 2건)", len(rows) == 2, f"{[r['id'] for r in rows]}")
check("문은 4번 모두 열림 (올 때마다)", len(opens) == 4 and opens[:3] == [rows[0]["id"]] * 3 and opens[3] == rows[1]["id"], f"{opens}")
check("화면 환영 4번 모두", banners == ["welcome"] * 4)
ev1 = [x["event"] for x in db.get_door_events(rows[0]["id"], db_path=TMP)]
check("첫 기록에 문 기록 3번 이어 붙음 (open·pass·close ×3)", ev1 == ["open", "pass", "close"] * 3, f"{ev1}")
check("통과 시각은 처음 통과 그대로", rows[0]["passed_at"] is not None)
with contextlib.redirect_stdout(io.StringIO()):
    n0 = len(db.get_records(category="registered", db_path=TMP))
    main.handle(R(1), frame, 400.0, fd, save_visit, None)      # --fake처럼 announce 없음 → 매번 기록
    time.sleep(0.5)
check("announce 없이(--fake) 부르면 매번 새 기록", len(db.get_records(category="registered", db_path=TMP)) == n0 + 1)
with contextlib.redirect_stdout(io.StringIO()): fd.close()
real_after = REAL_DB.stat().st_mtime if REAL_DB.exists() else None
check("진짜 data/visitor.db 그대로", real_before == real_after)
print(f"TOTAL: {sum(ok)}/{len(ok)}")

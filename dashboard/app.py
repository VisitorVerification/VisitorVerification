import argparse
import functools
import logging
import math
import os
import random
import re
import threading
import time
from datetime import datetime, timedelta

from flask import (Flask, Response, abort, jsonify, redirect, render_template, request, send_from_directory, session,
                   url_for)
from werkzeug.security import check_password_hash

from config import (ADMIN_IDLE_MIN, ADMIN_PIN_FILE, CAPTURES_DIR, DASHBOARD_HOST, DASHBOARD_PORT, DATA_DIR,
                    DB_PATH, PIN_LOCK_SEC, PIN_MAX_TRIES, WEB_STREAM_FPS)

log = logging.getLogger("dashboard")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAPTURES_ABS = os.path.join(PROJECT_ROOT, CAPTURES_DIR)   # 이 폴더만 주소로 공개 (5.7절)
DB_ABS = os.path.join(PROJECT_ROOT, DB_PATH)              # main.py를 프로젝트 폴더에서 켰을 때와 같은 DB
PIN_ABS = os.path.join(PROJECT_ROOT, ADMIN_PIN_FILE)      # 관리자 PIN 해시 (dashboard/set_pin.py가 만듦)
IMAGE_EXTS = (".jpg", ".jpeg", ".png")

RECENT_LIMIT = 10      # / 최근 기록 수
RECORDS_LIMIT = 200    # /records 최대 건수

CATEGORY_LABELS = {"registered": "등록자", "unregistered": "미등록자", "unknown": "인식 불가"}
APPROVAL_LABELS = {"auto": "자동 통과", "counter": "카운터 안내", "pending": "승인 대기",
                   "approved": "승인", "rejected": "거절", "expired": "미처리"}

LOCAL_ADDRS = {"127.0.0.1", "::1"}   # 노트북 자신. 사용자 모드(얼굴 영상)는 여기서만 열림

app = Flask(__name__)
# 로그인 기억(세션 쿠키)에 서명하는 열쇠. 켤 때마다 새로 만들므로 프로그램을 다시 켜면 모두 로그아웃
app.secret_key = os.urandom(32)
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")

# 조회 함수 (3.5절 C의 함수 형태). run()에서 실제 함수나 가짜 함수로 채운다
data = {"get_records": None, "get_today_stats": None}

# 사용자 모드 영상: main.py --web이 output.web_view.WebView를 넣는다. 대시보드만 따로 켜면 None
web = {"view": None, "door": None}   # door: main.ManualDoor (관리자 수동 문 제어)


def attach_view(view) -> None:
    """main.py --web: 사용자 모드(/)와 영상(/stream)이 보여 줄 WebView를 연결한다."""
    web["view"] = view


def attach_door(door) -> None:
    """main.py --web: 관리자 수동 문 제어 버튼이 쓸 문 (main.ManualDoor). 대시보드만 따로 켜면 None."""
    web["door"] = door


def is_local() -> bool:
    return request.remote_addr in LOCAL_ADDRS


def laptop_only(view_func):
    """노트북에서 연 요청만 통과. 같은 와이파이의 다른 기기는 403 (얼굴 영상 보호)."""
    @functools.wraps(view_func)
    def wrapper(*args, **kwargs):
        if not is_local():
            abort(403)
        return view_func(*args, **kwargs)
    return wrapper


# ── 관리자 PIN (3단계) ──

_fails: dict[str, tuple[int, float]] = {}   # 기기 주소 → (틀린 횟수, 이 시각까지 입력 막힘)
_fails_lock = threading.Lock()


def locked_seconds(ip: str) -> int:
    """이 기기가 막혀 있으면 남은 초 (올림), 아니면 0."""
    with _fails_lock:
        _, until = _fails.get(ip, (0, 0.0))
    left = until - time.time()
    return math.ceil(left) if left > 0 else 0


def record_fail(ip: str) -> int:
    """틀림 1회 기록. 남은 기회를 돌려준다 (0이면 방금 막힘)."""
    with _fails_lock:
        count, _ = _fails.get(ip, (0, 0.0))
        count += 1
        if count >= PIN_MAX_TRIES:
            _fails[ip] = (0, time.time() + PIN_LOCK_SEC)
            return 0
        _fails[ip] = (count, 0.0)
        return PIN_MAX_TRIES - count


def clear_fails(ip: str) -> None:
    with _fails_lock:
        _fails.pop(ip, None)


def pin_is_set() -> bool:
    return os.path.isfile(PIN_ABS)


def check_pin(pin: str) -> bool:
    """입력한 번호를 저장된 해시와 비교. PIN 파일이 없거나 읽을 수 없으면 아무도 통과하지 못함."""
    try:
        with open(PIN_ABS, encoding="ascii") as f:
            saved = f.read().strip()
    except OSError:
        return False
    try:
        return bool(saved) and check_password_hash(saved, pin)
    except ValueError:            # 파일 내용이 해시 형식이 아님
        log.error("관리자 PIN 파일 형식이 잘못되었습니다: %s (python -m dashboard.set_pin으로 다시 정하세요)", PIN_ABS)
        return False


def logged_in() -> bool:
    """PIN을 맞혔고, 마지막 활동 뒤 ADMIN_IDLE_MIN분이 안 지났으면 True. 지났으면 로그아웃시킨다."""
    if not session.get("admin"):
        return False
    if time.time() - session.get("seen", 0) > ADMIN_IDLE_MIN * 60:
        session.clear()
        return False
    return True


def admin_required(view_func):
    """로그인한 관리자에게 화면을 보여 주고 마지막 활동 시간을 기록한다."""
    @functools.wraps(view_func)
    def wrapper(*args, **kwargs):
        if not logged_in():
            return redirect(url_for("admin_login", next=request.full_path.rstrip("?")))
        session["seen"] = time.time()
        return view_func(*args, **kwargs)
    return wrapper


def safe_next(target: str | None) -> str:
    """로그인 뒤 돌아갈 곳. 우리 관리자 주소만 허용 (다른 사이트로 보내는 주소는 무시)."""
    if (target and target.startswith("/admin") and not target.startswith("/admin/login")
            and "//" not in target and "\\" not in target):
        return target
    return url_for("index")


# ── 가짜 조회 함수 (--fake에서만): 예시 기록으로 화면을 확인할 때 쓴다. 진짜 DB는 읽지 않음 ──

def _make_fake_records() -> list[dict]:
    """visits 테이블(3.7절) 컬럼 이름을 키로 쓰는 예시 기록. 오늘·어제·그제."""
    rng = random.Random(0)
    names = ["김성민", "김동진", "정재열"]
    records = []
    now = datetime.now().replace(microsecond=0)
    midnight = now.replace(hour=0, minute=0, second=0)
    for i in range(1, 31):
        days_ago = (30 - i) // 12            # 오늘 12건, 어제 12건, 그제 6건
        if days_ago == 0:                    # 오늘: 자정부터 지금 사이
            visited = midnight + timedelta(seconds=rng.randint(0, max(int((now - midnight).total_seconds()), 1)))
        else:                                # 지난 날: 9시~18시 사이
            visited = midnight - timedelta(days=days_ago) + timedelta(seconds=rng.randint(9 * 3600, 18 * 3600))
        category = rng.choice(["registered", "registered", "unregistered", "unknown"])
        registered = category == "registered"
        name = rng.choice(names) if registered else None
        opened = 1 if registered else 0
        records.append({
            "id": i,
            "visited_at": visited.strftime("%Y-%m-%d %H:%M:%S"),
            "category": category,
            "person_id": names.index(name) + 1 if name else None,
            "person_name": name,
            "face_distance": round(rng.uniform(0.2, 0.45) if registered else rng.uniform(0.55, 0.9), 3)
                             if category != "unknown" else None,
            "message": f"{name}님 환영합니다." if registered else "카운터에 가서 문의하세요.",
            "image_path": f"captures/fake/{i}.jpg",   # 예시 사진은 이 폴더에만 (실제 사진과 안 섞임)
            "approval_status": "auto" if registered else "counter",
            "decided_at": None,
            "door_opened": opened,
            "passed_at": (visited + timedelta(seconds=4)).strftime("%Y-%m-%d %H:%M:%S") if opened else None,
        })
    return records


_FAKE_RECORDS: list[dict] = []


def fake_get_records(category: str | None = None, date: str | None = None,
                     name: str | None = None, limit: int = 200) -> list[dict]:
    rows = [r for r in _FAKE_RECORDS
            if (not category or r["category"] == category)
            and (not date or r["visited_at"].startswith(date))
            and (not name or (r["person_name"] and name in r["person_name"]))]
    rows.sort(key=lambda r: r["visited_at"], reverse=True)
    return [dict(r) for r in rows[:limit]]


def fake_get_today_stats() -> dict:
    today = datetime.now().strftime("%Y-%m-%d")
    rows = [r for r in _FAKE_RECORDS if r["visited_at"].startswith(today)]
    stats = {"total": len(rows), "registered": 0, "unregistered": 0, "unknown": 0}
    for r in rows:
        stats[r["category"]] += 1
    return stats


def make_fake_captures() -> None:
    """가짜 기록의 사진 파일을 data/captures/에 만든다 (.gitignore라 GitHub에 안 올라감)."""
    import cv2
    import numpy as np
    from common.imageio import imwrite_unicode

    colors = {"registered": (67, 160, 46), "unregistered": (47, 47, 211), "unknown": (97, 97, 97)}
    for r in _FAKE_RECORDS:
        path = os.path.join(PROJECT_ROOT, DATA_DIR, r["image_path"])
        if os.path.exists(path):
            continue
        img = np.full((240, 320, 3), colors[r["category"]], dtype=np.uint8)
        cv2.putText(img, f"VISIT {r['id']}", (60, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        imwrite_unicode(path, img)


# ── 화면 ──

def image_url(image_path: str | None) -> str | None:
    """DB의 image_path(captures/...)를 /captures/ 주소로 바꾼다. captures/ 밖이면 None."""
    if not image_path or not image_path.startswith("captures/"):
        return None
    return url_for("captures", filename=image_path[len("captures/"):])


@app.context_processor
def helpers():
    return {"category_label": lambda c: CATEGORY_LABELS.get(c, c),
            "approval_label": lambda a: APPROVAL_LABELS.get(a, a or "-"),
            "image_url": image_url,
            "is_local": is_local}


# ── 사용자 모드 (노트북에서만) ──

@app.route("/")
def user_mode():
    """전체 화면 카메라 영상 + 안내 카드 (main.py가 그린 화면 그대로) + 오른쪽 위 관리자 모드 버튼.
    다른 기기(휴대폰)에서 열면 영상 대신 관리자 모드로 보낸다."""
    if not is_local():
        return redirect(url_for("index"))
    session.clear()   # 노트북에서 사용자 모드로 돌아오면 관리자 로그아웃 (방문자가 관리자 모드를 눌러도 다시 PIN)
    return render_template("user.html", live=web["view"] is not None)


@app.route("/stream")
@laptop_only
def stream():
    """MJPEG: JPEG를 계속 이어 보내 <img> 하나가 동영상처럼 보이게 한다."""
    view = web["view"]
    if view is None:
        abort(503)

    def generate():
        for jpeg in view.frames(WEB_STREAM_FPS):
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame",
                    headers={"Cache-Control": "no-store"})


@app.route("/face-status")
@laptop_only
def face_status():
    view = web["view"]
    response = jsonify(view.face_status() if view is not None else {"state": "offline"})
    response.headers["Cache-Control"] = "no-store"
    return response


# 브라우저에서 받는 키 (예전 OpenCV 창의 키와 같은 뜻). q(종료)·f(전체 화면)는 받지 않음
WEB_KEYS = {"d", "l", "r", "u", "k"}   # 디버그, 등록 얼굴 다시 불러오기, 가짜 판정(--fake에서만)


@app.route("/key", methods=["POST"])
@laptop_only
def press_key():
    """노트북 브라우저에서 누른 키를 main.py로 넘긴다 (WebView.poll_key()가 받음)."""
    view = web["view"]
    key = str((request.get_json(silent=True) or {}).get("key", "")).lower()
    if view is None or key not in WEB_KEYS:
        abort(400)
    view.press(key)
    return ("", 204)


# ── 관리자 모드 (대시보드): 노트북·휴대폰 모두 PIN을 맞혀야 열림 ──

@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    ip = request.remote_addr or ""
    target = safe_next(request.args.get("next"))
    if request.method == "GET" and logged_in():
        return redirect(target)

    message = None
    if not pin_is_set():
        message = "관리자 PIN이 아직 없어요. 노트북에서 python -m dashboard.set_pin 을 실행해 주세요."
    elif request.method == "POST":
        wait = locked_seconds(ip)
        if wait:
            message = f"{PIN_MAX_TRIES}번 틀려서 {wait}초 동안 입력할 수 없어요."
        elif check_pin(request.form.get("pin", "")):
            clear_fails(ip)
            session.clear()
            session["admin"] = True
            session["seen"] = time.time()
            log.info("관리자 로그인 (%s)", ip)
            return redirect(target)
        else:
            left = record_fail(ip)
            log.warning("관리자 PIN 틀림 (%s)", ip)
            message = (f"번호가 맞지 않아요. (남은 기회 {left}번)" if left
                       else f"{PIN_MAX_TRIES}번 틀려서 {PIN_LOCK_SEC}초 동안 입력할 수 없어요.")
    elif request.args.get("next"):
        return render_template("admin_login.html", message="관리자 번호를 입력해 주세요.", notice=True,
                               pin_set=True)
    return render_template("admin_login.html", message=message, notice=False, pin_set=pin_is_set())


@app.route("/admin/logout", methods=["POST"])
def admin_logout():
    """로그아웃. 노트북에서 '사용자 모드로'를 누르면 로그아웃하고 사용자 모드로 간다."""
    session.clear()
    if request.form.get("to") == "user" and is_local():
        return redirect(url_for("user_mode"))
    return redirect(url_for("admin_login"))


@app.route("/admin")
@admin_required
def index():
    error = None
    stats = {"total": 0, "registered": 0, "unregistered": 0, "unknown": 0}
    recent = []
    try:
        stats = data["get_today_stats"]()
        recent = data["get_records"](limit=RECENT_LIMIT)
    except Exception:
        log.exception("오늘 현황을 불러오지 못했습니다")
        error = "기록을 불러오지 못했습니다."
    door = web["door"]
    return render_template("index.html", stats=stats, recent=recent, error=error,
                           today=datetime.now().strftime("%Y-%m-%d"),
                           door=door.status() if door is not None else None,
                           door_notice=DOOR_NOTICES.get(request.args.get("door")))


# 관리자 수동 문 제어 결과 안내 (?door=…)
DOOR_NOTICES = {
    "opened": "문을 열었어요. '관리자 수동 열기'로 기록했어요.",
    "closed": "문을 닫으라고 보냈어요.",
    "failed": "문을 열지 못했어요. 기록 저장이나 아두이노 연결을 확인해 주세요.",
}


@app.route("/admin/door", methods=["POST"])
@admin_required
def door_control():
    """관리자 수동 문 제어: action=open(수동 방문 기록 + 문 열기) / close(아두이노 CLOSE). PIN을 맞힌 사람만."""
    door = web["door"]
    action = request.form.get("action")
    if door is None or action not in ("open", "close"):
        abort(400)
    if action == "open":
        visit_id = door.open()
        log.info("관리자 수동 열기 (%s): 방문 %s", request.remote_addr, visit_id)
        result = "opened" if visit_id is not None else "failed"
    else:
        door.close()
        log.info("관리자 수동 닫기 (%s)", request.remote_addr)
        result = "closed"
    return redirect(url_for("index", door=result))


@app.route("/admin/records")
@admin_required
def records():
    category = request.args.get("category") or None
    if category not in CATEGORY_LABELS:
        category = None
    date = request.args.get("date") or None
    if date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        date = None
    name = (request.args.get("name") or "").strip() or None

    error = None
    rows = []
    try:
        rows = data["get_records"](category=category, date=date, name=name, limit=RECORDS_LIMIT)
    except Exception:
        log.exception("기록을 불러오지 못했습니다")
        error = "기록을 불러오지 못했습니다."
    return render_template("records.html", rows=rows, error=error, labels=CATEGORY_LABELS,
                           category=category or "", date=date or "", name=name or "", limit=RECORDS_LIMIT)


@app.route("/captures/<path:filename>")
def captures(filename: str):
    """방문 사진만 보여준다 (PIN을 맞힌 사람만). captures/ 밖(등록 얼굴, DB)은 절대 열리지 않는다.
    사진은 화면에 딸려 오는 요청이라 '활동'으로 치지 않는다."""
    if not logged_in():
        abort(403)
    if not filename.lower().endswith(IMAGE_EXTS):
        abort(404)
    return send_from_directory(CAPTURES_ABS, filename)   # ../ 같은 경로 탈출은 404


def open_db(db_path: str = DB_ABS) -> tuple:
    """C의 DB를 준비하고 (get_records, get_today_stats)를 돌려준다. 실패하면 예외를 그대로 올린다."""
    from db import database as db
    db.init_db(db_path)
    return (functools.partial(db.get_records, db_path=db_path),
            functools.partial(db.get_today_stats, db_path=db_path))


def prepare(fake: bool) -> bool:
    """조회 함수를 채운다 (진짜 DB 또는 예시 기록). 실패하면 False."""
    if fake:
        _FAKE_RECORDS[:] = _make_fake_records()
        make_fake_captures()
        data["get_records"], data["get_today_stats"] = fake_get_records, fake_get_today_stats
        print("※ --fake: 예시 기록을 보여 줍니다 (진짜 DB는 읽지 않음).")
        return True
    try:
        data["get_records"], data["get_today_stats"] = open_db()
    except Exception:
        log.exception("DB를 열지 못했습니다 (data/ 폴더 확인)")
        return False
    print(f"기록 읽는 위치: {DB_ABS}")
    return True


def serve() -> None:
    """웹 서버를 켠다 (Ctrl+C로 끌 때까지). 영상을 보는 브라우저마다 스레드 하나."""
    print(f"사용자 모드: http://127.0.0.1:{DASHBOARD_PORT}/  (노트북에서만)")
    print(f"관리자 모드: http://127.0.0.1:{DASHBOARD_PORT}/admin  "
          f"(같은 와이파이 휴대폰은 http://<노트북 IPv4>:{DASHBOARD_PORT}/admin)")
    app.run(host=DASHBOARD_HOST, port=DASHBOARD_PORT, debug=False, threaded=True, use_reloader=False)


def run(fake: bool) -> None:
    """대시보드만 따로 켤 때 (카메라 없이). 사용자 모드는 'python main.py --web'으로."""
    if prepare(fake):
        serve()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="방문 기록 대시보드")
    parser.add_argument("--fake", action="store_true", help="진짜 DB 대신 예시 기록으로 화면 확인")
    run(fake=parser.parse_args().fake)


if __name__ == "__main__":
    main()

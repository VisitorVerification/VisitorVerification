import argparse
import functools
import itertools
import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from common.types import Decision
from config import (CAMERA_INDEX, DB_PATH, DEBUG_ON_START, FACE_INTERVAL, FRAME_HEIGHT, FRAME_WIDTH,
                    MESSAGE_SEC, MIRROR, MSG_COUNTER, MSG_FACE_HINT, MSG_PASSAGE, MSG_WELCOME, SERIAL_BAUD, SERIAL_PORT,
                    USE_ARDUINO, WELCOME_SEC, WINDOW_NAME)
from output import door as door_module
from output.display import draw_debug, mirror, setup_window, show_message, toggle_fullscreen
from vision import detector

HINT_SEC = 1           # 얼굴 안내 배너는 안내가 필요한 동안 1초씩 늘린다 (계획서 5.5절)
DISPLAY_MAX_SCALE = 3.0   # 화면용으로 키울 때 최대 배율 (640×480 → 전체 화면)
COUNTER_SUB = {           # 안내 카드의 작은 보조 문구 (판정 종류별). 기록(DB)에는 제목 문구만 저장
    "registered": "문이 열립니다",
    "unregistered": "등록되지 않은 방문자예요",
    "unknown": "얼굴을 확인하지 못했어요",
}

log = logging.getLogger("main")


# ── 가짜 함수: --fake에서만 쓴다 (판정은 키보드, 기록은 콘솔 출력. 진짜 DB에는 저장하지 않음) ──

_fake_visit_ids = itertools.count(1)

# 키보드 가짜 판정: r 등록자 "테스트" / u 미등록자 / k 인식 불가
FAKE_KEYS = {ord("r"): "registered", ord("u"): "unregistered", ord("k"): "unknown"}
FAKE_NAME = "테스트"


def fake_save_visit(decision: Decision, message: str, frame, approval_status: str | None = None) -> int:
    """C의 save_visit() 대신: 콘솔에 출력하고 번호를 1씩 늘려 돌려준다."""
    visit_id = next(_fake_visit_ids)
    print(f"[FakeDB] save_visit #{visit_id} {decision.category} "
          f"(name={decision.name}, track={decision.track_id}) \"{message}\"")
    return visit_id


def fake_save_door_event(event: str, visit_id: int | None) -> None:
    """C의 save_door_event() 대신: 콘솔에 출력한다."""
    print(f"[FakeDB] save_door_event {event} (visit {visit_id})")


def fake_decision(key: int, people: list) -> Decision:
    """A의 vote() 대신: 키보드로 판정을 만든다. 화면에 사람이 있으면 첫 번째 사람의 추적 번호를 쓴다."""
    category = FAKE_KEYS[key]
    track_id = people[0].track_id if people else 0
    if category == "registered":
        return Decision(category, track_id, name=FAKE_NAME)
    return Decision(category, track_id)


# ── 메인 루프 ──

def open_camera() -> cv2.VideoCapture:
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    return cap


def window_size() -> tuple[int, int] | None:
    """안내 창에서 그림이 보이는 영역의 (가로, 세로). 알 수 없으면 None."""
    try:
        _, _, w, h = cv2.getWindowImageRect(WINDOW_NAME)
    except cv2.error:
        return None
    return (w, h) if w > 0 and h > 0 else None


def display_scale(shape, target: tuple[int, int] | None) -> float:
    """화면용으로 키울 배율 (비율 유지, 최대 DISPLAY_MAX_SCALE). 거의 같은 크기면 1.0.
    640×480을 OpenCV 창이 늘리면 안내 글자까지 흐려지므로, 화면 그림만 이 배율로 먼저 키우고 그 위에 그린다.
    인식·기록은 원본 frame을 그대로 쓰므로 판정에는 영향이 없다."""
    if not target:
        return 1.0
    h, w = shape[:2]
    scale = min(target[0] / w, target[1] / h, DISPLAY_MAX_SCALE)
    return scale if scale > 1.05 else 1.0


class WindowView:
    """만든 화면을 OpenCV 창에 보여 준다 (기존 방식). 웹 화면도 같은 메서드를 가진다.

    run()은 화면을 만들기만 하고, 보여 주기·키 입력·창 닫힘 확인은 이 객체에 맡긴다."""

    def start(self, fullscreen: bool) -> None:
        setup_window(fullscreen=fullscreen)

    def size(self) -> tuple[int, int] | None:
        """그림이 보이는 영역의 (가로, 세로). 화면용으로 키울 배율을 정할 때 쓴다."""
        return window_size()

    def show(self, image, banner=None, scanning: bool = False) -> None:
        if banner:
            kind = "welcome" if banner[1] == "passage" else banner[1]
            image = show_message(image, banner[0], kind, sub=banner[3],
                                 turn=banner[4] if len(banner) > 4 else None)
        cv2.imshow(WINDOW_NAME, image)

    def poll_key(self, wait_ms: int = 1) -> int:
        """눌린 키 (없으면 255)."""
        return cv2.waitKey(wait_ms) & 0xFF

    def is_closed(self) -> bool:
        """창 닫기 버튼을 눌렀으면 True."""
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1

    def toggle_fullscreen(self) -> None:
        toggle_fullscreen()

    def close(self) -> None:
        cv2.destroyAllWindows()


def make_door():
    """USE_ARDUINO면 Door, 아니면 FakeDoor."""
    if USE_ARDUINO:
        if hasattr(door_module, "Door"):
            return door_module.Door(SERIAL_PORT, SERIAL_BAUD)
        log.warning("Door가 아직 없어서 FakeDoor를 씁니다.")
    return door_module.FakeDoor()


def handle(decision: Decision, frame, now: float, door, save_visit, announce=None) -> tuple[str, str, float, str | None]:
    """확정된 판정으로 기록·문 명령을 하고, 띄울 배너 (문구, 종류, 끝나는 시각, 보조 문구)를 돌려준다."""
    if decision.category == "registered":
        message = MSG_WELCOME.format(name=decision.name)
        # 기록 쿨다운: 같은 사람이 처음 기록부터 5분 안에 다시 오면 새 기록 없이 그 방문에 문 기록을 이어 붙인다.
        # 화면 안내·문 열기는 올 때마다 한다.
        visit_id = announce.recent_visit(decision.person_id, now) if announce is not None else None
        if visit_id is None:
            visit_id = save_visit(decision, message, frame)
            if announce is not None:
                announce.remember_visit(decision.person_id, visit_id, now)
        door.open(visit_id)
        return (message, "welcome", now + WELCOME_SEC, COUNTER_SUB["registered"])
    # "unregistered" 또는 "unknown"
    message = MSG_COUNTER
    check_duplicate = decision.category == "unregistered" and announce is not None
    if not check_duplicate or announce.should_record_unregistered(decision):
        try:
            save_visit(decision, message, frame)
        except Exception:
            log.exception("카운터 안내 방문 기록 저장 실패 (%s)", decision.category)
        else:
            if check_duplicate:
                announce.remember_unregistered_record(decision, now)
    door.deny()
    return (message, "counter", now + MESSAGE_SEC, COUNTER_SUB.get(decision.category))


def recognize_people(frame, people: list, now: float, results: dict, face, judge, announce,
                     verdicts: dict[int, str]) -> list:
    """사람마다 얼굴을 판정하고 화면에 안내할 결과를 돌려준다."""
    decisions = []
    for person in people:
        try:
            result = face.recognize(frame, person)
            results[person.track_id] = result
            decision = judge.vote(person.track_id, result, now)
            if decision:
                verdicts[person.track_id] = decision.category
                if announce.should_announce(decision, now):
                    decisions.append(decision)
        except Exception:
            log.exception("얼굴 인식 중 오류 (추적 번호 %s)", person.track_id)
    return decisions


def needs_hint(people: list, now: float, judge) -> bool:
    """화면의 누군가가 얼굴 안내가 필요하면 True."""
    try:
        return any(judge.needs_face_hint(p.track_id, now) for p in people)
    except Exception:
        log.exception("얼굴 안내 확인 중 오류")
        return False


def turn_statuses(people: list, now: float, judge) -> dict:
    """A의 고개 돌리기 확인(사진 대기 대책): 대기 중인 사람의 {추적 번호: judge.turn_status() 결과}."""
    out = {}
    if judge is None:
        return out
    try:
        for p in people:
            status = judge.turn_status(p.track_id, now)
            if status:
                out[p.track_id] = status
    except Exception:
        log.exception("고개 돌리기 안내 확인 중 오류")
    return out


def reload_faces(face, announce) -> None:
    """l 키: 등록 얼굴을 다시 불러오고 쿨다운 기억을 지운다. 실패해도 이전 얼굴로 계속."""
    try:
        face.reload_known_faces()
        announce.reset()
        print("등록 얼굴을 다시 불러오고 쿨다운을 초기화했습니다.")
    except Exception:
        log.exception("등록 얼굴을 다시 불러오지 못했습니다 (이전 등록 얼굴로 계속)")


def open_db():
    """C의 DB를 준비하고 (save_visit, save_door_event, recent_unknown_embeddings)를 돌려준다.
    DB 경로는 A의 등록 얼굴과 같은 config.DB_PATH. 실패하면 예외를 그대로 올린다."""
    from db import database as db
    db.init_db(DB_PATH)
    return (functools.partial(db.save_visit, db_path=DB_PATH),
            functools.partial(db.save_door_event, db_path=DB_PATH),
            functools.partial(db.recent_unknown_embeddings, db_path=DB_PATH))


def door_event_saver(save_door_event):
    """문 이벤트 콜백. 다른 스레드(타이머·시리얼 수신)에서도 불리므로 오류는 여기서 로그로 남긴다."""
    def on_event(event: str, visit_id: int | None) -> None:
        try:
            save_door_event(event, visit_id)
        except Exception:
            log.exception("문 이벤트 기록 중 오류: %s (visit %s)", event, visit_id)
    return on_event


MSG_MANUAL_OPEN = "관리자 수동 열기"
DOOR_LABELS = {"open": "열림", "pass": "통과", "close": "닫힘"}


class ManualDoor:
    """관리자 수동 문 제어 (--web의 관리자 모드 버튼). 웹 서버 스레드에서 불린다.

    열기: 그 순간의 카메라 원본 화면을 사진으로 '관리자 수동 열기' 방문을 만들고(승인 상태), 그 번호로 문을 연다.
          → 열림·통과·닫힘이 그 방문에 기록된다 (C의 DB 규칙: 승인된 방문만 열림 기록 가능).
    닫기: 아두이노 CLOSE (열려 있을 때만 닫힘).
    """

    def __init__(self, door, save_visit, approve) -> None:
        self._door = door
        self._save_visit = save_visit
        self._approve = approve              # approve(visit_id, True) → 승인 성공이면 True
        self._lock = threading.Lock()
        self._frame = None                   # 가장 최근 카메라 원본 (거울·안내가 그려지기 전)
        self._state: tuple[str, str] | None = None   # (열림/통과/닫힘, "HH:MM:SS")

    def remember_frame(self, frame) -> None:
        with self._lock:
            self._frame = frame

    def on_event(self, event: str, visit_id: int | None) -> None:
        if event in DOOR_LABELS:
            with self._lock:
                self._state = (DOOR_LABELS[event], time.strftime("%H:%M:%S"))

    def status(self) -> dict:
        """화면 표시용: {"label": 상태, "at": 시각 또는 None, "connected": 아두이노 연결 여부}."""
        with self._lock:
            state = self._state
        connected = getattr(self._door, "connected", True)   # FakeDoor는 항상 연결된 것으로
        if not connected:
            return {"label": "아두이노 연결 안 됨", "at": None, "connected": False}
        if state is None:
            return {"label": "신호 없음", "at": None, "connected": True}
        return {"label": state[0], "at": state[1], "connected": True}

    def open(self) -> int | None:
        """수동 방문을 만들고 문을 연다. 방문 번호, 실패하면 None (로그를 남김)."""
        with self._lock:
            frame = self._frame
        if frame is None:                    # 카메라 화면이 아직 없으면 검은 화면에 글자
            frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), np.uint8)
            cv2.putText(frame, "NO CAMERA", (20, FRAME_HEIGHT // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (255, 255, 255), 2)
        try:
            visit_id = self._save_visit(Decision("unknown", 0), MSG_MANUAL_OPEN, frame,
                                        approval_status="pending")
            if not self._approve(visit_id, True):
                log.error("수동 열기 방문 %s를 승인하지 못했습니다", visit_id)
                return None
        except Exception:
            log.exception("수동 열기 방문 기록 실패")
            return None
        self._door.open(visit_id)
        return visit_id

    def close(self) -> None:
        self._door.close_door()


def run(fake: bool, view=None, door_ready=None) -> None:
    """메인 루프. view: 화면을 보여 줄 곳 (없으면 OpenCV 창 = WindowView).
    door_ready: --web에서 관리자 수동 문 제어(ManualDoor)를 웹 서버에 넘겨줄 함수."""
    view = view or WindowView()
    face = judge = announce = None
    if fake:
        save_visit, save_door_event = fake_save_visit, fake_save_door_event
        print("※ --fake: 기록은 콘솔에만 출력하고 DB에는 저장하지 않습니다.")
    else:
        from output import announce
        from vision import face, judge
        try:
            face.init_recognizer()
        except Exception:
            log.exception("얼굴 인식 모델을 불러오지 못했습니다 (models/ 폴더 확인)")
            return
        try:
            save_visit, save_door_event, announce.recent_unknown_embeddings = open_db()
        except Exception:
            log.exception("DB를 열지 못했습니다 (data/ 폴더 확인)")
            return
        print(f"기록 저장 위치: {Path(DB_PATH).resolve()}")

    door = make_door()
    if fake:
        approve = lambda visit_id, approved: True       # --fake: DB 없음 (콘솔에만 출력)
    else:
        from db import database as db
        approve = functools.partial(db.decide_approval, db_path=DB_PATH)
    manual = ManualDoor(door, save_visit, approve)
    saver = door_event_saver(save_door_event)

    def on_door_event(event: str, visit_id: int | None) -> None:
        saver(event, visit_id)
        manual.on_event(event, visit_id)

    door.on_event(on_door_event)
    if door_ready:
        door_ready(manual)
    cap = open_camera()
    if not cap.isOpened():
        log.error("카메라를 열 수 없습니다 (CAMERA_INDEX=%s)", CAMERA_INDEX)
        door.close()
        return

    view.start(fullscreen=not fake)   # --fake는 창 모드로 시작, f로 전환
    if not isinstance(view, WindowView):
        print("카메라 처리를 시작했습니다. 화면은 브라우저에서 보세요.")
        if fake:
            print("브라우저 키: r 등록자 / u 미등록자 / k 인식 불가 / d 디버그 (종료는 이 창에서 Ctrl+C)")
        else:
            print("브라우저 키: l 등록 얼굴 다시 불러오기 / d 디버그 (종료는 이 창에서 Ctrl+C)")
    elif fake:
        print("키: r 등록자 / u 미등록자 / k 인식 불가 / f 전체 화면 / d 디버그 / q·Esc 종료")
    else:
        print("키: l 등록 얼굴 다시 불러오기 / f 전체 화면 / d 디버그 / q·Esc 종료")

    banner = None          # (문구, 종류, 끝나는 시각, 보조 문구, 고개 돌리기 정보)
    welcome_track = None
    unregistered_track = None
    turning = {}           # 고개 돌리기 대기 중인 {추적 번호: judge.turn_status()}
    debug = DEBUG_ON_START     # 처음부터 디버그 화면 (일반 사용자에게도 보여 줌). d 키로 끄고 켬
    people = []
    results = {}           # 추적 번호 → 최근 인식 결과 (디버그 표시용)
    verdicts: dict[int, str] = {}   # 추적 번호 → 마지막 확정 판정 (디버그 표시용)
    frame_no = 0
    prev, fps = time.time(), 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                log.warning("카메라 영상을 읽지 못했습니다. 다시 시도합니다.")
                if view.poll_key(100) in (ord("q"), 27):
                    break
                continue
            now = time.time()
            frame_no += 1
            manual.remember_frame(frame)     # 관리자 수동 열기 때 사진으로 남길 원본

            try:
                people = detector.detect_people(frame)
            except Exception:
                log.exception("사람 판별 중 오류")
                people = []

            visible = {p.track_id for p in people}
            for tid in verdicts.keys() - visible:
                del verdicts[tid]
            if banner and banner[1] in ("welcome", "passage"):
                if welcome_track is not None and welcome_track not in visible:
                    banner = None
                    welcome_track = None
                elif now >= banner[2]:
                    banner = ((MSG_PASSAGE, "passage", float("inf"), "방문자 확인이 완료됐어요.")
                              if welcome_track in visible else None)

            if not fake:
                announce.mark_visible(visible, now)
                if frame_no % FACE_INTERVAL == 0:
                    for decision in recognize_people(frame, people, now, results, face, judge, announce, verdicts):
                        try:
                            banner = handle(decision, frame, now, door, save_visit, announce)
                            welcome_track = decision.track_id if decision.category == "registered" else None
                            unregistered_track = decision.track_id if decision.category == "unregistered" else None
                        except Exception:
                            log.exception("판정 처리 중 오류")
                    for tid in [t for t in results if t not in visible]:   # 화면을 떠난 사람은 지움
                        del results[tid]
                # 고개 돌리기 안내(A)가 얼굴 안내·카운터 안내보다 먼저 (실패 뒤 다시 시도할 때 안내가 가려지지 않게).
                # 환영·통과 안내는 해당 등록자가 화면을 떠날 때까지 우선한다.
                turning = turn_statuses(people, now, judge)
                if turning and (banner is None or banner[1] in ("hint", "turn", "counter")):
                    status = next(iter(turning.values()))
                    banner = (status["message"], "turn", now + 0.3, None, status)
                # 다른 안내가 없을 때만 얼굴 안내 (이미 얼굴 안내 중이면 1초 연장)
                elif (banner is None or banner[1] == "hint") and needs_hint(people, now, judge):
                    banner = (MSG_FACE_HINT, "hint", now + HINT_SEC, None, None)

            if banner and now > banner[2]:
                if (banner[1] != "counter" or unregistered_track is None
                        or not any(p.track_id == unregistered_track for p in people)):
                    banner = None
            # 화면에 보일 것만 거울 반전 (인식·기록은 원본 frame).
            # 화면 크기로 먼저 키운 뒤 그 위에 박스·안내를 그려야 글자가 선명함
            scale = display_scale(frame.shape, view.size())
            if debug:
                shown = draw_debug(frame, people, results, detector.last_animals, fps, mirrored=MIRROR,
                                   turning=set(turning), scale=scale, verdicts=verdicts)
            else:
                shown = mirror(frame) if MIRROR else frame
                if scale != 1.0:
                    shown = cv2.resize(shown, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)),
                                       interpolation=cv2.INTER_LINEAR)
            view.show(shown, banner, scanning=bool(people))

            key = view.poll_key()
            if key in (ord("q"), 27):
                break
            if key == ord("f"):
                view.toggle_fullscreen()
            elif key == ord("d"):
                debug = not debug
            elif key == ord("l") and not fake:
                reload_faces(face, announce)
            elif key in FAKE_KEYS and fake:
                try:
                    decision = fake_decision(key, people)
                    if people:
                        verdicts[decision.track_id] = decision.category
                    banner = handle(decision, frame, now, door, save_visit)
                    welcome_track = decision.track_id if people and decision.category == "registered" else None
                except Exception:
                    log.exception("판정 처리 중 오류")
            if view.is_closed():   # 창 닫기 버튼
                break

            current = 1.0 / max(now - prev, 1e-6)
            fps = current if fps == 0 else 0.9 * fps + 0.1 * current
            prev = now
    finally:
        door.close()
        cap.release()
        view.close()


def run_web(fake: bool) -> None:
    """--web: 카메라 처리(run)는 별도 스레드, 웹 서버(사용자 모드 + 관리자 모드)는 이 스레드에서.
    Ctrl+C로 웹 서버를 끄면 카메라 처리도 멈추고 카메라·아두이노를 정리한다."""
    from dashboard import app as dashboard
    from output.web_view import WebView

    if not dashboard.prepare(fake=fake):
        return
    view = WebView()
    dashboard.attach_view(view)

    def camera_loop() -> None:
        try:
            run(fake, view, door_ready=dashboard.attach_door)
        except Exception:
            log.exception("카메라 처리 중 오류로 멈췄습니다")
        if not view.is_closed():
            log.warning("카메라 처리가 끝났습니다. 웹 서버는 계속 켜져 있습니다 (Ctrl+C로 종료).")
            view.close()

    worker = threading.Thread(target=camera_loop, name="camera-loop", daemon=True)
    worker.start()
    try:
        dashboard.serve()
    finally:
        view.close()
        worker.join(timeout=5)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="방문자 확인 시스템 메인 프로그램")
    parser.add_argument("--fake", action="store_true",
                        help="A의 얼굴 인식 대신 키보드 r/u/k로 판정 (기록은 콘솔에만, DB 저장 안 함)")
    parser.add_argument("--web", action="store_true",
                        help="화면을 OpenCV 창 대신 웹 브라우저로 (사용자 모드 + 관리자 모드)")
    args = parser.parse_args()
    if args.web:
        run_web(fake=args.fake)
    else:
        run(fake=args.fake)


if __name__ == "__main__":
    main()

"""vision/judge.py 고개 돌리기 확인(사진 대기 대책, 2단계) 규칙 확인.

가짜 RecognitionResult와 가짜 코 위치 비율 r을 넣어
vote(), turn_prompt(), needs_face_hint()가 규칙대로 동작하는지 본다.
카메라·모델 없이 실행된다.

실행 (프로젝트 루트에서):
    python experiments/test_liveness.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 프로젝트 루트

import numpy as np

from common.types import RecognitionResult
from config import COOLDOWN_SEC, UNREGISTERED_MIN_SEC, VOTE_MIN
from vision import judge

STEP = 0.2                     # 가짜 프레임 간격 (초)
FRONT = 0.5                    # 정면 r
_ratios: dict[int, float | None] = {}      # 추적 번호 → 지금 프레임의 가짜 r
_results: list[tuple[str, bool, str]] = []


# ──────────────────────────────────────────────
# 준비
# ──────────────────────────────────────────────
def setup(direction: str = "left", left_sign: int = +1) -> None:
    """매 시험 전에 상태를 비우고 가짜 r·방향을 끼운다."""
    judge._reset_all()
    judge.TURN_CHECK = True
    judge.LEFT_SIGN = left_sign
    judge._ratio_source = lambda tid: _ratios.get(tid)
    judge._pick_direction = lambda: direction
    _ratios.clear()


def reg(pid: int = 7, name: str = "홍길동") -> RecognitionResult:
    return RecognitionResult(face_found=True, person_id=pid, name=name, distance=0.3,
                             face_image=np.zeros((50, 50, 3), np.uint8),
                             embedding=np.full(128, pid, np.float32))


def unreg() -> RecognitionResult:
    return RecognitionResult(face_found=True, distance=0.8,
                             face_image=np.zeros((50, 50, 3), np.uint8),
                             embedding=np.full(128, 0.5, np.float32))


def noface() -> RecognitionResult:
    return RecognitionResult(face_found=False)


def step(tid: int, result: RecognitionResult, t: float, r: float | None = FRONT):
    """r을 정하고 vote()를 한 번 부른다. 얼굴이 없으면 r도 None (face.py와 같음)."""
    _ratios[tid] = r if result.face_found else None
    return judge.vote(tid, result, t)


def start_turn(tid: int = 1, t0: float = 0.0, pid: int = 7) -> float:
    """등록자 결과를 VOTE_MIN번 넣어 고개 돌리기 대기를 시작시키고, 마지막 시각을 돌려준다."""
    t = t0
    for _ in range(VOTE_MIN):
        d = step(tid, reg(pid), t)
        t += STEP
    assert d is None, "고개 돌리기 대기가 시작되지 않았습니다"
    return t - STEP


def toward(direction: str, extra: float = 0.02) -> float:
    """정면에서 내 몸 기준 그 방향으로 TURN_DELTA보다 extra만큼 더 돌린 r."""
    sign = judge.LEFT_SIGN if direction == "left" else -judge.LEFT_SIGN
    return FRONT + sign * (judge.TURN_DELTA + extra)


def pass_both(tid: int, t: float, first: str, pid: int = 7):
    """1단계(first) → 2단계(반대쪽)를 차례로 통과시킨다. (마지막 판정, 마지막 시각)을 돌려준다."""
    d1 = step(tid, reg(pid), t + STEP, toward(first))
    assert d1 is None, f"1단계 통과 직후에는 보류여야 합니다: {d1}"
    d2 = step(tid, reg(pid), t + 2 * STEP, toward(judge.OPPOSITE[first]))
    return d2, t + 2 * STEP


def is_prompt(prompt: str | None, direction: str) -> bool:
    """화면 문구가 그 방향 안내로 시작하는지 (뒤에 단계·남은 초가 붙는다)."""
    return prompt is not None and prompt.startswith(judge.TURN_MESSAGES[direction].rstrip("."))


def check(name: str, ok: bool, detail: str = "") -> None:
    _results.append((name, ok, detail))
    print(f"  {'✅ PASS' if ok else '❌ FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""))


# ──────────────────────────────────────────────
# 시험
# ──────────────────────────────────────────────
def test_starts_turn_instead_of_registered():
    setup("left")
    t = start_turn()
    check("등록자 다수결이 나와도 바로 확정하지 않고 고개 돌리기 대기", judge._tracks[1].turn is not None)
    check("대기 중에는 안내 문구를 돌려줌", is_prompt(judge.turn_prompt(1, t), "left"),
          f"{judge.turn_prompt(1, t)}")


def test_turn_left_passes():
    setup("left")
    t = start_turn()
    d1 = step(1, reg(), t + STEP, FRONT + 0.05)                 # 조금 돌림 → 아직
    d2 = step(1, reg(), t + 2 * STEP, toward("left"))           # 충분히 돌림 → 1단계 통과
    check("1단계(왼쪽): 조금 돌리면 아직 보류", d1 is None, f"{d1}")
    check("1단계(왼쪽): 충분히 돌려도 아직 확정하지 않음 (2단계로)",
          d2 is None and judge._tracks[1].turn.step == 2, f"{d2}")
    check("2단계 안내는 반대쪽(오른쪽) 문구",
          is_prompt(judge.turn_prompt(1, t + 2 * STEP), "right"), f"{judge.turn_prompt(1, t + 2 * STEP)}")
    d3 = step(1, reg(), t + 3 * STEP, toward("right"))          # 반대쪽으로 → 2단계 통과
    ok = d3 is not None and d3.category == "registered" and d3.person_id == 7
    check("2단계(오른쪽)까지 돌리면 registered", ok, f"{d3}")
    if ok:
        check("통과한 판정에 이름·얼굴·벡터가 그대로 있음",
              d3.name == "홍길동" and d3.face_image is not None and d3.embedding is not None)
    check("통과 후에는 안내 문구가 사라짐", judge.turn_prompt(1, t + 3 * STEP) is None)


def test_turn_right_passes():
    setup("right")
    t = start_turn()
    d, _ = pass_both(1, t, "right")
    check("오른쪽 → 왼쪽 순서로 돌리면 registered", d is not None and d.category == "registered", f"{d}")


def test_messages():
    check("문구: 왼쪽", judge.TURN_MESSAGES["left"] == "얼굴을 왼쪽으로 돌려 주세요.", judge.TURN_MESSAGES["left"])
    check("문구: 오른쪽", judge.TURN_MESSAGES["right"] == "얼굴을 오른쪽으로 돌려 주세요.", judge.TURN_MESSAGES["right"])


def test_step2_front_only_not_enough():
    setup("left")
    t = start_turn()
    step(1, reg(), t + STEP, toward("left"))                    # 1단계 통과
    outs = [step(1, reg(), t + (k + 2) * STEP, FRONT - 0.02) for k in range(5)]   # 정면 근처로만 돌아옴
    check("2단계: 정면으로 돌아오기만 하면 통과 안 됨 (정면 기준)", all(o is None for o in outs), f"{outs}")
    d = step(1, reg(), t + STEP + judge.TURN_SEC, FRONT)
    check("2단계: 그대로 시간이 지나면 unknown", d is not None and d.category == "unknown", f"{d}")


def test_step2_same_side_times_out():
    setup("left")
    t = start_turn()
    step(1, reg(), t + STEP, toward("left"))                    # 1단계 통과
    d1 = step(1, reg(), t + 2 * STEP, toward("left", 0.1))      # 같은 쪽으로 더 돌림
    check("2단계: 같은 쪽에 머물러도 바로 실패하지는 않음 (시작 자세가 그쪽이라)", d1 is None, f"{d1}")
    d2 = step(1, reg(), t + STEP + judge.TURN_SEC, toward("left"))
    check("2단계: 반대쪽으로 안 돌리면 시간이 지나 unknown", d2 is not None and d2.category == "unknown", f"{d2}")
    if d2 is not None:
        check("2단계 실패에도 얼굴 벡터 없음", d2.embedding is None and d2.person_id is None)


def test_each_step_has_own_time():
    setup("left")
    t = start_turn()
    t1 = t + judge.TURN_SEC - 0.1                               # 1단계 끝나기 직전에 통과
    d1 = step(1, reg(), t1, toward("left"))
    check("1단계를 시간 끝 직전에 통과하면 2단계로", d1 is None and judge._tracks[1].turn.step == 2, f"{d1}")
    check("2단계 안내는 1단계 시간이 지나도 계속 보임", judge.turn_prompt(1, t + judge.TURN_SEC + 0.5) is not None)
    d2 = step(1, reg(), t1 + judge.TURN_SEC - 0.1, toward("right"))
    check("2단계도 새로 받은 TURN_SEC 안이면 통과 (단계마다 따로)",
          d2 is not None and d2.category == "registered", f"{d2}")


def test_step1_only_not_exempt():
    setup("left")
    t = start_turn()
    step(1, reg(), t + STEP, toward("left"))                    # 1단계만 통과
    step(1, reg(), t + STEP + judge.TURN_SEC)                   # 2단계 시간 초과 → 실패
    check("1단계만 통과하고 실패하면 60초 면제 없음", (1, 7) not in judge._passed)
    t2 = t + STEP + judge.TURN_SEC
    out = [step(1, reg(), t2 + (i + 1) * STEP) for i in range(VOTE_MIN)]
    check("다시 오면 처음(1단계)부터 다시 시킴",
          out[-1] is None and judge._tracks[1].turn is not None and judge._tracks[1].turn.step == 1, f"{out[-1]}")


def test_wrong_direction_fails_now():
    setup("left")
    t = start_turn()
    d = step(1, reg(), t + STEP, FRONT - judge.TURN_DELTA - 0.02)   # 반대(오른쪽)로 돌림
    ok = d is not None and d.category == "unknown"
    check("반대 방향으로 돌리면 시간이 남아도 바로 unknown", ok, f"{d}")
    if ok:
        check("실패 판정에는 얼굴 벡터가 없음 (C의 DB 규칙), 얼굴 사진은 남김",
              d.embedding is None and d.face_image is not None and d.person_id is None)


def test_photo_times_out():
    setup("left")
    t = start_turn()
    jitter = [0.01, -0.02, 0.015, -0.01, 0.02, -0.015, 0.01, -0.005, 0.0, 0.01, 0.02, -0.02]
    outs, k = [], 1
    while t + k * STEP < t + judge.TURN_SEC - 1e-9:                 # TURN_SEC이 되기 전까지
        outs.append(step(1, reg(), t + k * STEP, FRONT + jitter[k % len(jitter)]))
        k += 1
    check("사진(r이 거의 그대로): 시간 안에는 보류", all(o is None for o in outs), f"{outs}")
    d = step(1, reg(), t + judge.TURN_SEC, FRONT + 0.01)
    check("사진(r이 거의 그대로): TURN_SEC이 지나면 unknown", d is not None and d.category == "unknown", f"{d}")


def test_baseline_from_first_ratio():
    setup("left")
    t = 0.0
    for i in range(VOTE_MIN):
        r = None if i == VOTE_MIN - 1 else FRONT                   # 확정 순간에 r을 못 잼
        _ratios[1] = r
        judge.vote(1, reg(), t)
        t += STEP
    t -= STEP
    check("확정 순간 r이 없으면 기준값은 비어 있음", judge._tracks[1].turn.baseline is None)
    step(1, reg(), t + STEP, 0.6)                                   # 처음 잰 값이 기준값
    check("대기 중 처음 잰 r이 기준값이 됨", judge._tracks[1].turn.baseline == 0.6)
    d1 = step(1, reg(), t + 2 * STEP, 0.6 + judge.TURN_DELTA + 0.01)
    check("그 기준값에서 돌리면 1단계 통과", d1 is None and judge._tracks[1].turn.step == 2, f"{d1}")
    check("2단계도 같은 기준값을 씀", judge._tracks[1].turn.baseline == 0.6)
    d = step(1, reg(), t + 3 * STEP, 0.6 - judge.TURN_DELTA - 0.01)
    check("그 기준값에서 반대쪽으로 돌리면 통과", d is not None and d.category == "registered", f"{d}")


def test_no_face_during_turn():
    setup("left")
    t = start_turn()
    d1 = step(1, noface(), t + STEP)
    check("대기 중 얼굴을 놓쳐도 바로 실패하지 않음", d1 is None, f"{d1}")
    check("고개 돌리기 안내 중에는 '얼굴이 보이도록' 안내를 띄우지 않음",
          judge.needs_face_hint(1, t + STEP) is False)
    d2 = step(1, noface(), t + judge.TURN_SEC)
    check("얼굴을 계속 못 찾으면 TURN_SEC에 unknown", d2 is not None and d2.category == "unknown", f"{d2}")


def test_prompt_after_deadline():
    setup("right")
    t = start_turn()
    check("안내 문구는 오른쪽 문구", is_prompt(judge.turn_prompt(1, t + 0.5), "right"), f"{judge.turn_prompt(1, t + 0.5)}")
    check("시간이 지나면 다음 vote() 전이어도 안내 문구를 안 돌려줌",
          judge.turn_prompt(1, t + judge.TURN_SEC + 0.01) is None)


def test_passed_person_skips_within_cooldown():
    setup("left")
    t = start_turn()
    pass_both(1, t, "left")                                         # 두 단계 통과
    t2 = t + 3 * STEP
    out = [step(1, reg(), t2 + i * STEP) for i in range(VOTE_MIN)]
    d = out[-1]
    check("통과한 사람은 COOLDOWN_SEC 안에 다시 시키지 않고 바로 registered",
          d is not None and d.category == "registered", f"{d}")
    t3 = t + COOLDOWN_SEC + 1.0
    out = [step(1, reg(), t3 + i * STEP) for i in range(VOTE_MIN)]
    check("COOLDOWN_SEC이 지나면 다시 고개 돌리기를 시킴",
          out[-1] is None and judge._tracks[1].turn is not None, f"{out[-1]}")


def test_failed_person_asked_again():
    setup("left")
    t = start_turn()
    step(1, reg(), t + judge.TURN_SEC)                              # 시간 초과 → 실패
    out = [step(1, reg(), t + judge.TURN_SEC + (i + 1) * STEP) for i in range(VOTE_MIN)]
    check("실패한 사람(사진)은 다시 시도하면 또 고개 돌리기를 시킴",
          out[-1] is None and judge._tracks[1].turn is not None, f"{out[-1]}")


def test_unregistered_not_affected():
    setup("left")
    out = [step(2, unreg(), i * STEP) for i in range(VOTE_MIN)]
    d = step(2, unreg(), UNREGISTERED_MIN_SEC)
    check("미등록자는 최소 대기 후 고개 돌리기 없이 확정",
          all(item is None for item in out) and d is not None and d.category == "unregistered", f"{d}")
    check("미등록자에게는 고개 돌리기 안내 없음", judge.turn_prompt(2, UNREGISTERED_MIN_SEC) is None)


def test_turn_check_off():
    setup("left")
    judge.TURN_CHECK = False
    out = [step(1, reg(), i * STEP) for i in range(VOTE_MIN)]
    check("TURN_CHECK = False면 예전처럼 바로 registered",
          out[-1] is not None and out[-1].category == "registered", f"{out[-1]}")


def test_left_sign_flip():
    setup("left", left_sign=-1)
    t = start_turn()
    d1 = step(1, reg(), t + STEP, FRONT - judge.TURN_DELTA - 0.02)  # r이 작아지는 쪽 = 내 왼쪽
    check("LEFT_SIGN = -1이면 r이 작아지는 쪽이 내 왼쪽 (1단계 통과)",
          d1 is None and judge._tracks[1].turn.step == 2, f"{d1}")
    d = step(1, reg(), t + 2 * STEP, FRONT + judge.TURN_DELTA + 0.02)
    check("LEFT_SIGN = -1이면 r이 커지는 쪽이 내 오른쪽 (2단계 통과)",
          d is not None and d.category == "registered", f"{d}")


def test_multi_track():
    setup("left")
    t = start_turn(tid=1, pid=7)
    out = [step(2, unreg(), t + (i + 1) * STEP) for i in range(VOTE_MIN)]
    d = step(2, unreg(), t + STEP + UNREGISTERED_MIN_SEC)
    check("한 사람이 대기 중이어도 다른 추적 번호는 따로 판정",
          all(item is None for item in out) and d is not None and d.category == "unregistered"
          and judge._tracks[1].turn is not None)


def test_swap_to_unregistered_face():
    """사진으로 시작하고, 사진을 치운 뒤 미등록자 본인 얼굴로 돌리는 경우 (12-01 점검 ①)."""
    setup("left")
    t = start_turn()                                                # 등록자 사진으로 대기 시작
    d1 = step(1, unreg(), t + STEP, toward("left"))                 # 미등록 얼굴로 왼쪽
    d2 = step(1, unreg(), t + 2 * STEP, toward("right"))            # 미등록 얼굴로 오른쪽
    check("대기 중 미등록 얼굴로 돌려도 통과하지 않음", d1 is None and d2 is None, f"{d1}, {d2}")
    check("미등록 얼굴 프레임은 단계를 넘기지 않음 (1단계 그대로)", judge._tracks[1].turn.step == 1)
    d = step(1, unreg(), t + judge.TURN_SEC, toward("left"))
    check("그대로 시간이 지나면 unknown", d is not None and d.category == "unknown", f"{d}")


def test_swap_to_other_registered_face():
    setup("left")
    t = start_turn(pid=7)
    d = step(1, reg(8, "김철수"), t + STEP, toward("left"))          # 다른 등록자 얼굴
    ok = d is not None and d.category == "unknown"
    check("대기 중 다른 등록자 얼굴이 나오면 바로 unknown", ok, f"{d}")
    if ok:
        check("다른 등록자 실패 판정에도 얼굴 벡터 없음", d.embedding is None and d.person_id is None)


def test_side_view_unreg_frame_ignored():
    """본인이 고개를 많이 돌려 한 프레임 미등록으로 나와도 실패시키지 않는다."""
    setup("left")
    t = start_turn()
    d0 = step(1, unreg(), t + STEP, toward("right", 0.2))           # 본인인데 미등록으로 나온 프레임 (반대쪽 r)
    check("미등록으로 나온 프레임은 반대 방향이어도 바로 실패하지 않음", d0 is None, f"{d0}")
    d, _ = pass_both(1, t + STEP, "left")
    check("그다음 본인 얼굴로 두 단계를 돌리면 registered", d is not None and d.category == "registered", f"{d}")


def test_new_track_not_exempt():
    """통과한 사람의 60초 면제는 같은 추적 번호에서만 (12-01 점검 ②: l 키로 B의 쿨다운이 지워진 경우)."""
    setup("left")
    t = start_turn(tid=1)
    pass_both(1, t, "left")                                         # 추적 1에서 통과
    t2 = t + 5.0
    out = [step(2, reg(), t2 + i * STEP) for i in range(VOTE_MIN)]  # 60초 안에 새 추적 번호로 같은 사람 (사진일 수 있음)
    check("60초 안이어도 새 추적 번호면 고개 돌리기를 다시 시킴",
          out[-1] is None and judge._tracks[2].turn is not None, f"{out[-1]}")


def test_prompt_progress():
    """화면 문구에 단계와 남은 초가 붙는다 (12-02 안내 개선)."""
    setup("left")
    sec = math.ceil(judge.TURN_SEC)                                 # 시작할 때 보이는 초 (TURN_SEC = 5.0이면 5)
    t = start_turn()
    full = judge.turn_prompt(1, t)
    check(f"시작 문구: 단계 1/2 · 남은 {sec}초", full == f"얼굴을 왼쪽으로 돌려 주세요 (1/2 · {sec}초)", f"{full}")
    p2 = judge.turn_prompt(1, t + 1.2)
    p1 = judge.turn_prompt(1, t + judge.TURN_SEC - 0.5)
    check(f"남은 초가 줄어듦: 1.2초 뒤 {sec - 1}초", p2 is not None and p2.endswith(f"· {sec - 1}초)"), f"{p2}")
    check("남은 초가 줄어듦: 끝나기 0.5초 전 1초", p1 is not None and p1.endswith("· 1초)"), f"{p1}")
    t1 = t + 1.0
    step(1, reg(), t1, toward("left"))                              # 1단계 통과
    s2 = judge.turn_prompt(1, t1)
    check(f"2단계 문구: 반대쪽, 2/2 · 다시 {sec}초", s2 == f"얼굴을 오른쪽으로 돌려 주세요 (2/2 · {sec}초)", f"{s2}")


def test_turn_status():
    """안내 카드(화살표·단계 점·진행 막대)용 정보 (12-02 디자인 개선)."""
    setup("left")
    check("대기 전에는 None", judge.turn_status(1, 0.0) is None)
    t = start_turn()
    st = judge.turn_status(1, t + 1.0)
    ok = st is not None and st["direction"] == "left" and st["step"] == 1 and st["steps"] == 2
    check("대기 중: 방향·단계", ok, f"{st}")
    if st:
        check("문구는 끝 마침표 없이", st["message"] == "얼굴을 왼쪽으로 돌려 주세요", st["message"])
        check("남은 시간 = TURN_SEC − 지난 시간", abs(st["remaining"] - (judge.TURN_SEC - 1.0)) < 1e-6
              and st["total"] == judge.TURN_SEC, f"{st}")
    step(1, reg(), t + 1.0, toward("left"))                         # 1단계 통과
    st2 = judge.turn_status(1, t + 1.0)
    check("2단계: 반대쪽, 단계 2, 시간 새로", st2 is not None and st2["direction"] == "right"
          and st2["step"] == 2 and abs(st2["remaining"] - judge.TURN_SEC) < 1e-6, f"{st2}")
    check("시간이 지나면 None", judge.turn_status(1, t + 1.0 + judge.TURN_SEC + 0.01) is None)


# ──────────────────────────────────────────────
def main() -> int:
    print(f"설정: TURN_SEC={judge.TURN_SEC}, TURN_DELTA={judge.TURN_DELTA}, LEFT_SIGN={judge.LEFT_SIGN:+d}, "
          f"VOTE_MIN={VOTE_MIN}, COOLDOWN_SEC={COOLDOWN_SEC}\n")
    tests = [test_starts_turn_instead_of_registered, test_messages, test_turn_left_passes, test_turn_right_passes,
             test_step2_front_only_not_enough, test_step2_same_side_times_out, test_each_step_has_own_time,
             test_step1_only_not_exempt, test_wrong_direction_fails_now, test_photo_times_out, test_baseline_from_first_ratio,
             test_no_face_during_turn, test_prompt_after_deadline, test_passed_person_skips_within_cooldown,
             test_failed_person_asked_again, test_unregistered_not_affected, test_turn_check_off,
             test_left_sign_flip, test_multi_track, test_swap_to_unregistered_face,
             test_swap_to_other_registered_face, test_side_view_unreg_frame_ignored, test_new_track_not_exempt,
             test_prompt_progress, test_turn_status]
    for t in tests:
        print(f"▶ {t.__name__}")
        t()
    failed = [r for r in _results if not r[1]]
    print(f"\n결과: {len(_results) - len(failed)}/{len(_results)} 통과")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

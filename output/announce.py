"""쿨다운·미등록자 중복 방지 (B, 계획서 5.6절).

should_announce(decision, now)는 화면 안내 여부를 결정한다.
미등록자의 방문 기록은 should_record_unregistered()에서 별도로 중복 확인한다.

| 판정       | 같은 사람으로 보는 기준                                      | 기간               |
| 등록자     | 같은 track_id (시간 쿨다운 없음, 나갔다 다시 오면 바로 안내) | 화면에 보이는 동안 |
| 미등록자 안내 | 같은 track_id                                             | 화면에 보이는 동안 |
| 미등록자 기록 | 얼굴 벡터 거리 ≤ MATCH_THRESHOLD (메모리 + C의 DB)         | UNKNOWN_DEDUP_MIN  |
| 등록자 기록 | 같은 person_id (처음 기록부터)                               | RECORD_COOLDOWN_SEC |
| 인식 불가  | 같은 track_id                                                | 화면에 보이는 동안 |

등록자 기록 쿨다운(12-10): 화면 안내·문 열기는 올 때마다 하되, 같은 사람의 대시보드 기록은
처음 기록한 때부터 RECORD_COOLDOWN_SEC(5분) 동안 1건으로 묶는다. 그 사이의 문 열림·통과·닫힘은
recent_visit()이 돌려준 그 방문 번호에 이어 붙인다 (main.handle).

인식 불가는 얼굴 벡터가 없어 추적 번호로만 구분한다. 같은 사람이 계속 서 있으면 처음 1건만 기록하고,
그 추적 번호가 TRACK_GONE_SEC초 동안 안 보이면(화면을 떠남) 잊는다. main.py가 매 프레임
mark_visible()로 보이는 추적 번호를 알려 준다 (12-06: 60초마다 인식 불가가 쌓이던 문제).
"""
import logging

import numpy as np

from common.types import Decision
from config import MATCH_THRESHOLD, RECORD_COOLDOWN_SEC, TRACK_GONE_SEC, UNKNOWN_DEDUP_MIN
from vision.face import embedding_distance

log = logging.getLogger("announce")

_registered: dict[int, float] = {}                 # track_id → 마지막으로 화면에 보인 시각 (등록자)
_unknown: dict[int, float] = {}                    # track_id → 마지막으로 화면에 보인 시각
_unregistered_tracks: dict[int, float] = {}       # 이미 미등록으로 안내한 추적 번호
_unregistered: list[tuple[float, np.ndarray]] = [] # (기록 시각, 얼굴 벡터)
_records: dict[int, tuple[float, int]] = {}        # person_id → (처음 기록 시각, 방문 번호) (등록자 기록 쿨다운)

# C의 recent_unknown_embeddings(minutes) → 벡터 목록. C의 함수가 오면 main.py에서 넣는다 (②)
recent_unknown_embeddings = None


def reset() -> None:
    """기억한 안내 기록을 모두 지운다 (l 키, 시험용)."""
    _registered.clear()
    _unknown.clear()
    _unregistered_tracks.clear()
    _unregistered.clear()
    _records.clear()


def recent_visit(person_id: int | None, now: float) -> int | None:
    """등록자 기록 쿨다운: 처음 기록한 지 RECORD_COOLDOWN_SEC 안이면 그 방문 번호 (문 기록을 이어 붙일 곳),
    아니면 None (새 기록을 만들 것)."""
    if person_id is None:
        return None
    at, visit_id = _records.get(person_id, (None, None))
    if at is None or now - at >= RECORD_COOLDOWN_SEC:
        return None
    return visit_id


def remember_visit(person_id: int | None, visit_id: int, now: float) -> None:
    """새로 만든 등록자 방문 기록을 기억한다 (5분은 이때부터 잰다)."""
    if person_id is not None:
        _records[person_id] = (now, visit_id)


def mark_visible(track_ids, now: float) -> None:
    """안내한 사람이 화면에 남아 있는 동안 마지막으로 보인 시각을 갱신한다."""
    for seen in (_unknown, _unregistered_tracks, _registered):
        for tid in [tid for tid, last_seen in seen.items() if now - last_seen >= TRACK_GONE_SEC]:
            del seen[tid]
    for tid in track_ids:
        if tid in _unknown:
            _unknown[tid] = now
        if tid in _unregistered_tracks:
            _unregistered_tracks[tid] = now
        if tid in _registered:
            _registered[tid] = now


def _cleanup(now: float) -> None:
    _unregistered[:] = [(t, e) for t, e in _unregistered if now - t < UNKNOWN_DEDUP_MIN * 60]


def _same_face(embedding: np.ndarray, others) -> bool:
    return any(embedding_distance(embedding, o) <= MATCH_THRESHOLD for o in others)


def _seen_unregistered(embedding: np.ndarray) -> bool:
    """① 메모리의 최근 미등록자, ② C의 DB 중 하나라도 같은 사람이면 True."""
    if _same_face(embedding, (e for _, e in _unregistered)):
        return True
    if recent_unknown_embeddings is not None:
        try:
            if _same_face(embedding, recent_unknown_embeddings(minutes=UNKNOWN_DEDUP_MIN)):
                return True
        except Exception:   # DB 오류여도 메모리 확인만으로 계속 진행
            log.exception("최근 미등록자 벡터를 불러오지 못했습니다")
    return False


def should_announce(decision: Decision, now: float) -> bool:
    """이 판정을 화면에 안내해야 하면 True를 돌려주고 시각을 기억한다."""
    _cleanup(now)
    if decision.category == "registered":
        # 시간 쿨다운은 없다. 같은 사람이 계속 서 있는 동안(같은 추적 번호)만 다시 안내하지 않는다.
        if decision.track_id in _registered:
            _registered[decision.track_id] = now
            return False
        _registered[decision.track_id] = now
        return True

    if decision.category == "unregistered":
        if decision.track_id in _unregistered_tracks:
            return False
        _unregistered_tracks[decision.track_id] = now
        return True

    # "unknown": 벡터가 없으므로 추적 번호로 (화면에 보이는 동안은 다시 기록하지 않음)
    if decision.track_id in _unregistered_tracks:
        return False
    if decision.track_id in _unknown:
        _unknown[decision.track_id] = now
        return False
    _unknown[decision.track_id] = now
    return True


def should_record_unregistered(decision: Decision) -> bool:
    """최근 같은 얼굴의 미등록 기록이 있으면 이번 저장만 생략한다."""
    return decision.embedding is None or not _seen_unregistered(decision.embedding)


def remember_unregistered_record(decision: Decision, now: float) -> None:
    """저장에 성공한 얼굴 벡터를 기억한다."""
    if decision.embedding is not None:
        _unregistered.append((now, np.asarray(decision.embedding, dtype=np.float32).ravel()))

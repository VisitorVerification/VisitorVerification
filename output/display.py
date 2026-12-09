"""안내 화면 그리기 (B 담당, 12-02 디자인 개선: A).

show_message(): 화면 아래쪽에 떠 있는 어두운 카드 + 왼쪽 색 줄 + 아이콘 + 제목·보조 문구.
                고개 돌리기 안내는 화살표, 단계 점, 남은 초, 줄어드는 진행 막대를 함께 그린다.
draw_debug():   d 키 디버그 화면. 사람 박스의 둥근 모서리, 판정 이름표, 왼쪽 위 FPS 표시.

화면용 그림을 먼저 창 크기로 키운 뒤(main.py fit_to_window) 그 위에 그려야 글자가 선명하다.
크기는 모두 프레임 높이 기준 비율이라 640×480이든 전체 화면이든 같은 모양으로 그려진다.
"""
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common.types import PersonBox, RecognitionResult
from config import DEBUG_SHOW_NAMES, FONT_PATH, WINDOW_NAME

# ── 색 (RGB) ──
ACCENT = {                   # 종류별 강조색: 카드 왼쪽 줄과 아이콘
    "welcome": (46, 160, 67),     # 초록: 등록자
    "counter": (211, 47, 47),     # 빨강: 미등록자, 인식 불가
    "hint": (120, 130, 140),      # 회색: 얼굴 안내
    "turn": (245, 124, 0),        # 주황: 고개 돌리기 안내
}
CARD_FILL = (20, 22, 26)     # 카드 바탕 (거의 검정)
CARD_ALPHA = 0.85            # 카드 불투명도
TITLE_COLOR = (255, 255, 255)
SUB_COLOR = (200, 205, 212)
TRACK_COLOR = (70, 74, 80)   # 진행 막대 바탕, 꺼진 단계 점

# 예전 이름 호환 (BGR). 다른 곳에서 BANNER_COLORS를 읽어도 깨지지 않게 남겨 둔다
BANNER_COLORS = {k: (b, g, r) for k, (r, g, b) in ACCENT.items()}

# 종류별 기본 보조 문구 (main.py가 sub를 따로 넘기면 그것을 쓴다)
DEFAULT_SUB = {
    "welcome": "문이 열립니다",
    "counter": "직원이 확인해 드릴게요",
    "hint": "모자·마스크를 벗으면 더 잘 인식돼요",
    "turn": "사진 확인 중이에요",
}

# ── 카드 크기 (프레임 높이 1080 기준 픽셀, 실제로는 높이에 비례해서 줄고 늘어남) ──
CARD_WIDTH_RATIO = 0.88      # 카드 폭 = 프레임 폭의 88%
CARD_H, CARD_BOTTOM, CARD_RADIUS = 170, 36, 24
ICON_R, TITLE_SIZE, SUB_SIZE = 46, 48, 30

DEBUG_COLORS = {             # 확정 판정은 dashboard/static/style.css의 최근 기록 색과 동일 (RGB)
    "registered": (22, 120, 88),
    "unregistered": (211, 47, 46),
    "unknown": (119, 119, 128),
    "scanning": (210, 210, 215),
    "turn": (0, 102, 204),
    "animal": (110, 110, 110),
}
DEBUG_LABELS = {"registered": "등록자", "unregistered": "미등록자", "unknown": "인식 불가"}
DEBUG_FONT_DIR = Path(__file__).resolve().parents[1] / "dashboard" / "static" / "fonts"
DEBUG_CHIP_FILL = (29, 29, 31, 236)
DEBUG_CHIP_BORDER = (255, 255, 255, 72)


@lru_cache(maxsize=None)
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """폰트는 크기별로 한 번만 불러온다. 굵은 글씨는 맑은 고딕 Bold가 있으면 그것, 없으면 보통 글씨."""
    path = FONT_PATH
    if bold:
        bold_path = FONT_PATH.replace("malgun.ttf", "malgunbd.ttf")
        if bold_path != FONT_PATH and os.path.isfile(bold_path):
            path = bold_path
    return ImageFont.truetype(path, max(int(size), 8))


@lru_cache(maxsize=None)
def _debug_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    weight = "SemiBold" if bold else "Regular"
    try:
        return ImageFont.truetype(DEBUG_FONT_DIR / f"AppleSDGothicNeo-{weight}.woff2", max(size, 8))
    except OSError:
        return _font(size, bold)


@lru_cache(maxsize=512)
def _fit_size(text: str, max_size: int, max_width: int, bold: bool = False) -> int:
    """max_size에서 시작해 글자 폭이 max_width 안에 들어올 때까지 줄인다."""
    size = max_size
    while size > 10:
        left, _, right, _ = _font(size, bold).getbbox(text)
        if right - left <= max_width:
            break
        size -= 1
    return size


def _draw_icon(d: ImageDraw.ImageDraw, symbol: str, cx: float, cy: float, r: float, color) -> None:
    """원 안에 기호를 그린다. symbol: welcome(✔) / counter(!) / hint(○) / left·right(화살표)."""
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)
    w = max(3, int(r / 6))
    white = (255, 255, 255)
    if symbol == "welcome":
        d.line([(cx - r * 0.45, cy), (cx - r * 0.1, cy + r * 0.35), (cx + r * 0.5, cy - r * 0.35)],
               fill=white, width=w, joint="curve")
    elif symbol == "counter":
        d.line([(cx, cy - r * 0.5), (cx, cy + r * 0.12)], fill=white, width=w)
        d.ellipse((cx - w * 0.7, cy + r * 0.32, cx + w * 0.7, cy + r * 0.32 + w * 1.4), fill=white)
    elif symbol in ("left", "right"):
        s = -1 if symbol == "left" else 1
        d.line([(cx - s * r * 0.5, cy), (cx + s * r * 0.4, cy)], fill=white, width=w)
        d.polygon([(cx + s * r * 0.58, cy), (cx + s * r * 0.1, cy - r * 0.42), (cx + s * r * 0.1, cy + r * 0.42)],
                  fill=white)
    else:   # hint
        d.ellipse((cx - r * 0.42, cy - r * 0.5, cx + r * 0.42, cy + r * 0.5), outline=white, width=w)


def show_message(frame: np.ndarray, text: str, kind: str, sub: str | None = None,
                 turn: dict | None = None) -> np.ndarray:
    """프레임 아래쪽에 안내 카드를 그린 새 프레임을 돌려준다.
    kind: welcome / counter / hint / turn,  sub: 보조 문구 (None이면 DEFAULT_SUB)
    turn: A의 judge.turn_status() 결과. 있으면 화살표·단계 점·남은 초·진행 막대를 그린다."""
    out = frame.copy()
    h, w = out.shape[:2]
    s = h / 1080
    accent = ACCENT.get(kind, ACCENT["hint"])
    title = text.rstrip(".")
    if sub is None:
        sub = DEFAULT_SUB.get(kind, "")
    if turn:
        sub = f"{sub} · {turn['step']}단계 / {turn['steps']}단계" if sub else f"{turn['step']}단계 / {turn['steps']}단계"

    # 카드 자리 (프레임 아래쪽 가운데)
    cw, ch = int(w * CARD_WIDTH_RATIO), int(CARD_H * s)
    x0, y0 = (w - cw) // 2, h - ch - int(CARD_BOTTOM * s)
    region = out[y0:y0 + ch, x0:x0 + cw]
    if region.size == 0:
        return out

    # 반투명 둥근 카드: 카드 부분만 PIL로 그려서 섞는다
    pil = Image.fromarray(cv2.cvtColor(region, cv2.COLOR_BGR2RGB)).convert("RGBA")
    layer = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    ld.rounded_rectangle((0, 0, cw - 1, ch - 1), radius=int(CARD_RADIUS * s), fill=CARD_FILL + (int(255 * CARD_ALPHA),))
    ld.rounded_rectangle((0, 0, max(int(10 * s), 3), ch - 1), radius=int(5 * s), fill=accent + (255,))
    pil = Image.alpha_composite(pil, layer).convert("RGB")
    d = ImageDraw.Draw(pil)

    # 아이콘
    r = int(ICON_R * s)
    cx = int(40 * s) + r
    cy = ch // 2 - (int(10 * s) if turn else 0)
    _draw_icon(d, turn["direction"] if turn else kind, cx, cy, r, accent)

    # 오른쪽: 단계 점과 남은 초 (고개 돌리기만)
    right_pad = int(40 * s)
    reserved = 0
    if turn:
        dot_r, gap = int(10 * s), int(32 * s)
        bx = cw - right_pad
        for i in reversed(range(turn["steps"])):
            col = accent if i < turn["step"] else TRACK_COLOR
            d.ellipse((bx - 2 * dot_r, cy - int(30 * s) - dot_r, bx, cy - int(30 * s) + dot_r), fill=col)
            bx -= gap
        secs = f"{max(1, int(np.ceil(turn['remaining'] - 1e-9)))}초"
        sec_font = _font(int(40 * s), bold=True)
        sw = d.textlength(secs, font=sec_font)
        d.text((cw - right_pad - sw, cy + int(2 * s)), secs, font=sec_font, fill=accent)
        reserved = max(int(150 * s), int(sw) + int(30 * s))

    # 제목·보조 문구 (폭에 맞춰 자동으로 줄임)
    tx = cx + r + int(32 * s)
    max_w = cw - tx - right_pad - reserved
    title_font = _font(_fit_size(title, int(TITLE_SIZE * s), max_w, True), bold=True)
    d.text((tx, cy - int(46 * s)), title, font=title_font, fill=TITLE_COLOR)
    if sub:
        sub_font = _font(_fit_size(sub, int(SUB_SIZE * s), max_w))
        d.text((tx, cy + int(14 * s)), sub, font=sub_font, fill=SUB_COLOR)

    # 진행 막대 (남은 시간만큼 줄어듦)
    if turn and turn.get("total"):
        frac = min(max(turn["remaining"] / turn["total"], 0.0), 1.0)
        py, bh = ch - int(22 * s), max(int(10 * s), 3)
        px0, px1 = tx, cw - right_pad
        d.rounded_rectangle((px0, py, px1, py + bh), radius=bh // 2, fill=TRACK_COLOR)
        if frac > 0:
            d.rounded_rectangle((px0, py, px0 + max(int((px1 - px0) * frac), bh), py + bh), radius=bh // 2, fill=accent)

    out[y0:y0 + ch, x0:x0 + cw] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return out


def setup_window(fullscreen: bool = True) -> None:
    """안내 화면 창을 만든다. 기본은 전체 화면."""
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    set_fullscreen(fullscreen)


def set_fullscreen(on: bool) -> None:
    mode = cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, mode)


def toggle_fullscreen() -> bool:
    """전체 화면을 켜고 끈다. 바뀐 뒤 전체 화면이면 True."""
    now_full = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
    set_fullscreen(not now_full)
    return not now_full


def mirror(frame: np.ndarray) -> np.ndarray:
    """화면을 거울처럼 좌우로 뒤집은 새 프레임."""
    return cv2.flip(frame, 1)


def mirror_bbox(bbox: tuple[int, int, int, int], width: int) -> tuple[int, int, int, int]:
    """원본 좌표의 박스를 좌우로 뒤집힌 화면의 좌표로 바꾼다."""
    x1, y1, x2, y2 = bbox
    return (width - 1 - x2, y1, width - 1 - x1, y2)


def _corners(img: np.ndarray, box, color_rgb, thick: int, length: int) -> None:
    """박스 모서리를 둥글게 그리고 영상 위에서 읽히도록 어두운 외곽선을 더한다."""
    x1, y1, x2, y2 = (int(v) for v in box)
    length = min(length, (x2 - x1) // 3, (y2 - y1) // 3)
    if length < 3:
        return
    radius = max(1, length // 3)
    arc = cv2.ellipse2Poly((radius, radius), (radius, radius), 0, 180, 270, 15)
    corner = np.vstack(((0, length), arc, (length, 0)))
    paths = []
    for ax, ay, sx, sy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        paths.append((corner * (sx, sy) + (ax, ay)).astype(np.int32))
    cv2.polylines(img, paths, False, (31, 29, 29), thick + 2, cv2.LINE_AA)
    cv2.polylines(img, paths, False, color_rgb[::-1], thick, cv2.LINE_AA)


def _dev_detail(r: RecognitionResult | None) -> str:
    """개발용(DEBUG_SHOW_NAMES = True)일 때만 이름표에 이름과 거리를 붙인다.
    고개 돌리기를 통과하기 전에도 이름이 보이면, 사진이 누구로 인식됐는지 드러나므로 기본은 숨김."""
    if not DEBUG_SHOW_NAMES or r is None:
        return ""
    name = f" / {r.name}" if r.name else ""
    dist = f" / {r.distance:.2f}" if r.distance is not None and np.isfinite(r.distance) else ""
    return name + dist


def draw_debug(frame: np.ndarray, people: list[PersonBox],
               results: dict[int, RecognitionResult] | None = None,
               animals: list | None = None, fps: float | None = None,
               mirrored: bool = False, turning: set[int] | None = None,
               scale: float = 1.0, verdicts: dict[int, str] | None = None) -> np.ndarray:
    """디버그 화면: 사람 박스(모서리, 상태별 색), 둥근 이름표, 왼쪽 위 FPS 알약을 그린 새 프레임.

    results: 추적 번호별 최근 인식 결과. animals: detector.last_animals
    mirrored: True면 원본 frame을 좌우로 뒤집고, 박스는 뒤집힌 위치에 그린다 (글자는 정상 방향).
    turning: 고개 돌리기 대기 중인 추적 번호
    verdicts: 추적 번호별 확정 판정. 판정 대기 중에는 중립 색을 쓴다.
    scale: 화면용으로 키울 배율. 키운 그림 위에 그려야 글자가 선명하다 (main.py fit_to_window와 같은 배율)
    """
    out = mirror(frame) if mirrored else frame.copy()
    src_w = out.shape[1]
    if scale and abs(scale - 1.0) > 1e-3:
        out = cv2.resize(out, (round(out.shape[1] * scale), round(out.shape[0] * scale)),
                         interpolation=cv2.INTER_LINEAR)
    else:
        scale = 1.0
    h, w = out.shape[:2]
    s = h / 1080
    thick, length = max(2, round(4 * s)), max(12, round(42 * s))
    results = results or {}
    verdicts = verdicts or {}

    def place(bbox):
        x1, y1, x2, y2 = mirror_bbox(bbox, src_w) if mirrored else bbox
        return (x1 * scale, y1 * scale, x2 * scale, y2 * scale)

    chips = []   # (x, y, 글자, RGB 색)
    for p in people:
        r = results.get(p.track_id)
        verdict = verdicts.get(p.track_id)
        if turning and p.track_id in turning:
            status, label = "turn", "고개 돌리기"
        elif verdict in DEBUG_LABELS:
            status, label = verdict, DEBUG_LABELS[verdict]
        else:
            status, label = "scanning", "얼굴 없음" if r is not None and not r.face_found else "확인 중"
        box = place(p.bbox)
        _corners(out, box, DEBUG_COLORS[status], thick, length)
        chips.append((box[0], box[1], f"방문자 {p.track_id}{_dev_detail(r)}  |  {label}", DEBUG_COLORS[status]))

    for name, _, bbox, _ in animals or []:
        box = place(bbox)
        _corners(out, box, DEBUG_COLORS["animal"], max(1, thick // 2), length)
        chips.append((box[0], box[1], f"{name} (무시)", DEBUG_COLORS["animal"]))

    pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)).convert("RGBA")
    layer = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    chip_font = _debug_font(round(26 * s), bold=True)
    pad, chip_h = max(6, round(13 * s)), max(20, round(42 * s))
    gap, dot_r = max(4, round(8 * s)), max(2, round(5 * s))
    texts = []
    for x, y, text, col in chips:
        chip_w = ld.textlength(text, font=chip_font) + 3 * pad + 2 * dot_r
        x = max(0, min(x, w - chip_w))
        top = y - chip_h - gap if y >= chip_h + gap else y + gap
        top = max(0, min(top, h - chip_h))
        mid = top + chip_h / 2
        ld.rounded_rectangle((x, top, x + chip_w, top + chip_h), radius=chip_h // 2,
                             fill=DEBUG_CHIP_FILL, outline=DEBUG_CHIP_BORDER)
        ld.ellipse((x + pad, mid - dot_r, x + pad + 2 * dot_r, mid + dot_r), fill=col + (255,))
        texts.append((x + 2 * pad + 2 * dot_r, mid, text, chip_font))
    if fps is not None:
        pill = f"FPS {fps:.0f}  |  사람 {len(people)}명"
        pill_font = _debug_font(round(24 * s))
        tw = ld.textlength(pill, font=pill_font)
        m = max(gap, round(20 * s))
        ld.rounded_rectangle((m, m, m + tw + 2 * pad, m + chip_h), radius=chip_h // 2,
                             fill=DEBUG_CHIP_FILL, outline=DEBUG_CHIP_BORDER)
        texts.append((m + pad, m + chip_h / 2, pill, pill_font))
    pil = Image.alpha_composite(pil, layer).convert("RGB")
    d = ImageDraw.Draw(pil)
    for x, y, text, f in texts:
        d.text((x, y), text, font=f, fill=(255, 255, 255), anchor="lm")
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

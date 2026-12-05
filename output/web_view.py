"""웹 화면 (B): main.py가 만든 화면을 브라우저로 보낸다. OpenCV 창(main.WindowView)과 같은 메서드를 가진다.

- show(): 다 그린 화면을 JPEG로 바꿔 최신 1장만 보관한다 (지난 화면은 버림).
- frames(): 웹 서버(/stream)가 새 화면이 생길 때마다 꺼내 간다. 브라우저 여러 개가 동시에 봐도 된다.
- poll_key(): 키보드 대신 press()로 넣은 키를 돌려준다 (관리자 버튼용 자리).
- close(): 끝내기. run()의 루프와 /stream이 모두 멈춘다.
"""
import queue
import threading

import cv2

from config import WEB_HEIGHT, WEB_JPEG_QUALITY, WEB_WIDTH

NO_KEY = 255           # WindowView.poll_key()와 같은 "눌린 키 없음" 값


class WebView:
    def __init__(self, size: tuple[int, int] = (WEB_WIDTH, WEB_HEIGHT),
                 quality: int = WEB_JPEG_QUALITY) -> None:
        self._size = size
        self._quality = quality
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._seq = 0                       # 새 화면이 들어올 때마다 1씩 늘어남
        self._keys: queue.SimpleQueue = queue.SimpleQueue()
        self._stop = threading.Event()

    # ── main.run()이 부르는 메서드 (WindowView와 같음) ──

    def start(self, fullscreen: bool) -> None:
        """웹은 브라우저가 전체 화면을 맡으므로 할 일 없음."""

    def size(self) -> tuple[int, int]:
        """화면용으로 키울 목표 크기. main.display_scale()이 이 크기에 맞춰 키운 뒤 안내를 그린다."""
        return self._size

    def show(self, image) -> None:
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self._quality])
        if not ok:
            return
        with self._cond:
            self._jpeg = buf.tobytes()
            self._seq += 1
            self._cond.notify_all()

    def poll_key(self, wait_ms: int = 1) -> int:
        """press()로 넣은 키 하나 (없으면 255). wait_ms가 1보다 크면 그만큼 쉬었다가 확인한다."""
        if wait_ms > 1:
            self._stop.wait(wait_ms / 1000)
        try:
            return self._keys.get_nowait()
        except queue.Empty:
            return NO_KEY

    def is_closed(self) -> bool:
        return self._stop.is_set()

    def toggle_fullscreen(self) -> None:
        """웹은 브라우저에서 F11로 전환."""

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()

    # ── 웹 서버가 부르는 메서드 ──

    def press(self, key: str) -> None:
        """키 하나를 넣는다 (예: "d"). 다음 poll_key()가 돌려준다."""
        self._keys.put(ord(key[0]))

    def latest(self) -> bytes | None:
        """가장 최근 화면 (JPEG). 아직 없으면 None."""
        with self._cond:
            return self._jpeg

    def frames(self, max_fps: float):
        """새 화면이 생길 때마다 JPEG를 하나씩 내놓는다 (초당 max_fps장까지). close()하면 끝난다."""
        interval = 1.0 / max_fps
        last = 0                               # 0 = 아직 화면 없음 (첫 show() 전에는 기다림)
        while not self._stop.is_set():
            with self._cond:
                self._cond.wait_for(lambda: self._stop.is_set() or self._seq != last, timeout=1.0)
                if self._stop.is_set():
                    return
                if self._seq == last:          # 1초 동안 새 화면 없음 (카메라 준비 중 등)
                    continue
                jpeg, last = self._jpeg, self._seq
            yield jpeg
            if self._stop.wait(interval):     # 너무 자주 보내지 않게
                return

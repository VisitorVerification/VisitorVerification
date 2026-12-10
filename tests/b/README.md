# B 기능 확인 (tests/b)

B가 만든 기능을 한 번에 다시 확인하는 스크립트입니다. 모두 **임시 DB·임시 PIN·가짜 카메라·가짜 문(FakeDoor)**만 쓰고,
진짜 `data/visitor.db`, `data/admin_pin.txt`, 아두이노는 건드리지 않습니다. 마지막 줄의 `TOTAL: 통과/전체`를 보세요.

| 파일 | 확인하는 기능 |
|---|---|
| `check_manual_door.py` | 관리자 수동 문 열기·닫기 (`/admin/door`, CLOSE 명령) |
| `check_record_cooldown.py` | 같은 등록자 5분에 1건 기록, 미등록자 5분, 화면·문은 매번 |
| `check_dashboard_db.py` | 대시보드 기록·통계·검색·사진, `faces/`·DB 주소 차단 |
| `check_pin.py` | PIN 저장(해시), 로그인, 5번 틀리면 60초 잠금, 10분 자동 로그아웃 |
| `check_web.py` | 웹 모드 화면(`/stream`), 키 입력(`/key`), 노트북 전용 사용자 모드, `--web` 흐름 |

```powershell
python -X utf8 tests/b/check_manual_door.py
```

> 이름이 `test_`가 아니라 `check_`인 이유: `python -m unittest discover`가 자동으로 실행하지 않게 하려고 (스크립트 방식이라 하나씩 실행).

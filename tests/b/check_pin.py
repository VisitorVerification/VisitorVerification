"""관리자 PIN (set_pin, 로그인, 5번 제한, 10분 로그아웃, 사용자 모드로 = 로그아웃). 임시 PIN 파일만 씀."""
import builtins, contextlib, io, os, sys, tempfile
os.environ["YOLO_OFFLINE"] = "True"; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT); sys.path.insert(0, ROOT)   # 어디서 실행해도 프로젝트 폴더 기준
from pathlib import Path
ok = []
def check(n, c, d=""):
    ok.append(bool(c)); print(f"[{'OK ' if c else 'FAIL'}] {n} {d}")
REAL_PIN = Path("data/admin_pin.txt"); real_pin_before = REAL_PIN.exists()
import config
from dashboard import app as dash, set_pin

TMP = Path(tempfile.mkdtemp()); PIN_FILE = str(TMP / "admin_pin.txt")
TEST_PIN = "4826"

# ── 1. set_pin ──
check("valid_pin: 4~6자리 숫자만", all(set_pin.valid_pin(p) for p in ("1234", "12345", "123456"))
      and not any(set_pin.valid_pin(p) for p in ("123", "1234567", "12a4", "", " 1234", "١٢٣٤", "12.4")))
answers = iter([TEST_PIN, TEST_PIN]); set_pin.getpass.getpass = lambda prompt="": next(answers)
set_pin.PIN_ABS = PIN_FILE
with contextlib.redirect_stdout(io.StringIO()) as out: set_pin.main()
saved = Path(PIN_FILE).read_text(encoding="ascii")
check("main(): 두 번 같으면 저장", "저장했습니다" in out.getvalue() and saved.startswith("scrypt:"))
check("파일에 원래 번호가 없음 (해시만)", TEST_PIN not in saved, saved[:40] + "...")
answers = iter([TEST_PIN, "0000"])
with contextlib.redirect_stdout(io.StringIO()) as out: set_pin.main()
check("두 번 입력이 다르면 저장 안 함", "다릅니다" in out.getvalue() and Path(PIN_FILE).read_text(encoding="ascii") == saved)
answers = iter(["12"])
with contextlib.redirect_stdout(io.StringIO()) as out: set_pin.main()
check("형식이 틀리면 저장 안 함", "숫자 4~6자리" in out.getvalue() and Path(PIN_FILE).read_text(encoding="ascii") == saved)
set_pin.save_pin(TEST_PIN, PIN_FILE)
check("같은 PIN이라도 저장할 때마다 해시가 다름 (소금값)", Path(PIN_FILE).read_text(encoding="ascii") != saved)

# ── 2. 로그인 ──
class Clock:
    t = 1_000_000.0
    @classmethod
    def time(c): return c.t
dash.time = Clock
with contextlib.redirect_stdout(io.StringIO()): dash.prepare(fake=True)
LOCAL, PHONE, PHONE2 = {"REMOTE_ADDR": "127.0.0.1"}, {"REMOTE_ADDR": "192.168.0.23"}, {"REMOTE_ADDR": "192.168.0.24"}
def client(): return dash.app.test_client()

dash.PIN_ABS = str(TMP / "none.txt")
c = client()
t = c.get("/admin/login", environ_base=LOCAL).get_data(as_text=True)
check("PIN 없음: 안내 문구, 입력칸 없음", "set_pin" in t and 'name="pin"' not in t)
r = c.post("/admin/login", data={"pin": TEST_PIN}, environ_base=LOCAL)
check("PIN 없음: 아무 번호로도 못 들어감", r.status_code == 200 and c.get("/admin", environ_base=LOCAL).status_code == 302)

dash.PIN_ABS = PIN_FILE
for who, env in (("노트북", LOCAL), ("휴대폰", PHONE)):
    c = client()
    for path in ("/admin", "/admin/records?category=registered", "/admin?auto=1"):
        r = c.get(path, environ_base=env)
        check(f"로그인 없이 {path} ({who}) → 번호 입력으로", r.status_code == 302 and "/admin/login?next=" in r.headers["Location"])
    check(f"로그인 없이 사진 ({who}) → 403", c.get("/captures/fake/1.jpg", environ_base=env).status_code == 403)
c = client()
t = c.get("/admin/login", environ_base=PHONE).get_data(as_text=True)
check("번호 입력 화면: 숫자 키패드·password·자동완성 끔", 'type="password"' in t and 'inputmode="numeric"' in t and 'autocomplete="off"' in t)
check("로그인 전 메뉴: 대시보드 링크·로그아웃 없음", "기록 조회" not in t and "로그아웃" not in t)
r = c.post("/admin/login?next=/admin/records%3Fcategory%3Dunknown", data={"pin": TEST_PIN}, environ_base=PHONE)
check("맞는 PIN → 원래 가려던 주소로", r.status_code == 302 and r.headers["Location"].endswith("/admin/records?category=unknown"), r.headers.get("Location"))
check("로그인 후 /admin, /admin/records, 사진 열림", c.get("/admin", environ_base=PHONE).status_code == 200
      and c.get("/admin/records", environ_base=PHONE).status_code == 200 and c.get("/captures/fake/1.jpg", environ_base=PHONE).status_code == 200)
t = c.get("/admin", environ_base=PHONE).get_data(as_text=True)
check("휴대폰 메뉴: 로그아웃만 (사용자 모드로 없음)", "로그아웃" in t and "사용자 모드로" not in t)
for bad in ("https://evil.example/", "//evil.example/admin", "/admin/login", "/\\evil", "/stream"):
    cc = client(); r = cc.post("/admin/login?next=" + bad, data={"pin": TEST_PIN}, environ_base=PHONE2)
    check(f"next={bad} 무시 → /admin", r.headers["Location"].endswith("/admin"), r.headers["Location"])
r = c.post("/admin/logout", environ_base=PHONE)
check("로그아웃 → 번호 입력, 다시 막힘", r.headers["Location"].endswith("/admin/login") and c.get("/admin", environ_base=PHONE).status_code == 302)

# ── 3. 5번 제한 ──
dash._fails.clear(); c = client()
msgs = []
for i in range(4):
    msgs.append(c.post("/admin/login", data={"pin": "0000"}, environ_base=PHONE).get_data(as_text=True))
check("1~4번째: 남은 기회 4,3,2,1", all(f"남은 기회 {n}번" in m for n, m in zip((4, 3, 2, 1), msgs)))
t = c.post("/admin/login", data={"pin": "0000"}, environ_base=PHONE).get_data(as_text=True)
check("5번째: 60초 막힘", "60초 동안 입력할 수 없어요" in t)
Clock.t += 30
t = c.post("/admin/login", data={"pin": TEST_PIN}, environ_base=PHONE).get_data(as_text=True)
check("막힌 동안 맞는 PIN도 거절 (남은 30초)", "30초 동안" in t and c.get("/admin", environ_base=PHONE).status_code == 302)
c2 = client()
r = c2.post("/admin/login", data={"pin": TEST_PIN}, environ_base=LOCAL)
check("다른 기기(노트북)는 영향 없음", r.status_code == 302 and c2.get("/admin", environ_base=LOCAL).status_code == 200)
Clock.t += 31
r = c.post("/admin/login", data={"pin": TEST_PIN}, environ_base=PHONE)
check("60초 지나면 다시 입력 가능", r.status_code == 302 and c.get("/admin", environ_base=PHONE).status_code == 200)
cc = client()
for i in range(3): cc.post("/admin/login", data={"pin": "1111"}, environ_base=PHONE2)
cc.post("/admin/login", data={"pin": TEST_PIN}, environ_base=PHONE2)
t = client().post("/admin/login", data={"pin": "1111"}, environ_base=PHONE2).get_data(as_text=True)
check("맞히면 틀린 횟수 초기화", "남은 기회 4번" in t)

# ── 4. 10분 무활동 로그아웃 ──
c = client(); c.post("/admin/login", data={"pin": TEST_PIN}, environ_base=PHONE)
Clock.t += 9 * 60; check("9분 뒤 클릭 → 열림 (시간 다시 셈)", c.get("/admin/records", environ_base=PHONE).status_code == 200)
Clock.t += 9 * 60; check("또 9분 뒤 → 열림", c.get("/admin", environ_base=PHONE).status_code == 200)
Clock.t += 10 * 60 + 1; check("10분 넘게 아무것도 안 하면 → 로그아웃", c.get("/admin", environ_base=PHONE).status_code == 302)
c = client(); c.post("/admin/login", data={"pin": TEST_PIN}, environ_base=PHONE)
Clock.t += 10 * 60 + 1
check("10분 넘으면 사진도 403", c.get("/captures/fake/1.jpg", environ_base=PHONE).status_code == 403)

# ── 5. 노트북: 사용자 모드로 = 로그아웃 ──
c = client(); c.post("/admin/login", data={"pin": TEST_PIN}, environ_base=LOCAL)
t = c.get("/admin", environ_base=LOCAL).get_data(as_text=True)
check("노트북 메뉴: 사용자 모드로 + 로그아웃 (POST 버튼)", 'name="to" value="user"' in t and "로그아웃" in t)
r = c.post("/admin/logout", data={"to": "user"}, environ_base=LOCAL)
check("'사용자 모드로' → 로그아웃 + / 로 이동", r.headers["Location"].endswith("/") and c.get("/admin", environ_base=LOCAL).status_code == 302)
c = client(); c.post("/admin/login", data={"pin": TEST_PIN}, environ_base=LOCAL)
c.get("/", environ_base=LOCAL)
check("브라우저 뒤로가기 등으로 / 를 열어도 로그아웃", c.get("/admin", environ_base=LOCAL).status_code == 302)
c = client(); c.post("/admin/login", data={"pin": TEST_PIN}, environ_base=PHONE)
c.get("/", environ_base=PHONE)
check("휴대폰에서 / 는 로그아웃 안 함 (관리자 모드로만 보냄)", c.get("/admin", environ_base=PHONE).status_code == 200)
r = c.post("/admin/logout", data={"to": "user"}, environ_base=PHONE)
check("휴대폰 to=user → 번호 입력으로 (사용자 모드 아님)", r.headers["Location"].endswith("/admin/login"))
check("/admin/logout GET → 405", client().get("/admin/logout", environ_base=LOCAL).status_code == 405)

# ── 6. 세션 열쇠·잘못된 파일 ──
check("세션 열쇠 32바이트 무작위", isinstance(dash.app.secret_key, bytes) and len(dash.app.secret_key) == 32)
Path(TMP / "bad.txt").write_text("not-a-hash", encoding="ascii"); dash.PIN_ABS = str(TMP / "bad.txt")
import logging; logging.disable(logging.CRITICAL)
r = client().post("/admin/login", data={"pin": "not-a-hash"}, environ_base=LOCAL)
check("PIN 파일이 해시가 아니면 아무도 못 들어감", r.status_code == 200)
logging.disable(logging.NOTSET)
check("진짜 data/admin_pin.txt 안 만듦", REAL_PIN.exists() == real_pin_before)
print(f"TOTAL: {sum(ok)}/{len(ok)}")

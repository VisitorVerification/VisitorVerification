# ── 경로 ──
DATA_DIR = "data"
DB_PATH = "data/visitor.db"
FACES_DIR = "data/faces"
CAPTURES_DIR = "data/captures"
MODELS_DIR = "models"

# ── 카메라·YOLO (B) ──
CAMERA_INDEX = 0
FRAME_WIDTH, FRAME_HEIGHT = 640, 480
WINDOW_NAME = "visitor"
YOLO_MODEL = "models/yolov8n.pt"   # 없으면 처음 실행할 때 이 위치로 자동 다운로드
YOLO_CONF = 0.5
YOLO_IMGSZ = 480
MIN_PERSON_HEIGHT = 120        # 픽셀. 이보다 작은(멀리 있는) 사람은 건너뜀
MIRROR = True                  # 화면을 거울처럼 좌우 반전 (보이는 화면만. 인식·저장은 원본)

# ── 얼굴 인식·판정 (A) ──
FACE_INTERVAL = 5              # 몇 프레임마다 얼굴 인식을 할지
MATCH_THRESHOLD = 0.5          # 임시값. 라이브러리를 정하면 A가 바꾸고 3주차 실험으로 확정
USE_CLAHE = False              # 3주차 실험 결과로 결정. 등록·인식에 똑같이 적용
VOTE_WINDOW = 5                # 최근 몇 번의 결과로 판정할지
VOTE_MIN = 4                   # 그중 몇 번 이상 같아야 확정할지
FACE_HINT_SEC = 2              # 얼굴을 못 찾은 지 몇 초부터 안내할지
UNKNOWN_TIMEOUT_SEC = 5        # 얼굴을 못 찾은 지 몇 초면 "인식 불가"로 확정할지
UNREGISTERED_MIN_SEC = 5       # 확인 시작 후 미등록으로 확정하기까지 최소 대기 시간
VERDICT_TIMEOUT_SEC = 10       # 같은 사람의 다수결 판정이 계속 보류될 때 최대 대기 시간

# ── 안내 (B) ──
COOLDOWN_SEC = 60              # 같은 사람 재안내·재기록 금지 시간 (등록자)
TRACK_GONE_SEC = 3             # 인식 불가: 추적 번호가 이만큼 안 보이면 화면을 떠난 것으로 보고 다시 기록할 수 있게
UNKNOWN_DEDUP_MIN = 5          # 미등록자 기록 중복 확인 범위 (분): 같은 얼굴은 이 시간 안에 1건
RECORD_COOLDOWN_SEC = 300      # 등록자 기록: 같은 사람은 처음 기록부터 이 시간 안에 새 기록을 만들지 않음
                               # (화면 안내·문 열기는 올 때마다. 문 열림·통과·닫힘은 그 1건에 이어 붙임)
MESSAGE_SEC = 5                # 카운터 안내 배너 표시 시간
WELCOME_SEC = 10               # 등록자 환영 안내 표시 시간
DEBUG_ON_START = True          # 켜자마자 디버그 화면 (사람 박스·이름표·FPS). d 키로 끄고 켬
DEBUG_SHOW_NAMES = False       # 디버그 이름표에 이름·거리 숫자 표시. 개발할 때만 True (사용자 화면은 "방문자 N · 상태")
FONT_PATH = "C:/Windows/Fonts/malgun.ttf"
MSG_WELCOME = "{name}님 환영합니다."
MSG_PASSAGE = "문이 열렸습니다. 통과해 주세요."
MSG_COUNTER = "카운터에 가서 문의하세요."
MSG_FACE_HINT = "얼굴이 보이도록 카메라를 바라봐 주세요."

# ── 아두이노 (B·C) ──
USE_ARDUINO = True            # 부품이 오기 전에는 False → FakeDoor 사용
SERIAL_PORT = "COM4"           # 장치 관리자에서 확인
SERIAL_BAUD = 9600

# ── 대시보드 (B) ──
DASHBOARD_HOST = "0.0.0.0"     # 같은 와이파이의 휴대폰에서 접속
DASHBOARD_PORT = 5000
ADMIN_PIN_FILE = "data/admin_pin.txt"   # 관리자 PIN 해시 (python -m dashboard.set_pin으로 만듦, git에 안 올라감)
PIN_MAX_TRIES = 5                       # 같은 기기에서 이만큼 틀리면
PIN_LOCK_SEC = 60                       # 이 시간(초) 동안 입력 막기
ADMIN_IDLE_MIN = 10                     # 관리자 모드에서 이 시간(분) 동안 아무것도 안 하면 로그아웃

# ── 웹 화면 (B): python main.py --web ──
WEB_WIDTH, WEB_HEIGHT = 1280, 960   # 브라우저로 보낼 화면 크기 (640×480의 2배, 안내 글자가 선명하게)
WEB_JPEG_QUALITY = 80               # JPEG 화질 (0~100)
WEB_STREAM_FPS = 15                 # 브라우저로 보내는 최대 장수 (초당)

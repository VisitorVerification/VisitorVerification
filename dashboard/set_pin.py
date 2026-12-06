"""관리자 PIN 정하기 (B): python -m dashboard.set_pin

숫자 4~6자리를 두 번 입력받아 scrypt 해시(소금값 포함)로 data/admin_pin.txt에 저장한다.
원래 번호는 어디에도 저장하지 않는다. 다시 실행하면 PIN이 바뀐다 (이미 로그인한 사람은 그대로, 다음 로그인부터 새 PIN).
"""
import getpass
import os

from werkzeug.security import generate_password_hash

from config import ADMIN_PIN_FILE

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIN_ABS = os.path.join(PROJECT_ROOT, ADMIN_PIN_FILE)


def valid_pin(pin: str) -> bool:
    """숫자(0~9)만, 4~6자리."""
    return len(pin) in (4, 5, 6) and all(c in "0123456789" for c in pin)


def save_pin(pin: str, path: str | None = None) -> None:
    """해시만 저장한다. path를 안 주면 PIN_ABS (부를 때의 값)."""
    path = path or PIN_ABS
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="ascii") as f:
        f.write(generate_password_hash(pin))


def main() -> None:
    pin = getpass.getpass("관리자 PIN (숫자 4~6자리, 입력해도 화면에 안 보임): ")
    if not valid_pin(pin):
        print("숫자 4~6자리로 입력해 주세요. 저장하지 않았습니다.")
        return
    if getpass.getpass("한 번 더 입력: ") != pin:
        print("두 번 입력한 번호가 다릅니다. 저장하지 않았습니다.")
        return
    save_pin(pin)
    print(f"저장했습니다: {PIN_ABS}")


if __name__ == "__main__":
    main()

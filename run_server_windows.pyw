from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "data"
LOG_DIR.mkdir(parents=True, exist_ok=True)
PORT = int(os.environ.get("DVC_PORT", "8765"))
LOG_PATH = LOG_DIR / f"server-{PORT}.log"


def main() -> None:
    with LOG_PATH.open("a", encoding="utf-8", buffering=1) as log:
        sys.stdout = log
        sys.stderr = log
        os.chdir(ROOT)
        try:
            from app.server import run

            run(
                host=os.environ.get("DVC_HOST", "127.0.0.1"),
                port=PORT,
            )
        except Exception:
            traceback.print_exc(file=log)
            raise


if __name__ == "__main__":
    main()

"""Convenient launcher for PhishGuard ML live risk-scoring dashboard."""

import os
from app.app import create_app
from src.config import get_config


def main() -> None:
    cfg = get_config()["app"]
    app = create_app()
    host = os.environ.get("HOST", str(cfg["host"]))
    port = int(os.environ.get("PORT", cfg["port"]))
    print(f"Starting PhishGuard ML Dashboard on http://{host}:{port}")
    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()

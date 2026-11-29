"""Load only known credentials from the project .env; never interpolate its values."""

import os
from pathlib import Path

from dotenv import dotenv_values


def load_credentials(path=None):
    path = Path(path) if path is not None else Path(__file__).resolve().parent.parent / ".env"
    if path.is_file():
        values = dotenv_values(path, encoding="utf-8-sig", interpolate=False)
        for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
            if values.get(name) and not os.environ.get(name):
                os.environ[name] = values[name]

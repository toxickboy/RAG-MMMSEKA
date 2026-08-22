"""Hugging Face Hub authentication helpers."""

from __future__ import annotations

import os


def configure_hf_auth() -> str | None:
    """Normalize supported Hugging Face token environment variables."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover
        pass
    else:
        load_dotenv()

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if token and not os.getenv("HUGGING_FACE_HUB_TOKEN"):
        os.environ["HUGGING_FACE_HUB_TOKEN"] = token
    return token


def hf_token_kwargs() -> dict[str, str]:
    """Return constructor kwargs for libraries that accept an explicit token."""
    token = configure_hf_auth()
    return {"token": token} if token else {}

"""Hosting mode detection and ZeroGPU duration rules for the web demo."""

from __future__ import annotations

import os


def _is_truthy(value: str | None) -> bool:
    return value is not None and value.strip().lower() in ("1", "t", "true")


def is_zero_gpu() -> bool:
    return _is_truthy(os.environ.get("SPACES_ZERO_GPU"))


HOSTED: bool = is_zero_gpu() or os.environ.get("DUNGEON_DEMO_HOSTED") == "1"

LOOKAHEAD_SIZES: tuple[str, ...] = ("tiny", "small", "medium", "large")

GPU_SECONDS: dict[str, int] = {
    "tiny": 15,
    "small": 15,
    "medium": 30,
    "large": 90,
}


def gpu_seconds(size: str) -> int:
    """Return the ZeroGPU duration budget (in seconds) for a dungeon size."""
    try:
        return GPU_SECONDS[size]
    except KeyError as exc:
        raise ValueError(f"Look-ahead GPU duration is not defined for size {size!r}.") from exc


def fix_server_function_requests() -> None:
    """Let the board's server functions work next to the `spaces` package.

    Gradio hands server functions a plain FastAPI request, while `spaces` (0.53) expects
    Gradio's own request object and fails without it. Call this after importing `spaces`.
    """
    import fastapi
    import gradio as gr
    from gradio import utils

    inner = utils.get_function_with_locals

    def get_function_with_locals(*args, **kwargs):
        request = kwargs.get("request")
        if isinstance(request, fastapi.Request):
            kwargs["request"] = gr.Request(request)
        return inner(*args, **kwargs)

    utils.get_function_with_locals = get_function_with_locals

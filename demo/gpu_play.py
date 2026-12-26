"""ZeroGPU look-ahead runner and Gradio event handler for hosted mode."""

from __future__ import annotations

try:
    import spaces
except ImportError:

    class _SpacesFallback:
        @staticmethod
        def GPU(fn=None, *, duration=None, size=None, **kwargs):
            if callable(fn):
                return fn
            return lambda f: f

    spaces = _SpacesFallback()

import multiprocessing
import os
import sys
import time
import traceback
from collections.abc import Generator
from typing import Any

import gradio as gr
import torch

import hosting

if hosting.HOSTED:
    torch.set_num_threads(1)

import engine  # noqa: E402,F401
from evaluate_dest import build_dest_model_from_checkpoint  # noqa: E402
from ppo import load_checkpoint  # noqa: E402
from runner import (  # noqa: E402
    BUSY_ERROR_MSG,
    INCOMPLETE_ERROR_MSG,
    default_checkpoint_path,
    default_num_threads,
    get_runner,
    play_game,
)

QUOTA_ERROR_MSG = (
    "Today's free look-ahead time is used up. The quick agent still works."
)

_NUM_THREADS = default_num_threads()
_MODEL: torch.nn.Module | None = None
_DEVICE: torch.device | None = None


def _load_hosted_model() -> tuple[torch.nn.Module, torch.device]:
    ckpt_path = default_checkpoint_path()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Agent checkpoint not found: {ckpt_path}")
    use_cuda = hosting.is_zero_gpu() or torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")
    ckpt = load_checkpoint(str(ckpt_path), device="cpu")
    model = build_dest_model_from_checkpoint(ckpt, device=dev)
    model.eval()
    return model, dev


if hosting.HOSTED:
    _MODEL, _DEVICE = _load_hosted_model()


def _friendly_error(exc: BaseException) -> str:
    cls_names = " ".join(c.__name__ for c in type(exc).__mro__).lower()
    text = str(exc).lower()
    if "quotaexceeded" in cls_names or "quota" in text:
        return QUOTA_ERROR_MSG
    if "queuetimeout" in cls_names or "queue timeout" in text or "queue is full" in text:
        return BUSY_ERROR_MSG
    traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
    return INCOMPLETE_ERROR_MSG


def _drop_inherited_connections() -> None:
    """Close browser connections that this forked process got from the web server.

    `spaces` (0.53) closes those it saw just before the fork, but one accepted in between stays
    open here. The server cannot really close it then, and a browser that reuses it waits forever.
    """
    if not hosting.is_zero_gpu() or multiprocessing.parent_process() is None:
        return
    try:
        from spaces.zero.utils import get_process_connections

        port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
        for conn in list(get_process_connections()):
            if conn.port == port:
                os.close(conn.fd)
    except Exception as exc:  # A missing internal helper must not stop the game.
        print(f"Could not close inherited connections: {exc}", file=sys.stderr)


@spaces.GPU(duration=lambda settings: hosting.gpu_seconds(settings["size"]))
def gpu_game(
    settings: dict[str, Any],
) -> Generator[tuple[list[int], list[int], int | None], None, None]:
    """Run one look-ahead game in the ZeroGPU worker process (or inline locally)."""
    _drop_inherited_connections()
    torch.set_num_threads(1)
    if _MODEL is None or _DEVICE is None:
        raise RuntimeError("Hosted GPU model is not loaded.")
    sent = 0
    last_yield = time.monotonic()
    for actions, ends, score in play_game(
        _MODEL, _DEVICE, settings, lookahead=True, num_threads=_NUM_THREADS
    ):
        # Each yield is a round trip between processes, and the game waits for it. So report
        # new moves a few times a second, and otherwise only often enough to notice a stop.
        waited = time.monotonic() - last_yield
        if score is None and waited < (0.25 if len(actions) > sent else 1.0):
            continue
        yield actions[sent:], ends, score
        sent = len(actions)
        last_yield = time.monotonic()


def run_event(evt: gr.EventData) -> Generator[None, None, None]:
    """Gradio event handler that claims and drives a hosted look-ahead job."""
    data = getattr(evt, "_data", None)
    if not isinstance(data, dict):
        return
    job_id = data.get("job")
    if not isinstance(job_id, str) or not job_id:
        return

    runner = get_runner()
    settings = runner.claim(job_id)
    if settings is None:
        return

    actions: list[int] = []
    final_score: int | None = None
    error_msg: str | None = None
    gen = None
    try:
        gen = gpu_game(settings)
        for new_actions, ends, score in gen:
            if new_actions:
                actions.extend(new_actions)
            keep_going = runner.update(job_id, actions, ends)
            if score is not None:
                final_score = int(score)
                if keep_going:
                    yield
                break
            if not keep_going:
                break
            yield
    except GeneratorExit:
        raise
    except Exception as exc:
        error_msg = _friendly_error(exc)
    finally:
        if gen is not None:
            try:
                gen.close()
            except Exception:
                pass
        runner.finish(job_id, final_score, error_msg)

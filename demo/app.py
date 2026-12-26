"""Gradio web demo for Random Walk Dungeon (play yourself or watch the agent)."""

from __future__ import annotations

import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

DEMO_DIR = Path(__file__).resolve().parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

import hosting  # noqa: E402

if hosting.HOSTED:
    try:
        import spaces  # noqa: F401,E402
    except ImportError:
        pass

import gradio as gr  # noqa: E402

import engine  # noqa: E402
from runner import get_runner  # noqa: E402

if hosting.HOSTED:
    import gpu_play  # noqa: E402

    hosting.fix_server_function_requests()

BOARD_DIR = DEMO_DIR / "board"


def _read_board_files() -> tuple[str, str, str]:
    rules_js = (BOARD_DIR / "rules.js").read_text(encoding="utf-8")
    board_js = (BOARD_DIR / "board.js").read_text(encoding="utf-8")
    board_html = (BOARD_DIR / "board.html").read_text(encoding="utf-8")
    board_css = (BOARD_DIR / "board.css").read_text(encoding="utf-8")
    js_on_load = rules_js + "\n" + board_js
    return board_html, board_css, js_on_load


def _err(exc: Exception) -> dict[str, str]:
    msg = str(exc).strip() or "Unexpected error."
    return {"error": msg}


def load_level(payload: Any) -> dict[str, Any]:
    try:
        return engine.load_level(payload)
    except Exception as exc:
        return _err(exc)


def start_agent(payload: Any) -> dict[str, Any]:
    try:
        if not isinstance(payload, dict):
            raise ValueError("Request must be an object.")
        return get_runner().start(payload.get("settings"), payload.get("lookahead", False))
    except Exception as exc:
        return _err(exc)


def poll_agent(payload: Any) -> dict[str, Any]:
    try:
        if not isinstance(payload, dict):
            raise ValueError("Request must be an object.")
        return get_runner().poll(payload.get("job"), payload.get("from", 0))
    except Exception as exc:
        return _err(exc)


def stop_agent(payload: Any) -> dict[str, Any]:
    try:
        if not isinstance(payload, dict):
            raise ValueError("Request must be an object.")
        return get_runner().stop(payload.get("job"))
    except Exception as exc:
        return _err(exc)


def finish_run(payload: Any) -> dict[str, Any]:
    try:
        if not isinstance(payload, dict):
            raise ValueError("Request must be an object.")
        return engine.finish_run(payload.get("settings"), payload.get("actions"))
    except Exception as exc:
        return _err(exc)


def _pack_state(
    size: str,
    danger: str,
    time_limit: str,
    shops: bool,
    seed: str,
    lookahead: bool,
) -> tuple[str, str]:
    raw_seed = str(seed or "").strip()
    try:
        cleaned = engine.clean_settings(
            {
                "size": size,
                "danger": danger,
                "time": time_limit,
                "shops": bool(shops),
                "seed": raw_seed,
            }
        )
        seed_out = cleaned["seed"]
        settings_out: dict[str, Any] = cleaned
    except ValueError:
        seed_out = raw_seed
        settings_out = {
            "size": size,
            "danger": danger,
            "time": time_limit,
            "shops": bool(shops),
            "seed": raw_seed,
        }
    value = json.dumps(
        {
            "settings": settings_out,
            "lookahead": bool(lookahead),
            "nonce": time.time_ns(),
        }
    )
    return value, seed_out


def _random_seed() -> str:
    return str(random.randint(engine.MIN_SEED, engine.MAX_SEED))


HOW_TO_PLAY_MD = """
Reach the orange exit door alive before time runs out, carrying as much gold as you can.
If you escape, your score is your gold plus 1; if you die or run out of time, your score is 0.

- **Tiles:** Cyan disc is you. Orange door is the exit. Violet stall is a shop.
  Red creature (`-N`) is a monster (once). Green bottle (`+N`) is a potion (once, capped at max health).
  Yellow coin (`N`) is gold (once). Dark red or green tinted tiles with a repeat icon hurt or heal on every entry.
  Orange arrows mark one-way passages. Edge numbers show the time cost of each move.
- **Controls:** Move with WASD or arrow keys (or tap/click an adjacent tile).
  Scroll or use +/- to zoom, drag to pan, click the minimap to jump, press R to restart.
  In Watch mode, Space plays or pauses the replay.
- **Shops:** Stand on a shop tile to buy extra time (`1`) or health (`2`) with gold.
  Purchases cost no time, prices rise after each purchase, and shop health can go above max health.
"""


def build_app() -> gr.Blocks:
    board_html, board_css, js_on_load = _read_board_files()
    initial_seed = _random_seed()
    initial_value, _ = _pack_state("medium", "normal", "normal", True, initial_seed, False)

    with gr.Blocks(title="Random Walk Dungeon") as demo:
        with gr.Row(equal_height=False):
            size = gr.Dropdown(
                choices=[(v.capitalize(), v) for v in engine.SIZES],
                value="medium",
                label="Size",
                scale=1,
                min_width=105,
            )
            danger = gr.Dropdown(
                choices=[(v.capitalize(), v) for v in engine.DANGERS],
                value="normal",
                label="Danger",
                scale=1,
                min_width=105,
            )
            time_limit = gr.Dropdown(
                choices=[(v.capitalize(), v) for v in engine.TIMES],
                value="normal",
                label="Time limit",
                scale=1,
                min_width=105,
            )
            shops = gr.Checkbox(value=True, label="Shops", scale=0, min_width=80)
            seed = gr.Textbox(
                value=initial_seed,
                label="Seed",
                max_lines=1,
                scale=1,
                min_width=120,
            )
            new_btn = gr.Button("New dungeon", scale=0, min_width=120)
            load_btn = gr.Button("Load this seed", scale=0, min_width=120)
            agent = gr.Radio(
                choices=[
                    ("Quick (network only)", False),
                    ("Look-ahead (stronger, slower)", True),
                ],
                value=False,
                label="Agent",
                scale=2,
                min_width=240,
            )

        if hosting.HOSTED:
            gr.Markdown(
                "Look-ahead uses a small daily allowance of free graphics card time per "
                "visitor and isn't available on full and huge dungeons; the quick agent "
                "and playing yourself are unlimited."
            )

        board = gr.HTML(
            value=initial_value,
            html_template=board_html,
            css_template=board_css,
            js_on_load=js_on_load,
            server_functions=[
                load_level,
                start_agent,
                poll_agent,
                stop_agent,
                finish_run,
            ],
            show_label=False,
            container=False,
            padding=False,
        )

        if hosting.HOSTED:
            board.submit(
                gpu_play.run_event,
                inputs=None,
                outputs=None,
                show_progress="hidden",
                concurrency_limit=4,
                trigger_mode="multiple",  # A new dungeon may start a run while the last one is stopping.
                queue=True,
            )

        with gr.Accordion("How to play", open=False):
            gr.Markdown(HOW_TO_PLAY_MD)

        def on_change(sz: str, dg: str, tm: str, sh: bool, sd: str, la: bool) -> str:
            val, _ = _pack_state(sz, dg, tm, sh, sd, la)
            return val

        def on_new(sz: str, dg: str, tm: str, sh: bool, la: bool) -> tuple[str, str]:
            sd = _random_seed()
            val, seed_out = _pack_state(sz, dg, tm, sh, sd, la)
            return seed_out, val

        def on_load(sz: str, dg: str, tm: str, sh: bool, sd: str, la: bool) -> tuple[str, str]:
            val, seed_out = _pack_state(sz, dg, tm, sh, sd, la)
            return seed_out, val

        for ctrl in (size, danger, time_limit, shops, agent):
            ctrl.change(
                on_change,
                inputs=[size, danger, time_limit, shops, seed, agent],
                outputs=[board],
                show_progress="hidden",
            )

        new_btn.click(
            on_new,
            inputs=[size, danger, time_limit, shops, agent],
            outputs=[seed, board],
            show_progress="hidden",
        )
        load_btn.click(
            on_load,
            inputs=[size, danger, time_limit, shops, seed, agent],
            outputs=[seed, board],
            show_progress="hidden",
        )
        seed.submit(
            on_load,
            inputs=[size, danger, time_limit, shops, seed, agent],
            outputs=[seed, board],
            show_progress="hidden",
        )

        if hosting.HOSTED:
            demo.queue(max_size=32)

    return demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Random Walk Dungeon web demo.")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser.",
    )
    args = parser.parse_args(argv)

    demo = build_app()
    if hosting.HOSTED:
        demo.launch()
    else:
        port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
        demo.launch(
            server_name="127.0.0.1",
            server_port=port,
            share=False,
            inbrowser=not args.no_browser,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

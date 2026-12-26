"""Assemble a self-contained Hugging Face ZeroGPU Space folder in build/space."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
MARKER_NAME = ".dungeon-space"
MAX_MODEL_BYTES = 20 * 1024 * 1024
MAX_SPACE_BYTES = 25 * 1024 * 1024

RUNTIME_LEARN_FILES: tuple[str, ...] = (
    "dungeon_env.py",
    "dest_env.py",
    "dest_search.py",
    "model.py",
    "dest_model.py",
    "ppo.py",
    "evaluate.py",
    "evaluate_dest.py",
)

SOURCE_DIRS: tuple[str, ...] = (
    "src/world",
    "src/sim",
    "src/agent",
)

DEMO_SKIP_DIRS: set[str] = {".venv", "__pycache__"}
DEMO_SKIP_FILES: set[str] = {"dev.html", "make_space.py", "test_rules.mjs"}

ROOT_APP_PY = '''"""Hugging Face Space entry point for Random Walk Dungeon."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

ROOT_DIR = Path(__file__).resolve().parent
DEMO_DIR = ROOT_DIR / "demo"
os.environ.setdefault("DUNGEON_DEMO_CHECKPOINT", str(ROOT_DIR / "model" / "agent.pt"))

try:
    import spaces  # noqa: F401
except ImportError:
    pass

if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from build_engine import ensure_engine  # noqa: E402

ensure_engine()

_spec = importlib.util.spec_from_file_location(
    "dungeon_demo_app", DEMO_DIR / "app.py"
)
if _spec is None or _spec.loader is None:
    raise RuntimeError("Could not load demo/app.py")
_demo_app = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_demo_app)

if __name__ == "__main__":
    raise SystemExit(_demo_app.main(["--no-browser"]))
'''

REQUIREMENTS_TXT = """numpy==2.5.5
torch==2.11.0
spaces
"""

PACKAGES_TXT = """g++
"""

SPACE_README_MD = """---
title: Random Walk Dungeon
emoji: 🗝️
colorFrom: indigo
colorTo: yellow
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
short_description: Play or watch a neural agent explore random dungeons.
---

Random Walk Dungeon is a grid-based planning game where you know the whole map
and try to reach the exit alive before time runs out while carrying as much gold
as possible. You can play dungeons yourself or watch a trained neural agent side
by side against a greedy baseline using the exact same C++ rules engine.

The quick agent runs on CPU and is unlimited. Optional look-ahead search runs
on a free ZeroGPU allocation when available and uses a small daily allowance per
visitor on tiny through large dungeons.

Source code and write-up: https://github.com/sigmundr6/random-walk-dungeon
"""


def _prepare_out_dir(out_dir: Path) -> None:
    marker = out_dir / MARKER_NAME
    if out_dir.exists():
        if not out_dir.is_dir():
            raise RuntimeError(f"Output path exists and is not a directory: {out_dir}")
        entries = list(out_dir.iterdir())
        if entries and not marker.is_file():
            raise RuntimeError(
                f"Refusing to delete {out_dir}: missing marker file {MARKER_NAME}."
            )
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text("random-walk-dungeon space bundle\n", encoding="utf-8")


def _copy_demo(src_root: Path, out_dir: Path) -> None:
    demo_src = src_root / "demo"
    demo_dst = out_dir / "demo"
    for path in sorted(demo_src.rglob("*")):
        rel = path.relative_to(demo_src)
        if any(part in DEMO_SKIP_DIRS for part in rel.parts):
            continue
        if path.is_dir():
            continue
        name = path.name
        if name in DEMO_SKIP_FILES:
            continue
        if name.startswith("test_") and name.endswith(".py"):
            continue
        if name.endswith(".pyc"):
            continue
        dest = demo_dst / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)


def _copy_learn(src_root: Path, out_dir: Path) -> None:
    learn_src = src_root / "learn"
    learn_dst = out_dir / "learn"
    learn_dst.mkdir(parents=True, exist_ok=True)
    for name in RUNTIME_LEARN_FILES:
        src_file = learn_src / name
        if not src_file.is_file():
            raise FileNotFoundError(f"Missing runtime learn module: {src_file}")
        shutil.copy2(src_file, learn_dst / name)


def _copy_sources(src_root: Path, out_dir: Path) -> None:
    for rel_dir in SOURCE_DIRS:
        src_dir = src_root / rel_dir
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Missing C++ source directory: {src_dir}")
        for path in sorted(src_dir.rglob("*")):
            if path.is_dir():
                continue
            if path.suffix not in (".h", ".hpp", ".cpp"):
                continue
            dest = out_dir / path.relative_to(src_root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)


def _export_checkpoint(ckpt_path: Path, out_path: Path) -> int:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError(f"Unexpected checkpoint format: {ckpt_path}")

    raw_state = ckpt["model"]
    slim_state = {
        k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
        for k, v in raw_state.items()
    }
    slim: dict[str, object] = {"model": slim_state}
    if "model_config" in ckpt:
        slim["model_config"] = ckpt["model_config"]
    for key, value in ckpt.items():
        if key.endswith("_names"):
            slim[key] = list(value)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, str(out_path))

    size = out_path.stat().st_size
    if size >= MAX_MODEL_BYTES:
        raise RuntimeError(
            f"Exported model is {size / (1024 * 1024):.2f} MB (must be < 20 MB)."
        )

    # Verify the exported file loads cleanly under weights_only=True.
    reloaded = torch.load(str(out_path), map_location="cpu", weights_only=True)
    if "model" not in reloaded:
        raise RuntimeError("Reloaded model/agent.pt is missing 'model' key.")
    return size


def assemble_space(checkpoint_path: Path, out_dir: Path) -> tuple[list[tuple[str, int]], int]:
    _prepare_out_dir(out_dir)
    _copy_demo(REPO_ROOT, out_dir)
    _copy_learn(REPO_ROOT, out_dir)
    _copy_sources(REPO_ROOT, out_dir)
    _export_checkpoint(checkpoint_path, out_dir / "model" / "agent.pt")

    (out_dir / "app.py").write_text(ROOT_APP_PY, encoding="utf-8")
    (out_dir / "requirements.txt").write_text(REQUIREMENTS_TXT, encoding="utf-8")
    (out_dir / "packages.txt").write_text(PACKAGES_TXT, encoding="utf-8")
    (out_dir / "README.md").write_text(SPACE_README_MD, encoding="utf-8")

    files: list[tuple[str, int]] = []
    total = 0
    for path in sorted(out_dir.rglob("*")):
        if path.is_file():
            sz = path.stat().st_size
            files.append((path.relative_to(out_dir).as_posix(), sz))
            total += sz
    if total >= MAX_SPACE_BYTES:
        raise RuntimeError(
            f"Assembled space is {total / (1024 * 1024):.2f} MB (must be < 25 MB)."
        )
    return files, total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Assemble a Hugging Face ZeroGPU Space folder."
    )
    parser.add_argument(
        "--checkpoint",
        default=str(REPO_ROOT / "runs" / "shops" / "last.pt"),
        help="Path to the training checkpoint to export (default: runs/shops/last.pt).",
    )
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "build" / "space"),
        help="Output directory for the Space folder (default: build/space).",
    )
    args = parser.parse_args(argv)

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = REPO_ROOT / ckpt_path
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    files, total = assemble_space(ckpt_path, out_dir)
    print(f"Assembled Space at {out_dir}:")
    for rel, sz in files:
        if sz >= 1024 * 1024:
            print(f"  {rel:45s} {sz / (1024 * 1024):6.2f} MB")
        elif sz >= 1024:
            print(f"  {rel:45s} {sz / 1024:6.1f} KB")
        else:
            print(f"  {rel:45s} {sz:6d} B")
    print(f"Total: {len(files)} files, {total / (1024 * 1024):.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

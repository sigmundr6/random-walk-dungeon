"""Build the C++ dungeon_env shared library on Linux when it is not yet present."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENGINE_SOURCES: tuple[str, ...] = (
    # dungeon_core
    "src/world/Dungeon.cpp",
    "src/world/RandomWalkGenerator.cpp",
    "src/sim/Level.cpp",
    "src/sim/SafeRoute.cpp",
    "src/sim/LevelGenerator.cpp",
    # dungeon_agent
    "src/agent/Reward.cpp",
    "src/agent/ExactSolver.cpp",
    "src/agent/QLearning.cpp",
    "src/agent/GreedyPlayer.cpp",
    "src/agent/SafeMoves.cpp",
    "src/agent/Observation.cpp",
    "src/agent/BatchEnv.cpp",
    "src/agent/DestEnv.cpp",
    "src/agent/DestSearch.cpp",
    # dungeon_env C API
    "src/agent/env_api.cpp",
)

LIBRARY_CANDIDATES: tuple[str, ...] = (
    "dungeon_env.dll",
    "libdungeon_env.dll",
    "Release/dungeon_env.dll",
    "dungeon_env.so",
    "libdungeon_env.so",
    "libdungeon_env.dylib",
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _has_existing_library(build_dir: Path) -> bool:
    return any((build_dir / rel).is_file() for rel in LIBRARY_CANDIDATES)


def _run_compiler(cmd: list[str], cwd: Path) -> None:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if proc.returncode != 0:
        detail = "\n".join(
            part for part in (proc.stdout.strip(), proc.stderr.strip()) if part
        )
        raise RuntimeError(
            f"Compiler command failed (rc={proc.returncode}): {' '.join(cmd)}"
            + (f"\n{detail}" if detail else "")
        )


def ensure_engine() -> None:
    """Compile build/libdungeon_env.so on Linux if no engine library exists yet."""
    if os.environ.get("DUNGEON_ENV_LIB"):
        return

    root = _repo_root()
    build_dir = root / "build"
    if _has_existing_library(build_dir):
        return

    if sys.platform != "linux":
        return

    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("Could not find g++ on PATH to build libdungeon_env.so.")

    build_dir.mkdir(parents=True, exist_ok=True)
    target_so = build_dir / "libdungeon_env.so"
    tmp_so = build_dir / f"libdungeon_env.so.tmp.{os.getpid()}"
    obj_dir = Path(tempfile.mkdtemp(prefix="dungeon_env_obj_", dir=str(build_dir)))

    try:
        jobs: list[tuple[str, Path]] = []
        for idx, rel in enumerate(ENGINE_SOURCES):
            src_path = root / rel
            if not src_path.is_file():
                raise FileNotFoundError(f"Missing C++ source file: {src_path}")
            jobs.append((rel, obj_dir / f"{idx:02d}_{src_path.stem}.o"))

        def compile_one(item: tuple[str, Path]) -> Path:
            rel, obj_path = item
            cmd = [
                compiler,
                "-std=c++20",
                "-O2",
                "-fPIC",
                "-DDUNGEON_ENV_EXPORTS",
                "-Isrc",
                "-c",
                rel,
                "-o",
                str(obj_path),
            ]
            _run_compiler(cmd, root)
            return obj_path

        with ThreadPoolExecutor(max_workers=4) as pool:
            objects = list(pool.map(compile_one, jobs))

        link_cmd = [
            compiler,
            "-shared",
            "-pthread",
            *[str(obj) for obj in objects],
            "-o",
            str(tmp_so),
        ]
        _run_compiler(link_cmd, root)
        os.replace(tmp_so, target_so)
    except Exception:
        tmp_so.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(obj_dir, ignore_errors=True)

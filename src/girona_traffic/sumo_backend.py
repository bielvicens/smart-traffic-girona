"""Locate the SUMO installation."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

WINDOWS_SUMO_HOME = Path(r"C:\Program Files (x86)\Eclipse\Sumo")


def find_sumo_binary(gui: bool = False) -> str:
    name = "sumo-gui" if gui else "sumo"
    binary = shutil.which(name)
    if binary:
        return binary

    executable = f"{name}.exe" if os.name == "nt" else name
    homes = [os.environ.get("SUMO_HOME"), WINDOWS_SUMO_HOME]
    for home in homes:
        if home:
            candidate = Path(home) / "bin" / executable
            if candidate.exists():
                return str(candidate)

    raise RuntimeError(f"Could not find {name}. Set SUMO_HOME or add SUMO/bin to PATH.")

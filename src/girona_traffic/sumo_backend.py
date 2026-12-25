"""Locate SUMO, load libsumo or traci, and build the command line of a run."""

from __future__ import annotations

import importlib
import itertools
import os
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

from girona_traffic.scenarios import NETWORK_FILE

WINDOWS_SUMO_HOME = Path(r"C:\Program Files (x86)\Eclipse\Sumo")
BACKENDS = ("libsumo", "traci")

_labels = itertools.count()


def _sumo_homes() -> list[Path]:
    home = os.environ.get("SUMO_HOME")
    return ([Path(home)] if home else []) + [WINDOWS_SUMO_HOME]


def find_sumo_binary(gui: bool = False) -> str:
    name = "sumo-gui" if gui else "sumo"
    binary = shutil.which(name)
    if binary:
        return binary

    executable = f"{name}.exe" if os.name == "nt" else name
    for home in _sumo_homes():
        candidate = home / "bin" / executable
        if candidate.exists():
            return str(candidate)

    raise RuntimeError(f"Could not find {name}. Set SUMO_HOME or add SUMO/bin to PATH.")


def load_backend(name: str = "libsumo") -> ModuleType:
    if name not in BACKENDS:
        raise ValueError(f"Backend must be one of {BACKENDS}, got {name!r}.")
    try:
        return importlib.import_module(name)
    except ImportError:
        # On Windows libsumo may need the DLLs of the SUMO installation (when the
        # installed sumo-data version does not match it).
        directory = next((h / "bin" for h in _sumo_homes() if (h / "bin").is_dir()), None)
        if name != "libsumo" or os.name != "nt" or directory is None:
            raise
        os.add_dll_directory(str(directory))
        return importlib.import_module(name)


def sumo_arguments(
    route_file: Path,
    seed: int,
    *,
    additional_files: tuple[Path, ...] = (),
    rerouting: bool = False,
    output_dir: Path | None = None,
    fcd: tuple[Path, int] | None = None,
) -> list[str]:
    """SUMO options for one run. Outputs and emissions are only produced with `output_dir`.

    `fcd` is a file for the vehicle positions and the second at which to start writing them.
    """
    arguments = [
        "--net-file",
        str(NETWORK_FILE),
        "--route-files",
        str(route_file),
        "--begin",
        "0",
        "--step-length",
        "1",
        "--time-to-teleport",
        "-1",
        "--seed",
        str(seed),
        "--no-step-log",
        "true",
        "--no-warnings",
        "true",
        "--duration-log.disable",
        "true",
    ]
    if additional_files:
        arguments += ["--additional-files", ",".join(str(file) for file in additional_files)]
    if rerouting:
        arguments += ["--device.rerouting.mode", "8"]
    if fcd is not None:
        path, begin = fcd
        arguments += ["--fcd-output", str(path), "--device.fcd.begin", str(begin)]
    if output_dir is not None:
        arguments += [
            "--tripinfo-output",
            str(output_dir / "tripinfo.xml"),
            "--tripinfo-output.write-unfinished",
            "true",
            "--tripinfo-output.write-undeparted",
            "true",
            "--summary-output",
            str(output_dir / "summary.xml"),
            "--device.emissions.probability",
            "1",
        ]
    return arguments


def start_sumo(backend: str, arguments: list[str]) -> Any:
    """Start a simulation and return its connection (the module itself for libsumo)."""
    module = load_backend(backend)
    if backend == "libsumo":
        if module.isLoaded():
            raise RuntimeError(
                "libsumo runs one simulation per process; close the other environment first."
            )
        module.start(["sumo", *arguments])
        return module
    label = f"girona_{next(_labels)}"
    module.start([find_sumo_binary(), *arguments], label=label)
    return module.getConnection(label)

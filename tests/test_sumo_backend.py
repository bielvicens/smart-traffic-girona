from __future__ import annotations

import importlib
import os
import shutil

import pytest

from girona_traffic import sumo_backend
from girona_traffic.sumo_backend import find_sumo_binary, load_backend, sumo_arguments


def test_binary_is_found_through_sumo_home(tmp_path, monkeypatch) -> None:
    executable = "sumo.exe" if os.name == "nt" else "sumo"
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / executable).touch()
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setenv("SUMO_HOME", str(tmp_path))

    assert find_sumo_binary() == str(tmp_path / "bin" / executable)


@pytest.mark.skipif(os.name != "nt", reason="DLL directories are a Windows concept")
def test_windows_retries_libsumo_with_the_sumo_dll_directory(tmp_path, monkeypatch) -> None:
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("SUMO_HOME", str(tmp_path))
    added, attempts = [], []
    monkeypatch.setattr(os, "add_dll_directory", added.append)
    real_import = importlib.import_module

    def fail_once(name, *args):
        if name != "libsumo":
            return real_import(name, *args)
        attempts.append(name)
        if len(attempts) == 1:
            raise ImportError("DLL load failed")
        return "libsumo module"

    monkeypatch.setattr(sumo_backend.importlib, "import_module", fail_once)

    assert load_backend("libsumo") == "libsumo module"
    assert added == [str(tmp_path / "bin")]


def test_unknown_backend_is_an_error() -> None:
    with pytest.raises(ValueError):
        load_backend("other")


def test_outputs_and_emissions_are_only_requested_for_evaluation(tmp_path) -> None:
    training = sumo_arguments(tmp_path / "r.rou.xml", seed=3)
    evaluation = sumo_arguments(tmp_path / "r.rou.xml", seed=3, output_dir=tmp_path)

    for arguments in (training, evaluation):
        assert arguments[arguments.index("--time-to-teleport") + 1] == "-1"
        assert arguments[arguments.index("--seed") + 1] == "3"
    assert "--tripinfo-output" not in training
    assert "--device.emissions.probability" not in training
    for option in (
        "--tripinfo-output.write-unfinished",
        "--tripinfo-output.write-undeparted",
        "--device.emissions.probability",
        "--summary-output",
    ):
        assert option in evaluation

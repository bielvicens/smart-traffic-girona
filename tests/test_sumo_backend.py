from __future__ import annotations

import os
import shutil

from girona_traffic.sumo_backend import find_sumo_binary


def test_binary_is_found_through_sumo_home(tmp_path, monkeypatch) -> None:
    executable = "sumo.exe" if os.name == "nt" else "sumo"
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / executable).touch()
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setenv("SUMO_HOME", str(tmp_path))

    assert find_sumo_binary() == str(tmp_path / "bin" / executable)

from __future__ import annotations

import json
from pathlib import Path


def test_cli_run_creates_outputs(tmp_path: Path):
    from lobsim.cli import main

    out = tmp_path / "results"
    rc = main([
        "run", "--steps", "200", "--seed", "0",
        "--out", str(out), "--no-plots",
    ])
    assert rc == 0
    assert (out / "history.csv").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert "final_pnl" in summary
    assert "adverse_selection" in summary

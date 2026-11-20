"""Smoke-run every script in examples/ at a tiny size.

Each example reads ``PYSMC_EXAMPLE_QUICK=1`` and shrinks its particle and iteration counts. The
scripts run in a subprocess from a temporary directory, so the plots they save don't land in the
repository. An example whose optional dependencies (plotting, Stan, MPI) aren't installed is
skipped, not failed. ``examples/functionality/`` is excluded: those research scripts don't run
against the current API (see the overhaul plan).

These tests are opt-in: ``pytest -m examples``.
"""

import ast
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples"
SCRIPTS = sorted(p for p in EXAMPLES.rglob("*.py") if "functionality" not in p.parts)

# Names imported from pysmc that need an optional dependency.
PYSMC_EXTRAS = {
    "StanModel": "bridgestan",
    "load_stan_ground_truth": "bridgestan",
    "pysmc.executor.mpi": "mpi4py",
}

pytestmark = pytest.mark.examples


def missing_dependencies(script: Path) -> list[str]:
    """Modules the script imports that aren't installed."""
    tree = ast.parse(script.read_text(), filename=str(script))
    needed = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                needed.add(alias.name.split(".")[0])
                needed.add(PYSMC_EXTRAS.get(alias.name, ""))
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            needed.add(node.module.split(".")[0])
            needed.add(PYSMC_EXTRAS.get(node.module, ""))
            needed.update(PYSMC_EXTRAS.get(alias.name, "") for alias in node.names)
    needed.discard("")
    return sorted(m for m in needed if importlib.util.find_spec(m) is None)


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: str(p.relative_to(EXAMPLES)))
def test_example_runs(script, tmp_path):
    missing = missing_dependencies(script)
    if missing:
        pytest.skip(f"needs {', '.join(missing)}")

    env = {
        **os.environ,
        "PYSMC_EXAMPLE_QUICK": "1",
        "MPLBACKEND": "Agg",
        "PYTHONPATH": os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")]),
    }
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, (
        f"{script.relative_to(REPO)} exited with {result.returncode}:\n{result.stderr[-3000:]}"
    )

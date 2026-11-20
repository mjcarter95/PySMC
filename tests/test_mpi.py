"""Run tests/mpi_check.py on several MPI ranks.

Opt in with ``pytest -m mpi``. Skipped unless mpi4py is installed and an ``mpiexec`` or
``mpirun`` launcher is on the PATH. The script runs under ``python -m mpi4py``, so an exception on
one rank aborts them all; the timeout catches a collective that one rank never reaches.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LAUNCHER = shutil.which("mpiexec") or shutil.which("mpirun")

pytestmark = [
    pytest.mark.mpi,
    pytest.mark.skipif(importlib.util.find_spec("mpi4py") is None, reason="needs mpi4py"),
    pytest.mark.skipif(LAUNCHER is None, reason="needs mpiexec or mpirun"),
]


@pytest.mark.parametrize("num_procs", [2, 4])
def test_samplers_on_mpi_ranks(num_procs):
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")]),
    }
    command = [LAUNCHER, "-n", str(num_procs), sys.executable, "-m", "mpi4py"]
    command.append(str(REPO / "tests" / "mpi_check.py"))
    try:
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        pytest.fail(f"timed out on {num_procs} ranks: a rank is probably stuck in a collective")
    print(result.stdout)
    assert result.returncode == 0, f"failed on {num_procs} ranks:\n{result.stderr[-3000:]}"

"""Sphinx configuration for the PySMC docs. Build with: sphinx-build docs docs/_build/html"""

import sys
import warnings
from pathlib import Path

# Document the package in this checkout, not an installed copy.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Optional dependencies warn on import when missing; that is expected in a docs build.
warnings.filterwarnings("ignore", message=".*is not installed.*")

project = "PySMC"
author = "Matthew Carter, Lee Devlin, Peter Green, Simon Maskell"
release = "1.0.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx.ext.todo",
    "myst_parser",
]

# Optional dependencies: document the modules that use them without installing them.
autodoc_mock_imports = ["bridgestan", "mpi4py", "SMCComponents", "smccomponents", "matplotlib"]

autosummary_generate = True
autosummary_imported_members = False
autodoc_default_options = {"members": True, "show-inheritance": True, "member-order": "bysource"}
autodoc_typehints = "description"
autoclass_content = "both"
napoleon_google_docstring = True
napoleon_numpy_docstring = True

myst_enable_extensions = ["dollarmath", "colon_fence"]
myst_heading_anchors = 3

templates_path = ["_templates"]
exclude_patterns = ["_build"]

html_theme = "furo"
html_title = "PySMC"

# Sphinx configuration for EarthVec documentation.

import os
import sys

sys.path.insert(0, os.path.abspath("../.."))

project = "EarthVec"
copyright = "2025-2026, EarthVec contributors"
author = "Faye Wang & EarthVec contributors"
release = "0.2.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
]

try:
    import myst_parser  # noqa: F401

    extensions.append("myst_parser")
    source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
except ImportError:
    source_suffix = {".rst": "restructuredtext"}

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

try:
    import furo  # noqa: F401

    html_theme = "furo"
except ImportError:
    html_theme = "alabaster"

html_static_path = ["_static"]
autodoc_member_order = "bysource"
napoleon_google_docstring = True
napoleon_numpy_docstring = True

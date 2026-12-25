"""Sphinx configuration for the Tempest documentation site."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

project = "Tempest"
author = "Md Ashfaq Salehin, George Parisis, Luc Berthouze"
release = version = (ROOT / "version_number.txt").read_text().strip()

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "myst_parser",
    "sphinx_copybutton",
    "sphinx_design",
]
exclude_patterns = ["_build", "_templates", "MACOS_PUBLISHING.md"]
myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3

autosummary_generate = True
templates_path = ["_templates"]
toc_object_entries = False
autodoc_docstring_signature = True
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_rtype = False

html_theme = "pydata_sphinx_theme"
html_title = "Tempest"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_baseurl = "https://ashfaq1701.github.io/tempest/"
html_show_sourcelink = False
html_theme_options = {
    "logo": {"text": "Tempest"},
    "icon_links": [
        {"name": "GitHub", "url": "https://github.com/ashfaq1701/tempest", "icon": "fa-brands fa-github"},
        {"name": "PyPI", "url": "https://pypi.org/project/tempest-rw/", "icon": "fa-brands fa-python"},
    ],
    "navbar_align": "left",
    "show_toc_level": 2,
    "footer_start": ["copyright"],
    "footer_end": [],
}
html_sidebars = {"index": [], "getting-started": []}
copyright = f"2026, {author}"

# pybind11 spells out every implicit conversion it accepts. Show plain types.
_SIGNATURE_RULES = [
    (r"\bself: [\w.]+(?:, )?", ""),
    (r"(?:typing\.)?SupportsInt \| (?:typing\.)?SupportsIndex", "int"),
    (r"(?:typing\.)?SupportsFloat \| (?:typing\.)?SupportsIndex", "float"),
    (r"(?:typing\.)?Annotated\[(?:numpy\.typing\.)?ArrayLike, [\w.]+\]", "array_like"),
    (r"(?:numpy\.typing\.)?NDArray\[[\w.]+\]", "ndarray"),
    (r"collections\.abc\.Sequence", "Sequence"),
    (r"\btyping\.", ""),
    (r"_tempest\.", ""),
]


def _simplify(text):
    for pattern, replacement in _SIGNATURE_RULES:
        text = re.sub(pattern, replacement, text)
    return text


def simplify_signature(app, what, name, obj, options, signature, return_annotation):
    if signature is None:
        return None
    return _simplify(signature), _simplify(return_annotation) if return_annotation else None


def setup(app):
    # Run after autodoc has extracted the signature from the pybind11 docstring.
    app.connect("autodoc-process-signature", simplify_signature)

"""Generate docs/api from the compiled module. Run through docs/build.sh.

Each public method gets its own page and is listed under the first section whose
pattern matches its name. Methods that match nothing go under "Other", so a new
method is always documented; add a pattern here to place it somewhere better.
"""
import inspect
import re
import shutil
from pathlib import Path

import tempest

API_DIR = Path(__file__).resolve().parent / "api"

SECTIONS = [
    ("Add and remove data", r"add_|set_|clear$"),
    ("Sample walks", r"get_random_walks"),
    ("Query history", r"get_latest_|get_\w+_counts$|get_node_degrees$"),
    ("Inspect and export", r"get_|to_"),
    ("Other", r""),
]

INTRO = """\
API reference
=============

Everything is imported from ``tempest``. Most programs only need the
:py:class:`~tempest.Tempest` class.

.. currentmodule:: tempest
"""


def public_methods(cls):
    return [name for name in vars(cls) if not name.startswith("_")]


def section(title, names, template):
    lines = ["", title, "-" * len(title), "", ".. autosummary::"]
    lines += ["   :toctree: generated", f"   :template: {template}", ""]
    return "\n".join(lines + [f"   {name}" for name in names]) + "\n"


def main():
    groups = {title: [] for title, _ in SECTIONS}
    for name in public_methods(tempest.Tempest):
        title = next(t for t, pattern in SECTIONS if re.match(pattern, name))
        groups[title].append(f"Tempest.{name}")

    page = INTRO + section("Create a graph", ["Tempest"], "graph.rst")
    for title, names in groups.items():
        if names:
            page += section(title, names, "method.rst")

    helpers = [
        name
        for name, cls in inspect.getmembers(tempest, inspect.isclass)
        if cls.__module__ == "_tempest" and name != "Tempest"
    ]
    page += section("Helper classes", helpers, "helper.rst")

    # Start clean so pages for removed methods do not linger.
    shutil.rmtree(API_DIR, ignore_errors=True)
    API_DIR.mkdir()
    (API_DIR / "index.rst").write_text(page)
    print(f"{sum(map(len, groups.values()))} methods, {len(helpers)} helper classes")


if __name__ == "__main__":
    main()

"""Run every ``python`` block in the docs. Run through docs/build.sh.

Blocks on one page share a namespace. What a block prints must match the
``output`` block that follows it.
"""
import contextlib
import io
import re
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent
BLOCK = re.compile(
    r"^```python\n(?P<code>.*?)^```$"
    r"|^```\{code-block\} text\n:class: output\n\n(?P<output>.*?)^```$",
    re.M | re.S,
)


def check_page(path):
    """Return a list of problems found on one page."""
    text = path.read_text()
    namespace, problems, printed = {}, [], ""
    for block in BLOCK.finditer(text):
        line = text[: block.start()].count("\n") + 1
        where = f"{path.relative_to(DOCS)}:{line}"
        if block["code"] is not None:
            buffer = io.StringIO()
            try:
                with contextlib.redirect_stdout(buffer):
                    exec(compile(block["code"], where, "exec"), namespace)
            except Exception as error:
                return problems + [f"{where}: {type(error).__name__}: {error}"]
            printed = buffer.getvalue()
        elif printed.strip() != block["output"].strip():
            problems.append(f"{where}: expected\n{block['output']}got\n{printed}")
    return problems


def main():
    pages = [DOCS / "index.md", DOCS / "getting-started.md"]
    pages += sorted(DOCS.glob("guide/*.md")) + sorted(DOCS.glob("examples/*.md"))
    problems = [problem for page in pages for problem in check_page(page)]
    print("\n".join(problems) or f"{len(pages)} pages passed")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())

"""
Put the site together in _site/: python site/build.py
To look at it: python -m http.server -d _site
"""
import html
import pathlib
import shutil
import zipfile

SITE = pathlib.Path(__file__).parent
PACKAGE = SITE.parent / "autodidax"

def read_cell(path):
    """The first line of an example is its title, and the second one its description."""
    title, description, *code = path.read_text().splitlines()
    assert title.startswith("# ") and description.startswith("# "), path
    return title[2:], description[2:], "\n".join(code)

def editor(code, label):
    return (f'<div class="cell"><textarea spellcheck="false" autocapitalize="off" aria-label="{html.escape(label)}" '
            f'rows="{len(code.splitlines())}">{html.escape(code)}</textarea>'
            '<button class="run" type="button" disabled>Run</button><pre class="out" aria-live="polite" hidden></pre></div>')

def render():
    cells = []
    for path in sorted((SITE / "cells").glob("*.py")):
        title, description, code = read_cell(path)
        cells.append(f"<article><h3>{html.escape(title)}</h3><p>{html.escape(description)}</p>{editor(code, title)}</article>")
    page = (SITE / "index.html").read_text()
    own = (SITE / "own_interpreter.py").read_text().rstrip()
    return page.replace("<!-- cells -->", "\n".join(cells)).replace(
        "<!-- own interpreter -->", editor(own, "Your own interpreter"))

def build(out):
    out = pathlib.Path(out)
    if out.exists(): shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "index.html").write_text(render())
    for name in ["style.css", "main.js", "worker.js", "demos.py"]:
        shutil.copy(SITE / name, out / name)
    with zipfile.ZipFile(out / "autodidax.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(PACKAGE.rglob("*.py")):
            if "tests" not in path.parts:
                z.write(path, path.relative_to(PACKAGE.parent))
    return out

if __name__ == "__main__":
    print("built", build(SITE.parent / "_site"))

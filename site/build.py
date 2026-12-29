"""
Put the site together in _site/: python site/build.py
To look at it: python -m http.server -d _site
"""
import html
import json
import pathlib
import shutil
import zipfile

SITE = pathlib.Path(__file__).parent
PACKAGE = SITE.parent / "autodidax"

def read_example(path):
    """The first line is `# title | interpreters that suit it`, and it starts with the first one."""
    first, code = path.read_text().split("\n", 1)
    title, suits = first.removeprefix("# ").split(" | ")
    return {"title": title, "suits": suits.split(), "code": code.rstrip()}

def examples():
    return [read_example(path) for path in sorted((SITE / "examples").glob("*.py"))]

def render():
    options = "".join(f'<option value="{i}">{html.escape(e["title"])}</option>' for i, e in enumerate(examples()))
    data = json.dumps(examples()).replace("<", "\\u003c")
    return (SITE / "index.html").read_text().replace("<!-- examples -->", options).replace("/* examples */", data)

def build(out):
    out = pathlib.Path(out)
    if out.exists(): shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "index.html").write_text(render())
    for name in ["style.css", "main.js", "worker.js", "playground.py"]:
        shutil.copy(SITE / name, out / name)
    with zipfile.ZipFile(out / "autodidax.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(PACKAGE.rglob("*.py")):
            if "tests" not in path.parts:
                z.write(path, path.relative_to(PACKAGE.parent))
    return out

if __name__ == "__main__":
    print("built", build(SITE.parent / "_site"))

"""
Point every "Open in Colab" badge and clone URL at your GitHub repository.

    python tools/set_github_repo.py your-username/backprop-to-basics

Replaces whatever owner/repo the links currently use (initially the
placeholder YOUR_USERNAME/backprop-to-basics) in all .md, .ipynb and .py files. Safe to run again
if you rename the repository later.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = Path(__file__).with_name(".github_repo")
PLACEHOLDER = "YOUR_USERNAME/backprop-to-basics"


def main():
    if len(sys.argv) != 2 or not re.fullmatch(r"[\w.-]+/[\w.-]+", sys.argv[1]):
        sys.exit("usage: python tools/set_github_repo.py <owner>/<repo>")
    new = sys.argv[1]
    old = STATE.read_text().strip() if STATE.exists() else PLACEHOLDER
    if old == new:
        print("already set to", new)
        return
    patterns = [f"colab.research.google.com/github/{old}/", f"github.com/{old}.git",
                f'REPO = "{old}"']
    changed = 0
    for path in ROOT.rglob("*"):
        if path.suffix not in {".md", ".ipynb", ".py"} or ".venv" in path.parts or path == Path(__file__):
            continue
        text = path.read_text(encoding="utf-8")
        new_text = text
        for p in patterns:
            new_text = new_text.replace(p, p.replace(old, new))
        if new_text != text:
            path.write_text(new_text, encoding="utf-8")
            changed += 1
            print("updated", path.relative_to(ROOT))
    STATE.write_text(new)
    print(f"{changed} files now point at github.com/{new}")


if __name__ == "__main__":
    main()

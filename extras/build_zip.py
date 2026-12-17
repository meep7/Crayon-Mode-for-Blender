"""Builds the install zip: python extras/build_zip.py  ->  dist/Crayon Mode (For Blender).zip

Blender's Install... wants a zip whose top folder is the add-on (crayon_mode/__init__.py). The repo is the add-on itself, so this puts
every file of the repo (but .git, caches and dist) under crayon_mode/ in the zip. Run it with any Python 3, no Blender needed."""
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {".git", ".github", "__pycache__", "dist", "tests", "docs", ".venv", "venv", ".idea", ".vscode"}
SKIP_EXT = (".pyc", ".pyo", ".blend1", ".zip")
NAME = "Crayon Mode (For Blender).zip"


def files(root):
    for d, dirs, names in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not x.startswith("."))
        for n in sorted(names):
            if n.endswith(SKIP_EXT) or n.startswith("."):
                continue
            yield os.path.join(d, n)


def build(out_dir=None):
    out_dir = out_dir or os.path.join(ROOT, "dist")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, NAME)
    count = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files(ROOT):
            z.write(p, os.path.join("crayon_mode", os.path.relpath(p, ROOT)).replace(os.sep, "/"))
            count += 1
    return out, count


if __name__ == "__main__":
    path, n = build(sys.argv[1] if len(sys.argv) > 1 else None)
    print("wrote %s (%d files)" % (path, n))

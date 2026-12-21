"""Build the gallery's deployable site: a fixed list of web/ files plus web/data (from
`bimanual-rubik export-web`), into OUT, checking Cloudflare Pages' per-file limit. OUT is
replaced only if this builder made it (a marker file).
usage: python tools/build_site.py OUT"""

import shutil
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"
FILES = ("index.html", "viewer.js", "fk.js", "_headers")
LIMIT = 25 * 2**20  # bytes per asset (Cloudflare Pages)
MARKER = ".built-by-bimanual-rubik"


def main(out):
    out = Path(out)
    if out.exists():
        if not (out / MARKER).exists():
            sys.exit(f"{out} exists and was not made by this builder; not replacing it")
        shutil.rmtree(out)
    if not (WEB / "data" / "gallery.json").exists():
        sys.exit("web/data has no gallery.json: run `bimanual-rubik export-web` first")
    out.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(WEB / name, out / name)
    shutil.copytree(WEB / "data", out / "data")
    (out / MARKER).touch()
    files = [f for f in out.rglob("*") if f.is_file()]
    too_big = [f for f in files if f.stat().st_size > LIMIT]
    if too_big:
        sys.exit(f"over the 25 MiB Pages limit: {too_big}")
    total = sum(f.stat().st_size for f in files)
    print(f"built {out}: {len(files)} files, {total / 2**20:.1f} MiB")


if __name__ == "__main__":
    main(sys.argv[1])

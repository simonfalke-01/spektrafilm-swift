# /// script
# requires-python = "==3.13.*"
# dependencies = [
#     "spektrafilm @ git+https://github.com/andreavolpato/spektrafilm@6cd00c8d4f30b5b550f50f4bbd3753c9f2a48507",
# ]
# ///
"""Restore the bundled Kodak Double-X, Tri-X Reversal, and 2302 stock data from dev at 6cd00c8.

Run with ``uv run tools/black_and_white.py`` after exporting upstream main, which lacks these three
one-layer profiles and their neutral print filter entries. The experimental export already has them.
Use ``--resources <folder>`` to write to another resource directory.

The Swift parity reference renders for these stocks are generated separately by tools/golden.py
from upstream experimental, alongside the colour cases.
"""

from __future__ import annotations

import argparse
import json
from importlib.metadata import distribution
from importlib.resources import files
from pathlib import Path

RESOURCES = Path(__file__).resolve().parent.parent / "Sources/SpektraEngine/Resources"
REFERENCE_COMMIT = "6cd00c8d4f30b5b550f50f4bbd3753c9f2a48507"
STOCKS = ("kodak_doublex", "kodak_trix", "kodak_2302")


def export(resources: Path):
    package = files("spektrafilm.data")
    for stock in STOCKS:
        (resources / "profiles" / f"{stock}.json").write_bytes((package / "profiles" / f"{stock}.json").read_bytes())
    theirs = json.loads((package / "filters/neutral_print_filters.json").read_text())
    path = resources / "neutral_print_filters.json"
    filters = json.loads(path.read_text())
    for paper, illuminants in theirs.items():
        for illuminant, films in illuminants.items():
            for film, values in films.items():
                if paper in STOCKS or film in STOCKS:
                    filters.setdefault(paper, {}).setdefault(illuminant, {})[film] = values
    # As Spektrafilm writes it, so the entries that were there stay byte for byte.
    path.write_text(json.dumps(filters, indent=4))


def installed_commit() -> str | None:
    """The commit in the install's direct_url.json (PEP 610); None unless it came from git."""
    direct_url = distribution("spektrafilm").read_text("direct_url.json")
    if direct_url is None:
        return None
    return json.loads(direct_url).get("vcs_info", {}).get("commit_id")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resources", type=Path, default=RESOURCES, help="resource directory for the imported data")
    args = parser.parse_args()
    installed = installed_commit()
    if installed != REFERENCE_COMMIT:
        raise SystemExit(f"Need spektrafilm at commit {REFERENCE_COMMIT}, found {installed or 'an install not from git'}")
    export(args.resources)


if __name__ == "__main__":
    main()

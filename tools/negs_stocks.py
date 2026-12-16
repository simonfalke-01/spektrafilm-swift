"""The 51 stocks from Negs (https://github.com/noahhaasis/negs) at d3d6a6e, and their neutral print filters.

    python3 tools/negs_stocks.py                      # re-apply the filter entries, check the profiles
    python3 tools/negs_stocks.py --negs ../negs       # also copy the profiles and FOTUFILM_LICENSE.txt
    python3 tools/negs_stocks.py --resources <folder> # to another Resources folder

Run it after tools/export_tables.py and tools/black_and_white.py: export_tables.py rewrites
neutral_print_filters.json as Spektrafilm's main has it, without the entries this adds. Plain Python, no
Spektrafilm install. tools/negs_stocks.json holds what it applies: the commit, each profile's SHA-256, and
the filters this engine solved.

Bundled data (Sources/SpektraEngine/Resources/, committed; provenance and licences in CHANGELOG.txt there)
- profiles/<stock>.json for the 51 stocks in tools/negs_stocks.json: Negs' data/profiles/, byte for byte
  (CC BY-SA 4.0). 23 are Fotufilm profiles by MUAStudio Inc. converted by Negs, 28 are Negs' preparations
  from manufacturer datasheets with Spektrafilm's method. With --negs they're copied from that checkout,
  which must be at the commit; without, the bundled ones are checked against their SHA-256.
- FOTUFILM_LICENSE.txt: Negs' data/FOTUFILM_LICENSE.txt, unchanged (with --negs; checked either way).
- grain_presets.json and coupler_presets.json: Negs' data/presets/grain.toml and couplers.toml as JSON
  (with --negs; checked either way). Each is upstream experimental's (28bf883) with Negs' per-stock
  tables for its stocks added; the engine applies them as params_builder's `_apply_grain_preset` and
  `_apply_couplers_preset` do.
- neutral_print_filters.json: an entry for every pair of a film and a paper where either is one of these
  stocks and the file has none. Existing entries stay byte for byte; one that's there with another value
  stops the script. Negs' own entries are not used: they were solved on Spektrafilm's `dev` runtime and
  are up to 16 CC off neutral in this engine.
  - Colour negatives on colour papers and print films ("solvedNeutralPrintFilters"): C0 and the M and Y
    that print a mid-grey neutral with this engine at its defaults, effects that vary across the frame
    off. Solved by Newton iteration on log(R/G) and log(B/G) of the rendered grey through FilmPipeline;
    the same solve gives the shipped entries of main's stocks to within 0.16 CC.
  - Slides and other positives, on every paper: C0 M50 Y50, as Spektrafilm stores for its slides.
  - Colour negatives on a black-and-white paper (Kodak 2302): C0 M50 Y50. A one-layer print has no
    colour to balance; Negs gives its black-and-white papers the same.
- The stocks' reference illuminants BB3100 and BB3200 are in tables.json (tools/export_tables.py).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tomllib
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
RESOURCES = REPOSITORY / "Sources/SpektraEngine/Resources"
DATA = json.loads((Path(__file__).resolve().parent / "negs_stocks.json").read_text())
CONVENTION = [0.0, 50.0, 50.0]
PRESETS = {"presets/grain.toml": "grain_presets.json", "presets/couplers.toml": "coupler_presets.json"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_from_negs(negs: Path, resources: Path):
    commit = subprocess.run(["git", "-C", str(negs), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    if commit != DATA["negsCommit"]:
        raise SystemExit(f"Need Negs at commit {DATA['negsCommit']}, found {commit}")
    for stock in DATA["profiles"]:
        (resources / "profiles" / f"{stock}.json").write_bytes((negs / "data/profiles" / f"{stock}.json").read_bytes())
    for name in DATA["files"]:
        (resources / name).write_bytes((negs / "data" / name).read_bytes())
    for name, digest in DATA["presets"].items():
        source = (negs / "data" / name).read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            raise SystemExit(f"{name} isn't Negs' at {DATA['negsCommit']}")
        (resources / PRESETS[name]).write_text(presets_json(source))


def presets_json(toml: bytes) -> str:
    return json.dumps(tomllib.loads(toml.decode()), indent=1, sort_keys=True)


def check(resources: Path):
    for stock, digest in DATA["profiles"].items():
        if sha256(resources / "profiles" / f"{stock}.json") != digest:
            raise SystemExit(f"profiles/{stock}.json isn't Negs' at {DATA['negsCommit']}")
    for name, digest in DATA["files"].items():
        if sha256(resources / name) != digest:
            raise SystemExit(f"{name} isn't Negs' at {DATA['negsCommit']}")
    for name in DATA["presets"]:
        if not (resources / PRESETS[name]).exists():
            raise SystemExit(f"{PRESETS[name]} is missing: run with --negs")


def entries(resources: Path, illuminants: list[str]):
    """(paper, illuminant, film, C M Y) for every pair with one of these stocks: solved, or by convention."""
    infos = {path.stem: json.loads(path.read_text())["info"] for path in (resources / "profiles").glob("*.json")}
    films = [stock for stock, info in infos.items() if info["stage"] == "filming"]
    papers = [stock for stock, info in infos.items() if info["stage"] == "printing"]
    solved = DATA["solvedNeutralPrintFilters"]
    for paper in sorted(papers):
        for film in sorted(films):
            if film not in DATA["profiles"] and paper not in DATA["profiles"]:
                continue
            for illuminant in illuminants:
                values = solved.get(paper, {}).get(illuminant, {}).get(film)
                if values is None and (infos[film]["type"] == "positive" or infos[paper]["channel_model"] == "bw"):
                    values = CONVENTION
                if values is not None:
                    yield paper, illuminant, film, values


def export(resources: Path):
    path = resources / "neutral_print_filters.json"
    filters = json.loads(path.read_text())
    added = 0
    for paper, illuminant, film, values in entries(resources, ["TH-KG3"]):
        existing = filters.setdefault(paper, {}).setdefault(illuminant, {})
        if film in existing:
            if existing[film] != values:
                raise SystemExit(f"neutral_print_filters.json has {film} on {paper} as {existing[film]}, not {values}")
            continue
        existing[film] = values
        added += 1
    # As Spektrafilm writes it, so the entries that were there stay byte for byte.
    path.write_text(json.dumps(filters, indent=4))
    return added


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--negs", type=Path, help="a Negs checkout at the commit: copy the profiles and licence from it")
    parser.add_argument("--resources", type=Path, help="write to this Resources folder instead")
    args = parser.parse_args()
    resources = args.resources or RESOURCES
    if args.negs:
        copy_from_negs(args.negs, resources)
    check(resources)
    added = export(resources)
    print(f"{len(DATA['profiles'])} profiles checked, {added} neutral print filter entries added to {resources}")


if __name__ == "__main__":
    main()

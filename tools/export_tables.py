"""Export the data tables the Swift engine needs from Python Spektrafilm at commit 3bb2c2d.

    uv tool install "spektrafilm @ git+https://github.com/andreavolpato/spektrafilm@3bb2c2d2801ff68b92019cf1dbcbb133d60832bc"
    ~/.local/share/uv/tools/spektrafilm/bin/python tools/export_tables.py

Writes Sources/SpektraEngine/Resources/ (committed, it ships with the engine); with
`--out <folder>`, there instead, from any Spektrafilm commit (tools/check-upstream.sh):
- profiles/*.json, neutral_print_filters.json: copied unchanged from the package (CC BY-SA 4.0).
- irradiance_xy_tc.npy: hanatos2025 spectra LUT (192x192x81 float16), copied unchanged.
- tables.json: values that live inside colour-science or are resampled at import time, evaluated
  on Spektrafilm's 380-780 nm / 5 nm grid exactly as the Python code computes them:
  CIE 1931 2-degree CMFs, the normalised illuminants used by profiles and the enlarger, the KG3
  heat filter and lens transmission (Akima-resampled), the analytic dichroic CMY filters, RGB
  colour spaces (RGB<->XYZ matrices, whitepoint, transfer function), chromatic-adaptation matrices,
  and the closed spectral-locus polygon the input gamut compression uses.
- parameters.json: every field of init_params() and its default, nested ones by dotted name
  (`camera.diffusion_filter.strength`), so a new, renamed or re-defaulted upstream parameter shows
  in a diff even where the engine's `Parameters` doesn't have it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
from importlib.metadata import distribution, version
from importlib.resources import files
from pathlib import Path

import colour

from spektrafilm import init_params
from spektrafilm.config import SPECTRAL_SHAPE, STANDARD_OBSERVER_CMFS
from spektrafilm.model.color_filters import (
    custom_dichroic_filters,
    generic_lens_transmission,
    schott_kg3_heat_filter,
)
from spektrafilm.model.illuminants import standard_illuminant
from spektrafilm.utils.gamut_compression import spectral_locus_xy

# Spektrafilm isn't on PyPI and its version string doesn't move with `main`, so the reference is the
# git commit it was installed from.
REFERENCE_COMMIT = "3bb2c2d2801ff68b92019cf1dbcbb133d60832bc"
OUT = Path(__file__).resolve().parent.parent / "Sources/SpektraEngine/Resources"

# BB3100 and BB3200 are the reference illuminants of the tungsten stocks tools/negs_stocks.py adds
# (BB3100: Fujifilm 64T Type II; BB3200: CineStill 800T, Eterna 500, Eterna Vivid 500), made as
# `standard_illuminant` makes any "BB<kelvin>": colour-science's black body, normalised to a mean of 1.
ILLUMINANTS = ["D50", "D55", "D65", "T", "K75P", "TH-KG3", "TH-KG3-L", "BB3100", "BB3200"]

# Transfer functions as colour-science 0.4.7 defines them for each space Spektrafilm offers.
COLOUR_SPACES = {
    "sRGB": {"cctf": "sRGB"},
    "DCI-P3": {"cctf": "gamma", "gamma": 2.6},
    "Display P3": {"cctf": "sRGB"},
    "Adobe RGB (1998)": {"cctf": "gamma", "gamma": 563 / 256},
    "ITU-R BT.2020": {"cctf": "BT.2020"},
    "ProPhoto RGB": {"cctf": "ROMM RGB"},
    "ACES2065-1": {"cctf": "linear"},
}

CATS = ["CAT02", "CAT16", "Bradford"]


def installed_commit() -> str | None:
    """The commit in the install's direct_url.json (PEP 610); None unless it came from git."""
    direct_url = distribution("spektrafilm").read_text("direct_url.json")
    if direct_url is None:
        return None
    return json.loads(direct_url).get("vcs_info", {}).get("commit_id")


def flattened(value, name: str) -> dict:
    """A parameter and its default, or every field of a parameter group under `name.`."""
    if not dataclasses.is_dataclass(value):
        return {name: value}
    flat = {}
    for field in dataclasses.fields(value):
        flat |= flattened(getattr(value, field.name), f"{name}.{field.name}")
    return flat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, help="write here instead, from any Spektrafilm commit (tools/check-upstream.sh)")
    args = parser.parse_args()
    out = args.out or OUT
    installed = installed_commit()
    if args.out is None and installed != REFERENCE_COMMIT:
        raise SystemExit(f"Need spektrafilm at commit {REFERENCE_COMMIT}, found {installed or 'an install not from git'}")

    package = files("spektrafilm.data")
    profiles_out = out / "profiles"
    profiles_out.mkdir(parents=True, exist_ok=True)
    for entry in (package / "profiles").iterdir():
        if entry.name.endswith(".json"):
            (profiles_out / entry.name).write_bytes(entry.read_bytes())
    shutil.copyfile(package / "filters/neutral_print_filters.json", out / "neutral_print_filters.json")
    shutil.copyfile(package / "luts/spectral_upsampling/irradiance_xy_tc.npy", out / "irradiance_xy_tc.npy")

    colour_spaces = {}
    for name, transfer in COLOUR_SPACES.items():
        space = colour.RGB_COLOURSPACES[name]
        colour_spaces[name] = {
            "rgbToXYZ": space.matrix_RGB_to_XYZ.tolist(),
            "xyzToRGB": space.matrix_XYZ_to_RGB.tolist(),
            "whitepoint": space.whitepoint.tolist(),
            **transfer,
        }

    tables = {
        "spektrafilmCommit": installed,
        "colourVersion": version("colour-science"),
        "wavelengths": SPECTRAL_SHAPE.wavelengths.tolist(),
        "cmfs": STANDARD_OBSERVER_CMFS[:].tolist(),
        "illuminants": {name: standard_illuminant(name).tolist() for name in ILLUMINANTS},
        "kg3HeatFilter": schott_kg3_heat_filter.transmittance.tolist(),
        "lensTransmission": generic_lens_transmission.transmittance.tolist(),
        "dichroicFilters": custom_dichroic_filters.filters.tolist(),
        "colourSpaces": colour_spaces,
        "spectralLocus": spectral_locus_xy().tolist(),
        "chromaticAdaptation": {
            name: colour.adaptation.CHROMATIC_ADAPTATION_TRANSFORMS[name].tolist() for name in CATS
        },
    }
    (out / "tables.json").write_text(json.dumps(tables, indent=1) + "\n")

    # The film and print profiles are exported above.
    params = init_params()
    defaults = {}
    for field in dataclasses.fields(params):
        if field.name not in ("film", "print"):
            defaults |= flattened(getattr(params, field.name), field.name)
    # One line per parameter, so a diff shows each change on its own.
    lines = [f"{json.dumps(name)}: {json.dumps(value)}" for name, value in sorted(defaults.items())]
    (out / "parameters.json").write_text("{\n " + ",\n ".join(lines) + "\n}\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

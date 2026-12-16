"""Add every illuminant upstream experimental's `standard_illuminant` accepts by name to tables.json.

    /tmp/venv-with-spektrafilm-28bf883/bin/python tools/export_illuminants.py

`available_illuminants()`: colour-science's SDS_ILLUMINANTS and SDS_LIGHT_SOURCES plus TH-KG3,
TH-KG3-L, T and K75P, each normalised to a mean of 1 on the engine's wavelengths. `BB<kelvin>` is any
black body, which the engine computes itself (`Tables.illuminant(_:)`). Entries already in the file
must come out the same; nothing else in it changes.
"""
import json
from pathlib import Path

import numpy as np
from spektrafilm.model.illuminants import available_illuminants, standard_illuminant

path = Path(__file__).resolve().parents[1] / "Sources/SpektraEngine/Resources/tables.json"
tables = json.loads(path.read_text())
illuminants = tables["illuminants"]
added = 0
for name in available_illuminants():
    if name.startswith("BB<"):
        continue
    values = np.asarray(standard_illuminant(name), dtype=float)
    if values.shape != (len(tables["wavelengths"]),) or not np.all(np.isfinite(values)):
        raise SystemExit(f"{name}: {values.shape}, finite {np.all(np.isfinite(values))}")
    if name in illuminants:
        if not np.allclose(illuminants[name], values, rtol=1e-12, atol=0):
            raise SystemExit(f"{name} differs from the file's")
        continue
    illuminants[name] = values.tolist()
    added += 1
path.write_text(json.dumps(tables, indent=1))
print(f"{added} illuminants added, {len(illuminants)} in all")

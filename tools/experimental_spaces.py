"""Export the extra colour-science spaces and experimental gamut tables."""
import json
from pathlib import Path

import colour
import numpy as np
from spektrafilm.utils import gamut_compression as g

root = Path(__file__).resolve().parents[1] / "Sources/SpektraEngine/Resources"
tables = json.loads((root / "tables.json").read_text())
out = root / "gamuts"
whites = json.loads((out / "white.json").read_text())
for name, transfer in [("DaVinci Wide Gamut", "DaVinci Intermediate"), ("V-Gamut", "V-Log")]:
    space = colour.RGB_COLOURSPACES[name]
    tables["colourSpaces"][name] = dict(
        rgbToXYZ=space.matrix_RGB_to_XYZ.tolist(), xyzToRGB=space.matrix_XYZ_to_RGB.tolist(),
        whitepoint=space.whitepoint.tolist(), cctf=transfer)
    print(name, space.cctf_decoding(np.array([0.0, 0.1, 0.5, 1.0])))
    for kind in ["oklch", "oklrab", "jzazbz"]:
        table = g._get_output_c_max_table(kind, name)[2]
        assert table.shape == (64, 720) and np.isfinite(table).all()
        np.save(out / (kind + "-" + name), np.ascontiguousarray(table, dtype="<f4"))
    whites[name] = float(g._jzazbz_white_Jz(name))
(out / "white.json").write_text(json.dumps(whites))
(root / "tables.json").write_text(json.dumps(tables, indent=1))

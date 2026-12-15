"""Tabulate the alternate spaces on the upstream grids, for native lookup."""
import json
from pathlib import Path
import numpy as np
from spektrafilm.utils import gamut_compression as g

root = Path(__file__).resolve().parents[1] / 'Sources/SpektraEngine/Resources'
out = root / 'gamuts'
out.mkdir(exist_ok=True)
def save(name, table):
    assert table.shape == (64, 720) and np.isfinite(table).all()
    np.save(out / name, np.ascontiguousarray(table, dtype='<f4'))
save('input', g._get_oklch_c_max_table(g.spectral_locus_xy())[2])
whites = {}
for space in json.loads((root / 'tables.json').read_text())['colourSpaces']:
    for kind in ['oklch', 'oklrab', 'jzazbz']:
        save(kind + '-' + space, g._get_output_c_max_table(kind, space)[2])
    whites[space] = float(g._jzazbz_white_Jz(space))
(out / 'white.json').write_text(json.dumps(whites))

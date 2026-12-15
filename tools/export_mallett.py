"""Export colour-science's Mallett 2019 sRGB basis on Spektrafilm's grid."""
import json
from pathlib import Path
from spektrafilm.utils.spectral_upsampling import MALLETT2019_BASIS

target = Path(__file__).resolve().parents[1] / 'Sources/SpektraEngine/Resources/mallett2019.json'
target.write_text(json.dumps(MALLETT2019_BASIS[:].tolist()))

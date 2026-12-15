"""End-to-end comparisons with the installed Python model, including non-default settings."""
from dataclasses import replace
from pathlib import Path
import json
import subprocess
import tempfile
import numpy as np
from spektrafilm.runtime.params_builder import init_params, digest_params
from spektrafilm.runtime.pipeline import SimulationPipeline

cli = Path(__file__).resolve().parents[1] / '.build/release/spektra-cli'
cases = {
    'standard': {},
    'levels': {'scanner': {'black_correction': True, 'white_correction': True}},
    'black': {'scanner': {'black_correction': True}},
    'white': {'scanner': {'white_correction': True}},
    'slide': {'scanner': {'black_correction': True, 'white_correction': True}, 'io': {'scan_film': True}},
    'mallett': {'settings': {'rgb_to_raw_method': 'mallett2019'}},
    'filters': {'camera': {'filter_uv': [0.8,435,12], 'filter_ir': [0.4,620,18]}},
    'adapt': {'settings': {'apply_hanatos2025_adaptation_surface': True, 'spectral_gaussian_blur': 2.0}},
    'diffusion': {'camera': {'diffusion_filter': {'active': True,'halo_intensity': 0.3,'bloom_size': 1.2,'core_size': 1.3}}},
    'crop': {'io': {'crop': True, 'crop_size': [0.6,0.4], 'crop_center': [0.2,0.5], 'upscale_factor': 1.5}},
    'luts': {'settings': {'use_enlarger_lut': True, 'use_scanner_lut': True}},
    'input': {'io': {'input_gamut_compress': {'algorithm': 'oklch'}}},
}
for space in ['aces_rgc','oklch','oklrab','jzazbz','off']:
    cases[space] = {'io': {'output_gamut_compress': {'algorithm':space}}}
for method in ['average','median','matrix','partial','multi_zone','highlight_weighted']:
    cases[method] = {'camera': {'auto_exposure_method': method}}

def apply(obj, patch):
    return replace(obj, **{k: apply(getattr(obj,k),v) if isinstance(v,dict) else v for k,v in patch.items()})

with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    source = np.random.default_rng(12).uniform(0.03, 0.8, (40,60,3)).astype('f4')
    np.save(root/'in.npy',source)
    for name, patch in cases.items():
        film = 'fujifilm_velvia_100' if name=='slide' else 'kodak_portra_400'
        patch['debug'] = {'deactivate_stochastic_effects': True, 'deactivate_spatial_effects': name!='diffusion'}
        params = digest_params(apply(init_params(film), patch))
        ref = SimulationPipeline(params).process(source.astype(float))
        (root/'p.json').write_text(json.dumps(patch))
        subprocess.run([cli,'process',root/'in.npy',root/'out.npy','--film',film,'--params',root/'p.json'],
                       check=True,stdout=subprocess.DEVNULL)
        out = np.load(root/'out.npy')
        assert ref.shape == out.shape and np.isfinite(out).all()
        diff = np.abs(out-ref)
        print(f'{name:20s} mean {diff.mean():.6g} max {diff.max():.6g}',flush=True)
        tolerance = {'jzazbz': 0.001, 'diffusion': 0.001}.get(name, 0.0001)
        assert diff.max() < tolerance, (name, diff.max(), tolerance)

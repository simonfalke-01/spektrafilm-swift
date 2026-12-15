# Spektrafilm Swift

Native macOS 27 Swift package and Metal renderer. Based on [SpektraMac](https://github.com/nainajnahO/SpektraMac) at 9d298ed and [Spektrafilm](https://github.com/andreavolpato/spektrafilm) at 3bb2c2d. The runtime requires no Python process. The package includes the SpektraEngine library, CLI, Metal shaders, spectral data and tests.

## Run

```sh
swift build -c release
.build/release/spektra-cli stocks
.build/release/spektra-cli process input.tif output.tiff --film kodak_portra_400 --paper kodak_portra_endura
.build/release/spektra-cli process input.tif preview.png --preview --fast
.build/release/spektra-cli process input.tif film.npy --collect cmy_film
.build/release/spektra-cli process input.tif output.tiff --params settings.json --timings
```

Example settings.json

```json
{
  "camera": {"auto_exposure_method": "matrix", "exposure_compensation_ev": 0.5},
  "scanner": {"white_correction": true, "black_correction": true},
  "settings": {"use_enlarger_lut": true, "use_scanner_lut": true}
}
```

Use the `process` command or `FilmPipeline` for the expanded Python model. The imported `save` and `benchmark` commands exercise the original editor controls. Photo files decode into linear BT.2020. Arrays are row-major H×W×3 .npy, default linear ProPhoto RGB input. Output defaults to encoded sRGB. File output supports sRGB, Display P3, Adobe RGB and BT.2020. Use NPY for other spaces or raw intermediate values. Use --scan-film to skip printing. --fast selects half-float intermediates. --preview also reduces the input and disables grain and some blurs.

```swift
import SpektraEngine

let renderer = try FilmPipeline(film: "kodak_gold_200")
var parameters = Parameters()
parameters.camera.autoExposureMethod = "highlight_weighted"
let image = try RGBImage(npy: inputURL)
let rendered = try renderer.process(image, parameters: parameters)
try rendered.writeNPY(to: outputURL)
```

Reuse a renderer on a single serial executor. Tap names for --inject and --collect are rgb_in, rgb_pre, log_e_film, cmy_film, log_e_print, cmy_print and rgb_out. The print taps are absent on a direct film scan. An injected intermediate needs the same physical pitch as the source. Adjust film_format_mm for an already cropped input.

## Verification and limits

With the target Python revision installed, run from the package root.

```sh
python tools/golden.py --out golden
swift test -c release -Xswiftc -enable-testing
SPEKTRA_GOLDEN_REQUIRED=1 swift test -c release -Xswiftc -enable-testing --filter 'chainMatchesPython|qaOracleDeltaE'
python tools/check_port.py
```

The Python tools generate fixtures and static colour tables. The optional black-and-white fixtures require the separate dev branch. The tests compare deterministic output within numerical tolerances. Metal floating-point arithmetic, spatial filters and random draws differ from Python. Grain uses the GPU's seeded Poisson sampling and glare uses a seeded lognormal field. The bundled profile set and seven RGB spaces define the available data. Density tables support 2–65 samples per axis. Images must fit one Metal texture and available memory. This package targets photo processing, excluding Python GUI, research notebooks and profile-fitting software.

## Attribution

The imported engine, CLI and tests retain SpektraMac's GPLv3 license in LICENSE. See SPEKTRAFILM_LICENSE.txt for upstream terms. Individual profiles carry Andrea Volpato's CC BY-SA 4.0 notice. The Mallett 2019 basis and alternate gamut tables are generated from colour-science and Spektrafilm by tools/export_mallett.py and tools/export_gamuts.py.

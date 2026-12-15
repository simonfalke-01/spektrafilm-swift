# Spektrafilm Swift

Native macOS 27 Swift package and Metal renderer. Based on [SpektraMac](https://github.com/nainajnahO/SpektraMac) at 9d298ed and [Spektrafilm](https://github.com/andreavolpato/spektrafilm) at 3bb2c2d, with 51 more stocks from [Negs](https://github.com/noahhaasis/negs) at d3d6a6e. The runtime requires no Python process. The package includes the SpektraEngine library, CLI, Metal shaders, spectral data and tests.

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

tools/export_tables.py rewrites the neutral print filters as Spektrafilm's main has them. Run tools/black_and_white.py and then `python3 tools/negs_stocks.py` after it to add back the black-and-white and Negs stocks' entries. The Python tools generate fixtures and static colour tables. The optional black-and-white fixtures require the separate dev branch. The tests compare deterministic output within numerical tolerances. Metal floating-point arithmetic, spatial filters and random draws differ from Python. Grain uses the GPU's seeded Poisson sampling and glare uses a seeded lognormal field. The bundled profile set and seven RGB spaces define the available data. Density tables support 2–65 samples per axis. Images must fit one Metal texture and available memory. This package targets photo processing, excluding Python GUI, research notebooks and profile-fitting software.

## Attribution

The imported engine, CLI and tests retain SpektraMac's GPLv3 license in LICENSE. The film and paper profiles and the neutral print filter data are licensed CC BY-SA 4.0, and each profile carries its own notice. Sources/SpektraEngine/Resources/CHANGELOG.txt records where each file comes from and how it differs from its source.

- [Spektrafilm](https://github.com/andreavolpato/spektrafilm) by Andrea Volpato: the original 31 profiles and the neutral print filter data. It also supplies the profile-creation method, and the generic dye spectra, behind Negs' datasheet profiles. Terms in SPEKTRAFILM_LICENSE.txt.
- [Fotufilm](https://fotufilm.com) by MUAStudio Inc. ([fotufilm-engine](https://github.com/DhaliwalX/fotufilm-engine) at 96623ba): 23 film profiles, among them the Agfachromes, CineStills, Eterna 500, Velvia 50, Kodachrome 25 and 200, Aerochrome and the LomoChromes. Terms in Sources/SpektraEngine/Resources/FOTUFILM_LICENSE.txt.
- [Negs](https://github.com/noahhaasis/negs) by Noah Haasis: converted those 23 Fotufilm profiles to the Spektrafilm format. It also prepared 28 profiles from Fujifilm, Kodak, Agfa and Konica Minolta datasheets, among them the Eterna and Eterna-CP stocks, Pro 160S/C, Reala Ace, Superia 1600, Sensia, Provia 400F/X, Portra 400NC/VC and EXR 100T. The 51 are bundled unchanged from Negs at d3d6a6e. Their neutral print filters are solved with this engine (tools/negs_stocks.py).

Film and manufacturer names identify simulated film types and remain their owners' trademarks. The Mallett 2019 basis and alternate gamut tables are generated from colour-science and Spektrafilm by tools/export_mallett.py and tools/export_gamuts.py.

import Foundation
import Metal
import MetalPerformanceShaders
import simd

/// Spektrafilm's `SimulationPipeline`: the stages between the pipeline taps
/// (`rgb_in → rgb_pre → log_e_film → cmy_film → log_e_print → cmy_print → rgb_out`), encoded on
/// the GPU.
/// Holds GPU resources (the film's LUT texture), so it is not Sendable: the Engine actor owns one.
public struct Simulation {
    /// Seed of the stochastic kernels: fixed, so rendering the same image again draws the same noise.
    static let seed: UInt32 = 20260515

    public let parameters: Parameters
    /// The film, developed for the parameters' time where it has several (as the paper is).
    public let film: Profile
    /// The paper (or print film). Required like in Python, unused when scanning the film directly.
    public let print: Profile
    let gpu: GPU
    let tables: Tables
    let inputColourSpace: Tables.ColourSpace
    /// The film's tc LUT (192 × 192, texel (j, i) = entry (i, j)), built once per film and
    /// parameter set.
    let meteringLUT: [SIMD3<Double>]
    let filmingLUT: any MTLTexture
    /// Input RGB (linear) → XYZ adapted to the film's reference white with CAT16.
    let inputToXYZ: simd_double3x3
    /// The film's density curves shifted so each channel starts at 0 (FilmingStage.develop).
    let filmCurves: [SIMD3<Double>]
    /// The curves before DIR couplers act, such that development with couplers reproduces
    /// `filmCurves` on a uniform grey (`compute_density_curves_before_dir_couplers`).
    let inhibition: Inhibition
    let filmCurvesBeforeCouplers: [SIMD3<Double>]
    /// Per spectral band, film dye densities (xyz) and base density (w); bands where the film
    /// data is missing transmit nothing and are left out.
    let printFilmBands: [SIMD4<Float>]
    /// Per band, enlarger light × the paper's sensitivity, matching `printFilmBands`.
    let printPaperBands: [SIMD4<Float>]
    /// Mid-grey normalisation of the print exposure (`_compute_exposure_factor_midgray`).
    let printExposureFactor: Double
    /// Raw paper exposure from the preflash (zero without one).
    let preflashRaw: SIMD3<Double>
    /// The paper's density curves the print develops on (`apply_print_curves_morph`).
    let printDevelopCurves: [SIMD3<Double>]
    /// Per band, the scanned profile's dye and base densities (the print, or the film when
    /// scanning film), and the scan illuminant × CMFs normalised to Y = 1 for the illuminant.
    let scanDyeBands: [SIMD4<Float>]
    let scanCMFBands: [SIMD4<Float>]
    /// Scan XYZ → output RGB: CAT02 from the scan illuminant's white, then the space's matrix.
    let scanToOutput: simd_double3x3
    /// The scan illuminant's XYZ, Y = 1: what glare adds, scaled by its random field.
    let scanWhite: SIMD3<Double>
    let printCube, scanCube: DensityLUT?
    let levels: ScannerReference
    /// The output gamut compression and its C_max table on the GPU; nil when it's off.
    let outputCompression: (model: OutputGamutCompression, maxChroma: any MTLBuffer)?
    let alternate: AlternateGamut?
    let outputColourSpace: Tables.ColourSpace
    /// The pixel format of the filming steps' intermediates (see ``init(parameters:film:print:gpu:tables:cache:intermediateFormat:)``).
    let intermediateFormat: MTLPixelFormat

    public struct UnknownColourSpace: LocalizedError {
        public let name: String
        public var errorDescription: String? { "Unknown colour space \(name)" }
    }

    /// `cache` keeps the costliest tables for the next simulation built with it.
    ///
    /// `intermediateFormat` is the pixel format of the filming steps' intermediates: half floats by
    /// default. Their blurs and blends are most of a full render's memory traffic, which halves:
    /// 376 ms instead of 497 for 24 MP on an M1 Pro. The steps' results, log exposure and density,
    /// stay full floats, as do printing and scanning: half floats' steps on a log scale (up to
    /// 0.002) grow visible through the print, and would coarsen 16-bit exports' gradations.
    /// Renders move by about a level (8-bit) at most; grain draws differently but alike. Full
    /// floats (`.rgba32Float`) track Python's f64 to its parity tests' limits.
    public init(parameters: Parameters, film: Profile, print: Profile, gpu: GPU, tables: Tables,
                cache: SimulationCache = SimulationCache(), intermediateFormat: MTLPixelFormat = .rgba16Float) throws {
        try parameters.validate(tables)
        guard let inputColourSpace = tables.colourSpaces[parameters.io.inputColorSpace] else {
            throw UnknownColourSpace(name: parameters.io.inputColorSpace)
        }
        let untunedFilm = film.developed(minutes: parameters.filmRender.chemistry.developmentTime ?? parameters.filmRender.developmentTime)
            .applyingChemistry(parameters.filmRender.chemistry)
        let film = untunedFilm.tuningBase(parameters.filmRender.base, wavelengths: tables.wavelengths)
        // The pipeline samples both profiles' curves from their models (`refresh_density_curves_from_model`);
        // the print's morph is applied in the printing stage.
        var modelCurves = Parameters.PrintCurvesMorph()
        modelCurves.active = false
        let print = print.developed(minutes: parameters.printRender.chemistry.developmentTime ?? parameters.printRender.developmentTime)
            .applyingChemistry(modelCurves)
            .tuningBase(parameters.printRender.base, wavelengths: tables.wavelengths)
        self.parameters = parameters
        self.film = film
        self.print = print
        self.gpu = gpu
        self.tables = tables
        self.inputColourSpace = inputColourSpace
        self.intermediateFormat = intermediateFormat

        let method = parameters.settings.rgbToRawMethod
        let lutKey = SimulationCache.FilmingLUTKey(
            film: film.info.stock, method: method, filter: parameters.camera.colorFilter, adaptationWindow: parameters.settings.applyHanatos2025AdaptationWindow,
            inputGamutCompress: parameters.io.inputGamutCompress, uv: parameters.camera.filterUv,
            ir: parameters.camera.filterIr, surface: parameters.settings.applyHanatos2025AdaptationSurface,
            blur: parameters.settings.spectralGaussianBlur)
        let filming = try cache.value(\.filmingLUTs, lutKey) {
            let spectra = try cache.spectra(method: method)
            let lut = try filmingTCLUT(film: film, parameters: parameters, tables: tables, spectra: spectra)
            let size = spectra.shape[0]
            return (lut, gpu.upload(rgb: lut.flatMap { [Float($0.x), Float($0.y), Float($0.z)] }, width: size, height: size))
        }
        let (lut, size) = (filming.values, filming.texture.width)
        filmingLUT = filming.texture

        meteringLUT = lut
        let minimum = film.data.densityCurves.reduce(SIMD3(repeating: Double.infinity)) { pointwiseMin($0, $1) }
        filmCurves = film.data.densityCurves.map { $0 - minimum }
        inhibition = Inhibition(curves: filmCurves, settings: parameters.filmRender.dirCouplers,
                                positive: film.info.type == .positive)
        filmCurvesBeforeCouplers = curvesBeforeCouplers(
            filmCurves, logExposure: film.data.logExposure, inhibition: inhibition)

        let scene = method == "hanatos2025" ? film.info.referenceIlluminant : "D65"
        let white = tables.chromaticity(of: try tables.illuminant(scene))
        func toFilmXYZ(_ space: Tables.ColourSpace) -> simd_double3x3 {
            vonKries(from: space.whitepoint, to: white, transform: tables.chromaticAdaptation["CAT16"]!)
                * simd_double3x3(rows: space.rgbToXYZ)
        }
        inputToXYZ = toFilmXYZ(inputColourSpace)

        // Printing constants (PrintingStage._film_cmy_to_print_log_raw).
        let sensitivity = print.data.sensitivity
        let lamp = try tables.illuminant(parameters.enlarger.illuminant)
        let light = enlargerLight(lamp, filters: parameters.enlarger.printFilters, dichroics: tables.dichroicFilters)
        // Bands where a profile's density data is missing transmit nothing (density_to_light).
        func validBands(_ profile: Profile) -> [Int] {
            profile.data.channelDensity.indices.filter { band in
                let density = profile.data.channelDensity[band]
                return !(density.x.isNaN || density.y.isNaN || density.z.isNaN || profile.data.baseDensity[band].isNaN)
            }
        }
        let valid = validBands(film)
        printFilmBands = valid.map { band in
            let density = SIMD3<Float>(film.data.channelDensity[band])
            return SIMD4(density, Float(film.data.baseDensity[band]))
        }
        printPaperBands = valid.map { SIMD4(SIMD3<Float>(light[$0] * sensitivity[$0]), 0) }

        // Raw paper exposure of a film density spectrum: Σ_λ 10^−D(λ) · light(λ) · sensitivity(λ),
        // NaN light counting as none (density_to_light).
        func paperRaw(_ spectrum: [Double], light: [Double]) -> SIMD3<Double> {
            (0..<spectrum.count).reduce(SIMD3<Double>.zero) { sum, band in
                let transmitted = pow(10, -spectrum[band]) * light[band]
                return transmitted.isNaN ? sum : sum + transmitted * sensitivity[band]
            }
        }
        // The film density spectrum of an sRGB grey, developed on the stock curves
        // (FilmingStage._simple_rgb_to_density_spectral).
        let srgbToFilmXYZ = toFilmXYZ(tables.colourSpaces["sRGB"]!)
        let gamma = parameters.filmRender.densityCurveGamma
        let exposureAxis = film.data.logExposure.map { $0 / gamma }
        let greyRaw = hanatos2025Raw(SIMD3(repeating: 0.184), toXYZ: srgbToFilmXYZ, lut: lut, size: size)
        let greyScale = parameters.camera.autoExposure && greyRaw.sum() > 0 ? 3 / greyRaw.sum() : 1
        func densitySpectrum(grey: Double) -> [Double] {
            let raw = greyRaw * (greyScale * grey / 0.184)
            var cmy = SIMD3<Double>.zero
            for channel in 0..<3 {
                cmy[channel] = interp(log10(raw[channel] + 1e-10), exposureAxis,
                                      film.data.densityCurves.map { $0[channel] })
            }
            return zip(film.data.channelDensity, film.data.baseDensity).map { (cmy * $0).sum() + $1 }
        }
        // 1 / geometric mean of the paper's raw exposure to a negative of that grey.
        func midgrayFactor(_ spectrum: [Double]) -> Double {
            let raw = pointwiseMax(paperRaw(spectrum, light: light), SIMD3(repeating: 1e-10))
            return 1 / exp((log(raw.x) + log(raw.y) + log(raw.z)) / 3)
        }
        let enlarger = parameters.enlarger
        let factor = midgrayFactor(densitySpectrum(grey: 0.184))
        let compensated = enlarger.printExposureCompensation
            ? midgrayFactor(densitySpectrum(grey: 0.184 * pow(2, parameters.camera.exposureCompensationEv))) : 1
        printExposureFactor = switch (enlarger.normalizePrintExposure, enlarger.printExposureCompensation) {
        case (true, true): compensated
        case (true, false): factor
        case (false, true): compensated / factor
        case (false, false): 1
        }

        printDevelopCurves = printCurves(print.data.densityCurvesModel, logExposure: print.data.logExposure,
                                         morph: parameters.printRender.densityCurvesMorph,
                                         positive: print.info.type == .positive)

        // Scanning constants (ScanningStage._return_callable_cmy_to_log_xyz, _density_to_rgb).
        let scanned = parameters.io.scanFilm ? film : print
        guard let outputSpace = tables.colourSpaces[parameters.io.outputColorSpace] else {
            throw UnknownColourSpace(name: parameters.io.outputColorSpace)
        }
        let scanLamp = parameters.workflow.convert && parameters.io.scanFilm
            ? parameters.filmRender.convert.scanIlluminant : scanned.info.viewingIlluminant
        let scanLight = try tables.illuminant(scanLamp)
        let normalization = zip(scanLight, tables.cmfs).reduce(0) { $0 + $1.0 * $1.1.y }
        let scanBands = parameters.workflow.withoutBase
            ? scanned.data.channelDensity.indices.filter { scanned.data.channelDensity[$0].sum().isFinite }
            : validBands(scanned)
        scanDyeBands = scanBands.map { SIMD4(SIMD3<Float>(scanned.data.channelDensity[$0]), parameters.workflow.withoutBase ? 0 : Float(scanned.data.baseDensity[$0])) }
        scanCMFBands = scanBands.map { SIMD4(SIMD3<Float>(scanLight[$0] * tables.cmfs[$0] / normalization), 0) }
        scanWhite = zip(scanLight, tables.cmfs).reduce(SIMD3<Double>.zero) { $0 + $1.0 * $1.1 } / normalization
        outputColourSpace = outputSpace
        scanToOutput = simd_double3x3(rows: outputSpace.xyzToRGB)
            * vonKries(from: SIMD2(scanWhite.x, scanWhite.y) / scanWhite.sum(), to: outputSpace.whitepoint,
                       transform: tables.chromaticAdaptation["CAT02"]!)
        let compressionKey = SimulationCache.OutputCompressionKey(
            space: parameters.io.outputColorSpace, spec: parameters.io.outputGamutCompress)
        let algorithm = parameters.io.outputGamutCompress.algorithm
        alternate = ["off","cam16ucs"].contains(algorithm) ? nil
            : try cache.value(\.alternates, algorithm + "-" + parameters.io.outputColorSpace) {
                try AlternateGamut(gpu: gpu, space: parameters.io.outputColorSpace, algorithm: algorithm)
            }
        if algorithm != "cam16ucs" {
            outputCompression = nil
        } else {
            outputCompression = cache.value(\.outputCompressions, compressionKey) {
                let compression = OutputGamutCompression(spec: parameters.io.outputGamutCompress, space: outputSpace,
                                                         cat16: tables.chromaticAdaptation["CAT16"]!)
                let table = compression.maxChroma.map(Float.init)
                return (compression, gpu.device.makeBuffer(bytes: table, length: table.count * MemoryLayout<Float>.stride,
                                                           options: .storageModeShared)!)
            }
        }

        if enlarger.preflashExposure > 0 {
            let preflashLight = enlargerLight(lamp, filters: enlarger.preflashFilters, dichroics: tables.dichroicFilters)
            preflashRaw = paperRaw(untunedFilm.data.baseDensity, light: preflashLight) * enlarger.preflashExposure
        } else {
            preflashRaw = .zero
        }
        let settings = parameters.settings
        let lower = -SIMD3(parameters.filmRender.grain.densityMin)
        let upper = film.data.densityCurves.reduce(SIMD3<Double>.zero, pointwiseMax)
        printCube = settings.useEnlargerLut && !parameters.io.scanFilm
            ? DensityLUT(gpu: gpu, size: settings.lutResolution, low: lower, high: upper,
                         dyes: printFilmBands, weights: printPaperBands, gain: printExposureFactor, offset: preflashRaw) : nil
        let scanMin = print.data.densityCurves.reduce(SIMD3<Double>(repeating: .infinity), pointwiseMin)
        let scanMax = print.data.densityCurves.reduce(SIMD3<Double>.zero, pointwiseMax)
        scanCube = settings.useScannerLut
            ? DensityLUT(gpu: gpu, size: settings.lutResolution, low: parameters.io.scanFilm ? lower : scanMin,
                         high: parameters.io.scanFilm ? upper : scanMax, dyes: scanDyeBands, weights: scanCMFBands) : nil
        let gain = printExposureFactor, flash = preflashRaw
        levels = ScannerReference(parameters, film: film, paper: print, scanLight: scanLight, tables: tables) { cmy in
            let spectrum = zip(film.data.channelDensity, film.data.baseDensity).map { (cmy * $0).sum() + $1 }
            return paperRaw(spectrum, light: light) * gain + flash
        }
    }

    private func intermediate(width: Int, height: Int) -> any MTLTexture {
        gpu.makeTexture(width: width, height: height, pixelFormat: intermediateFormat)
    }

    /// `rgb_in → rgb_pre`: applies an exposure already measured from the film's raw response
    /// (see ``rawAutoExposureEV(of:)``). FilmPipeline handles cropping and rescaling.
    /// Only reads `input`, which the engine keeps across renders.
    public func encodePreprocess(_ input: any MTLTexture, autoExposureEV: Double,
                                 on encoder: Encoder) -> any MTLTexture {
        guard parameters.camera.autoExposure else { return input }
        let output = intermediate(width: input.width, height: input.height)
        gpu.encodeScale(on: encoder, input: input, output: output, by: pow(2, autoExposureEV))
        return output
    }

    /// `rgb_in → rgb_pre` for an image not yet on the GPU: uploads and meters its raw exposure.
    public func encodePreprocess(_ image: RGBImage, on encoder: Encoder) -> any MTLTexture {
        let ev = parameters.camera.autoExposure ? rawAutoExposureEV(of: image) : 0
        return encodePreprocess(gpu.upload(rgb: image.pixels, width: image.width, height: image.height),
                                autoExposureEV: ev, on: encoder)
    }

    /// `rgb_pre → log_e_film` (FilmingStage.expose): the film's raw exposure through the
    /// hanatos2025 tc LUT, × 2^exposure compensation, highlight boost, the camera's diffusion
    /// filter, lens blur, scatter and halation, as log10.
    ///
    /// Slide exposure is adjusted when scanner level correction is enabled.
    public func encodeExpose(_ rgb: any MTLTexture, autoExposureEV: Double = 0, on encoder: Encoder) -> any MTLTexture {
        // `light` holds the current result; each step that can works on it in place.
        var light = intermediate(width: rgb.width, height: rgb.height)
        var matrix = simd_float3x3(inputToXYZ)
        var transfer = parameters.io.inputCctfDecoding ? inputColourSpace.transferIndex : 0
        var gamma = Float(inputColourSpace.gamma ?? 1)
        var exposure = Float(pow(2, parameters.camera.exposureCompensationEv + autoExposureEV))
        gpu.encode("hanatos2025_raw", on: encoder, textures: [rgb, light, filmingLUT], grid: light.size) {
            $0.setBytes(&matrix, length: MemoryLayout<simd_float3x3>.size, index: 0)
            $0.setBytes(&transfer, length: 4, index: 1)
            $0.setBytes(&gamma, length: 4, index: 2)
            $0.setBytes(&exposure, length: 4, index: 3)
        }
        let halation = parameters.filmRender.halation
        let pixelSizeUm = pixelSizeUm(of: rgb)
        if halation.boostEv > 0 {
            light = gpu.encodeBoostHighlights(on: encoder, input: light, boostEv: halation.boostEv,
                                              boostRange: halation.boostRange, protectEv: halation.protectEv)
        }
        light = gpu.encodeDiffusionFilter(on: encoder, input: light, filter: parameters.camera.diffusionFilter,
                                          pixelSizeUm: pixelSizeUm)
        if parameters.camera.lensBlurUm > 0 {
            gpu.encodeGaussianBlur(on: encoder, input: light, output: light,
                                   sigma: SIMD3(repeating: parameters.camera.lensBlurUm / pixelSizeUm))
        }
        if halation.active {
            light = gpu.encodeHalation(on: encoder, input: light, halation: halation, pixelSizeUm: pixelSizeUm)
        }
        if levels.filmGain != 1 {
            gpu.encodeScale(on: encoder, input: light, output: light, by: levels.filmGain)
        }
        // The result, on a log scale: full floats.
        let logExposure = gpu.makeTexture(width: light.width, height: light.height)
        gpu.encodeLogExposure(on: encoder, input: light, output: logExposure)
        return logExposure
    }

    /// `log_e_film → cmy_film` (FilmingStage.develop): log exposure → CMY dye density through the
    /// film's characteristic curves (normalised to start at 0, exposure axis ÷ density_curve_gamma),
    /// with DIR couplers: the silver formed releases inhibitors (matrix: donor layer → receiving
    /// layer) that diffuse (Gaussian + exponential tail) and lower each layer's effective exposure,
    /// which is then developed again on the pre-coupler curves.
    /// Then grain (``encodeGrain(_:pixelSizeUm:on:)``) when it's on.
    public func encodeDevelop(_ logExposure: any MTLTexture, on encoder: Encoder) -> any MTLTexture {
        let density = encodeDevelopDensity(logExposure, on: encoder)
        guard parameters.filmRender.grain.active else { return density }
        return encodeGrain(density, pixelSizeUm: pixelSizeUm(of: logExposure), on: encoder)
    }

    private func encodeDevelopDensity(_ logExposure: any MTLTexture,
                                      on encoder: Encoder) -> any MTLTexture {
        let (width, height) = (logExposure.width, logExposure.height)
        let gamma = parameters.filmRender.densityCurveGamma
        let axis = film.data.logExposure.map { SIMD3(repeating: $0 / gamma) }
        // The result, on a log scale: full floats.
        let density = gpu.makeTexture(width: width, height: height)
        gpu.encodeInterpolate(on: encoder, input: logExposure, output: density, axis: axis, values: filmCurves)
        let couplers = parameters.filmRender.dirCouplers
        guard couplers.active else { return density }

        let correction = gpu.makeTexture(width: width, height: height)
        var matrix = simd_float3x3(inhibition.matrix.transpose)
        var maximum = SIMD3<Float>(inhibition.maximum)
        var k = SIMD3<Float>(inhibition.k)
        var reference = SIMD3<Float>(inhibition.reference)
        var positive = UInt32(inhibition.positive ? 1 : 0)
        gpu.encode("release_inhibitor", on: encoder, textures: [density, correction], grid: density.size) {
            $0.setBytes(&matrix, length: MemoryLayout<simd_float3x3>.size, index: 0)
            $0.setBytes(&maximum, length: 16, index: 1)
            $0.setBytes(&k, length: 16, index: 2)
            $0.setBytes(&reference, length: 16, index: 3)
            $0.setBytes(&positive, length: 4, index: 4)
        }

        if couplers.diffusionSizeUm > 0 {
            // The diffused correction, its Gaussian core and exponential tail blended, replaces it.
            let pixelSizeUm = pixelSizeUm(of: logExposure)
            let (core, tail) = (gpu.makeTexture(like: correction), gpu.makeTexture(like: correction))
            gpu.encodeGaussianBlur(on: encoder, input: correction, output: core,
                                   sigma: SIMD3(repeating: couplers.diffusionSizeUm / pixelSizeUm))
            gpu.encodeExponentialBlur(on: encoder, input: correction, output: tail,
                                      decay: SIMD3(repeating: couplers.diffusionTailUm / pixelSizeUm))
            let tailWeight = SIMD3(repeating: couplers.diffusionTailWeight)
            gpu.encodeWeightedSum(on: encoder, core, times: 1 - tailWeight, plus: tail, times: tailWeight, output: correction)
        }
        // Reversal film saturates on arrival, after diffusion.
        gpu.encode("receive_inhibitor", on: encoder, textures: [logExposure, correction, density], grid: density.size) {
            $0.setBytes(&k, length: 16, index: 0)
            $0.setBytes(&reference, length: 16, index: 1)
            $0.setBytes(&positive, length: 4, index: 2)
        }
        gpu.encodeInterpolate(on: encoder, input: density, output: density, axis: axis, values: filmCurvesBeforeCouplers)
        return density
    }
}

extension Simulation {
    /// `apply_grain`, sub-layer model: each channel's density is split over the film's three
    /// sensitivity sub-layers through their density curves, and each sub-layer develops as a random
    /// count of particles (`layer_particle_model`, kernel `grain_layer`), the counts per pixel set
    /// by the pixel's area and the particles' (`particle_area_um2` × scales, each sub-layer's share
    /// of the channel's maximum density), its dye clouds blurred by `blur_dye_clouds_um` · √(density
    /// per particle) pixels. The sub-layers add up, × the micro-structure's clumping (only below
    /// ~0.6 µm pixels), less the fog (`density_min`), then the final blur.
    func encodeGrain(_ density: any MTLTexture, pixelSizeUm: Double,
                     on encoder: Encoder) -> any MTLTexture {
        let grain = parameters.filmRender.grain
        let (width, height) = (density.width, density.height)
        let layers = film.data.densityCurvesLayers
        let layerMaxima = (0..<3).map { layer in
            layers.reduce(SIMD3(repeating: -Double.infinity)) { pointwiseMax($0, $1[layer]) }
        }
        let total = layerMaxima.reduce(SIMD3<Double>.zero, +)
        let fog = SIMD3(grain.densityMin)
        let particleArea = grain.sublayersActive
            ? grain.particleAreas(layers: layers, maxima: layerMaxima)
            : grain.particleAreaUm2 * SIMD3(grain.particleScale)
        // interp_density_cmy_layers: positives interpolate on −density.
        var source = density
        var axis = filmCurves
        if film.info.type == .positive {
            source = intermediate(width: width, height: height)
            gpu.encodeScale(on: encoder, input: density, output: source, by: -1)
            axis = filmCurves.map { -$0 }
        }
        // The first sub-layer's grain develops into the sum (the result, a density: full floats), the
        // others into one texture added to it.
        let (layerDensity, sum, layerGrain) = (intermediate(width: width, height: height),
                                               gpu.makeTexture(width: width, height: height),
                                               intermediate(width: width, height: height))
        let count = grain.sublayersActive ? 3 : max(1, grain.nSubLayers)
        let singleMax = filmCurves.reduce(SIMD3<Double>.zero, pointwiseMax)
        for layer in 0..<count {
            let share = grain.sublayersActive ? layerMaxima[layer] / total : SIMD3<Double>(repeating: 1)
            let maximum = grain.sublayersActive ? layerMaxima[layer] : singleMax
            let scale = grain.sublayersActive ? grain.particleScaleLayers[layer] : Double(count)
            var layerFog = SIMD3<Float>(share * fog)
            var layerMax = SIMD3<Float>(maximum + share * fog)
            let particleCount = pixelSizeUm * pixelSizeUm * share / pointwiseMax(particleArea * scale, SIMD3(repeating: 1e-12))
            var particles = SIMD3<Float>(particleCount)
            var uniformity = SIMD3<Float>(SIMD3(grain.uniformity))
            var (seed, index) = (Self.seed, UInt32(layer))
            var fastStats: UInt32 = parameters.settings.useFastStats ? 1 : 0
            if grain.sublayersActive {
                gpu.encodeInterpolate(on: encoder, input: source, output: layerDensity, axis: axis,
                                      values: layers.map { $0[layer] })
            }
            let grainOut = layer == 0 ? sum : layerGrain
            gpu.encode("grain_layer", on: encoder, textures: [grain.sublayersActive ? layerDensity : density, grainOut], grid: grainOut.size) {
                $0.setBytes(&layerFog, length: MemoryLayout<SIMD3<Float>>.size, index: 0)
                $0.setBytes(&layerMax, length: MemoryLayout<SIMD3<Float>>.size, index: 1)
                $0.setBytes(&particles, length: MemoryLayout<SIMD3<Float>>.size, index: 2)
                $0.setBytes(&uniformity, length: MemoryLayout<SIMD3<Float>>.size, index: 3)
                $0.setBytes(&seed, length: 4, index: 4)
                $0.setBytes(&index, length: 4, index: 5)
                $0.setBytes(&fastStats, length: 4, index: 6)
            }
            if grain.sublayersActive && grain.blurDyeCloudsUm > 0 {
                // In pixels, as Python passes it: blur_dye_clouds_um · √(d_max / n).
                let densityPerParticle = (maximum + share * fog) / particleCount
                gpu.encodeGaussianBlur(on: encoder, input: grainOut, output: grainOut,
                                       sigma: grain.blurDyeCloudsUm * densityPerParticle.squareRoot())
            }
            if layer > 0 {
                gpu.encodeWeightedSum(on: encoder, sum, times: SIMD3(repeating: 1),
                                      plus: layerGrain, times: SIMD3(repeating: 1), output: sum)
            }
        }
        // add_micro_structure: clumping, an independent lognormal factor of mean 1 per pixel and
        // channel with σ = micro_structure[1] nm in pixels, blurred by micro_structure[0] µm.
        let clumpingBlur = grain.microStructure[0] / pixelSizeUm
        let clumpingDeviation = grain.microStructure[1] * 0.001 / pixelSizeUm
        if !grain.sublayersActive {
            gpu.encodeScale(on: encoder, input: sum, output: sum, by: 1 / Double(count))
        } else if clumpingDeviation > 0.05 {
            let sigma2 = log(1 + clumpingDeviation * clumpingDeviation)
            var muSigma = SIMD2<Float>(Float(-sigma2 / 2), Float(sigma2.squareRoot()))
            var seed = Self.seed
            var clumping = intermediate(width: width, height: height)
            gpu.encode("lognormal_rgb", on: encoder, textures: [clumping], grid: clumping.size) {
                $0.setBytes(&seed, length: 4, index: 0)
                $0.setBytes(&muSigma, length: MemoryLayout<SIMD2<Float>>.size, index: 1)
            }
            if clumpingBlur > 0.4 {
                let blurred = intermediate(width: width, height: height)
                gpu.encodeGaussianBlur(on: encoder, input: clumping, output: blurred,
                                       sigma: SIMD3(repeating: clumpingBlur))
                clumping = blurred
            }
            gpu.encodeMultiply(on: encoder, a: sum, b: clumping, output: sum)
        }
        if grain.blur > 0 {
            gpu.encodeGaussianBlur(on: encoder, input: sum, output: sum, sigma: SIMD3(repeating: grain.blur))
        }
        gpu.sharpenGrain(sum, sigma: grain.multUsmSigma, amount: grain.multUsmAmount, on: encoder)
        let rows: [SIMD3<Double>] = film.info.channelModel == .blackAndWhite
            ? Array(repeating: SIMD3(1, 0, 0), count: 3) : [SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1)]
        gpu.encodeMatrix(on: encoder, input: sum, output: sum, rows: rows, offset: -fog)
        return sum
    }

    /// ResizingService.pixel_size_um (no crop or upscale): the film format's long side over the
    /// image's.
    func pixelSizeUm(of texture: any MTLTexture) -> Double {
        parameters.camera.filmFormatMm * 1000 / Double(max(texture.width, texture.height))
    }
}

extension Simulation {
    /// `cmy_film → log_e_print` (PrintingStage.expose): the enlarger light through the negative's
    /// dye densities and base, integrated against the paper's spectral sensitivity over 81 bands,
    /// normalised so a mid-grey negative gives the paper a unit exposure, plus preflash, × print
    /// exposure and the burn (not Spektrafilm's) through `burnMask` (``encodeBurnMask(_:on:)``),
    /// through the enlarger's diffusion filter, as log10.
    ///
    /// Scanner endpoint correction also adjusts the print exposure.
    public func encodePrintExpose(_ cmy: any MTLTexture, burnMask: (any MTLTexture)? = nil,
                                  on encoder: Encoder) -> any MTLTexture {
        let filter = parameters.enlarger.diffusionFilter
        if let printCube, burnMask == nil {
            let raw = printCube.lookup(cmy, gpu: gpu, encoder: encoder)
            gpu.encodeScale(on: encoder, input: raw, output: raw, by: parameters.enlarger.printExposure * levels.printGain)
            let filtered = gpu.encodeDiffusionFilter(on: encoder, input: raw, filter: filter, pixelSizeUm: pixelSizeUm(of: cmy))
            gpu.encodeLogExposure(on: encoder, input: filtered, output: raw)
            return raw
        }
        let output = gpu.makeTexture(width: cmy.width, height: cmy.height)
        var bandCount = UInt32(printFilmBands.count)
        var factors = SIMD2<Float>(Float(printExposureFactor), Float(parameters.enlarger.printExposure * levels.printGain))
        var preflash = SIMD3<Float>(preflashRaw)
        // Without a mask, 0 stops: the kernel leaves the burn out (and reads `cmy` in the mask's place).
        var burnStops = burnMask == nil ? 0 : Float(parameters.enlarger.burn?.stops ?? 0)
        // The filter spreads the exposure itself, so the kernel leaves the log to after it.
        var linear = UInt32(filter.active ? 1 : 0)
        gpu.encode("print_exposure", on: encoder, textures: [cmy, output, burnMask ?? cmy], grid: output.size) {
            $0.setBytes(printFilmBands, length: printFilmBands.count * MemoryLayout<SIMD4<Float>>.stride, index: 0)
            $0.setBytes(printPaperBands, length: printPaperBands.count * MemoryLayout<SIMD4<Float>>.stride, index: 1)
            $0.setBytes(&bandCount, length: 4, index: 2)
            $0.setBytes(&factors, length: MemoryLayout<SIMD2<Float>>.size, index: 3)
            $0.setBytes(&preflash, length: MemoryLayout<SIMD3<Float>>.size, index: 4)
            $0.setBytes(&linear, length: 4, index: 5)
            $0.setBytes(&burnStops, length: 4, index: 6)
        }
        guard filter.active else { return output }
        gpu.encodeLogExposure(on: encoder, input: gpu.encodeDiffusionFilter(on: encoder, input: output, filter: filter,
                                                                            pixelSizeUm: pixelSizeUm(of: cmy)),
                              output: output)
        return output
    }

    /// The long side the burn's mask is fitted on, whatever the image's size, so the preview, the
    /// screen-size render and the whole photo burn alike.
    static let burnMaskLongSide = 256

    /// Where the burn falls (not Spektrafilm's), 0 to 1 in `.r`, from the film's log exposure: what's
    /// over the threshold (``Parameters/Burn``), fitted to the photo's edges by Apple's guided
    /// filter, so a dark head against a bright sky stays out of it while the whole sky, clouds and
    /// all, burns alike. The fit runs on the image at ``burnMaskLongSide`` and is drawn back at full
    /// size along the full image's edges. Nil when there's no burn.
    public func encodeBurnMask(_ logExposure: any MTLTexture, on encoder: Encoder) -> (any MTLTexture)? {
        guard let burn = parameters.enlarger.burn, burn.stops != 0 else { return nil }
        let scale = min(1, Double(Self.burnMaskLongSide) / Double(max(logExposure.width, logExposure.height)))
        let small = gpu.makeTexture(width: max(1, Int((Double(logExposure.width) * scale).rounded())),
                                    height: max(1, Int((Double(logExposure.height) * scale).rounded())))
        let bright = gpu.makeTexture(width: small.width, height: small.height, pixelFormat: .r32Float)
        let coefficients = gpu.makeTexture(width: small.width, height: small.height)
        let mask = gpu.makeTexture(width: logExposure.width, height: logExposure.height, pixelFormat: .r32Float)
        encoder.encodeCommands {
            MPSImageLanczosScale(device: gpu.device).encode(commandBuffer: $0, sourceTexture: logExposure,
                                                            destinationTexture: small)
        }
        var threshold = Float(burn.threshold)
        gpu.encode("burn_threshold", on: encoder, textures: [small, bright], grid: small.size) {
            $0.setBytes(&threshold, length: 4, index: 0)
        }
        // A window of 9 of the 256 pixels (3.5 % of the long side); ε in (log10 exposure)²: edges
        // under about 0.2 stops are smoothed over.
        let filter = MPSImageGuidedFilter(device: gpu.device, kernelDiameter: 9)
        filter.epsilon = 0.004
        encoder.encodeCommands {
            filter.encodeRegression(to: $0, sourceTexture: bright, guidanceTexture: small, weightsTexture: nil,
                                    destinationCoefficientsTexture: coefficients)
            filter.encodeReconstruction(to: $0, guidanceTexture: logExposure, coefficientsTexture: coefficients,
                                        destinationTexture: mask)
        }
        return mask
    }
}

extension Simulation {
    /// `log_e_print → cmy_print` (PrintingStage.develop, `develop_print_morph`): the paper's log
    /// exposure → CMY dye density through its (optionally morphed) fitted curves.
    public func encodePrintDevelop(_ logExposure: any MTLTexture, on encoder: Encoder) -> any MTLTexture {
        let density = gpu.makeTexture(width: logExposure.width, height: logExposure.height)
        gpu.encodeInterpolate(on: encoder, input: logExposure, output: density,
                              axis: print.data.logExposure.map { SIMD3(repeating: $0) }, values: printDevelopCurves)
        return density
    }
}

extension Simulation {
    /// `rgb_in → rgb_out`: filming, printing (skipped when scanning the film itself) and scanning.
    public func encode(_ image: RGBImage, on encoder: Encoder) -> any MTLTexture {
        let logExposure = encodeExpose(encodePreprocess(image, on: encoder), on: encoder)
        return encodePrintAndScan(encodeDevelop(logExposure, on: encoder),
                                  burnMask: encodeBurnMask(logExposure, on: encoder), on: encoder)
    }

    /// `cmy_film → rgb_out`: printing (skipped when scanning the film itself), burned through
    /// `burnMask`, and scanning. Only reads `cmyFilm`.
    public func encodePrintAndScan(_ cmyFilm: any MTLTexture, burnMask: (any MTLTexture)? = nil,
                                   on encoder: Encoder) -> any MTLTexture {
        let cmy = parameters.io.scanFilm
            ? cmyFilm : encodePrintDevelop(encodePrintExpose(cmyFilm, burnMask: burnMask, on: encoder), on: encoder)
        return encodeScan(cmy, on: encoder)
    }

    /// `cmy_print` (or `cmy_film` when scanning film) → `rgb_out` (ScanningStage.scan): to linear
    /// output RGB, gamut compression, the scanner's lens blur and unsharp mask, and encoding.
    public func encodeScan(_ cmy: any MTLTexture, on encoder: Encoder) -> any MTLTexture {
        let rgb = encodeOutputCompression(encodeDensityToRGB(cmy, on: encoder), on: encoder)
        return encodeOutputEncoding(encodeScannerOptics(rgb, on: encoder), on: encoder)
    }

    /// `cmy_print` (or `cmy_film` when scanning film) → linear RGB in the output colour space
    /// (ScanningStage._density_to_rgb before output gamut compression): the dyes viewed under the
    /// profile's viewing illuminant, integrated to XYZ, plus print glare, adapted (CAT02) and
    /// converted to RGB.
    ///
    /// Reference levels apply in XYZ before glare.
    public func encodeDensityToRGB(_ cmy: any MTLTexture, on encoder: Encoder) -> any MTLTexture {
        let xyz: any MTLTexture
        if let scanCube {
            xyz = scanCube.lookup(cmy, gpu: gpu, encoder: encoder)
        } else {
            xyz = gpu.makeTexture(width: cmy.width, height: cmy.height)
            var bandCount = UInt32(scanDyeBands.count)
            gpu.encode("scan_xyz", on: encoder, textures: [cmy, xyz], grid: xyz.size) {
                $0.setBytes(scanDyeBands, length: scanDyeBands.count * MemoryLayout<SIMD4<Float>>.stride, index: 0)
                $0.setBytes(scanCMFBands, length: scanCMFBands.count * MemoryLayout<SIMD4<Float>>.stride, index: 1)
                $0.setBytes(&bandCount, length: 4, index: 2)
            }
        }
        if levels.slope != 1 || levels.intercept != 0 {
            var line = SIMD2(Float(levels.slope), Float(levels.intercept))
            gpu.encode("scanner_levels", on: encoder, textures: [xyz], grid: xyz.size) {
                $0.setBytes(&line, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
            }
        }
        // add_glare: only on prints (Python passes no glare when scanning film).
        let glare = parameters.printRender.glare
        if !parameters.io.scanFilm && glare.active && glare.percent > 0 {
            let amount = gpu.encodeGlareAmount(on: encoder, width: cmy.width, height: cmy.height, glare: glare,
                                               seed: Self.seed)
            gpu.encodeWeightedSum(on: encoder, xyz, times: SIMD3(repeating: 1), plus: amount, times: scanWhite, output: xyz)
        }
        gpu.encodeMatrix(on: encoder, input: xyz, output: xyz, rows: (0..<3).map { scanToOutput.transpose[$0] })
        return xyz
    }

    /// Linear output RGB → the same, compressed into the output RGB cube
    /// (ScanningStage._density_to_rgb's `compress_rgb`), in place in `rgb`.
    public func encodeOutputCompression(_ rgb: any MTLTexture, on encoder: Encoder) -> any MTLTexture {
        alternate?.encode(self, rgb, encoder)
        guard let outputCompression else { return rgb }
        return gpu.encodeOutputCompression(outputCompression.model, maxChroma: outputCompression.maxChroma,
                                           on: encoder, rgb: rgb)
    }

    /// The scanner's lens blur, then its unsharp mask: `rgb + amount · (rgb − blur(rgb, σ))`
    /// (ScanningStage._apply_blur_and_unsharp), in place in `rgb`.
    public func encodeScannerOptics(_ rgb: any MTLTexture, on encoder: Encoder) -> any MTLTexture {
        if parameters.scanner.lensBlur > 0 {
            gpu.encodeGaussianBlur(on: encoder, input: rgb, output: rgb, sigma: SIMD3(repeating: parameters.scanner.lensBlur))
        }
        let (sigma, amount) = (parameters.scanner.unsharpMask[0], parameters.scanner.unsharpMask[1])
        if sigma > 0 && amount > 0 {
            // rgb + amount · (rgb − blur) as (1 + amount) · rgb − amount · blur, in one pass.
            let blurred = gpu.makeTexture(width: rgb.width, height: rgb.height)
            gpu.encodeGaussianBlur(on: encoder, input: rgb, output: blurred, sigma: SIMD3(repeating: sigma))
            gpu.encodeWeightedSum(on: encoder, rgb, times: SIMD3(repeating: 1 + amount),
                                  plus: blurred, times: SIMD3(repeating: -amount), output: rgb)
        }
        return rgb
    }

    /// The output colour space's transfer function (ScanningStage._apply_cctf_encoding: colour's
    /// RGB_to_RGB from the space to itself), in place in `rgb`.
    public func encodeOutputEncoding(_ rgb: any MTLTexture, on encoder: Encoder) -> any MTLTexture {
        guard parameters.io.outputCctfEncoding else { return rgb }
        // RGB → XYZ → RGB: up to 9e-5 off the identity where colour's XYZ → RGB matrix is the
        // rounded published one (sRGB, Adobe RGB, ProPhoto). Its CAT02 between the space's white
        // and itself is the identity up to rounding, so left out.
        var matrix = simd_float3x3(simd_double3x3(rows: outputColourSpace.xyzToRGB)
                                   * simd_double3x3(rows: outputColourSpace.rgbToXYZ))
        if parameters.workflow.passthrough { matrix = matrix_identity_float3x3 }
        var transfer = outputColourSpace.transferIndex
        var gamma = Float(1 / (outputColourSpace.gamma ?? 1))
        gpu.encode("encode_rgb", on: encoder, textures: [rgb, rgb], grid: rgb.size) {
            $0.setBytes(&matrix, length: MemoryLayout<simd_float3x3>.size, index: 0)
            $0.setBytes(&transfer, length: 4, index: 1)
            $0.setBytes(&gamma, length: 4, index: 2)
        }
        return rgb
    }
}

/// Saturation is calibrated at half the maximum silver density. The receiver
/// reference deliberately excludes the user-controlled coupler amount.
struct Inhibition {
    let maximum, k, reference: SIMD3<Double>
    let matrix: simd_double3x3
    let positive: Bool

    init(curves: [SIMD3<Double>], settings: Parameters.DirCouplers, positive: Bool) {
        self.positive = positive
        maximum = curves.reduce(.zero) { pointwiseMax($0, $1) }
        matrix = settings.matrix
        let ceiling = positive ? maximum * settings.unitMatrix : maximum
        reference = ceiling * 0.5
        k = ceiling * SIMD3(positive ? settings.langmuirReceiverKRgb : settings.langmuirDonorKRgb)
    }

    func correction(_ density: SIMD3<Double>) -> SIMD3<Double> {
        let signal = positive ? (maximum - density) * matrix : density
        let saturated = signal * (k + reference) / pointwiseMax(k + signal, SIMD3(repeating: 1e-30))
        return positive ? saturated : saturated * matrix
    }
}

func curvesBeforeCouplers(_ curves: [SIMD3<Double>], logExposure: [Double],
                          inhibition: Inhibition) -> [SIMD3<Double>] {
    let positive = inhibition.positive
    let shifted = zip(curves, logExposure).map { density, exposure in
        SIMD3(repeating: exposure) - inhibition.correction(density)
    }
    var corrected = curves
    for channel in 0..<3 {
        let xp = shifted.map { $0[channel] }
        let fp = curves.map { positive ? -$0[channel] : $0[channel] }
        for (index, exposure) in logExposure.enumerated() {
            let value = interp(exposure, xp, fp)
            corrected[index][channel] = positive ? -value : value
        }
    }
    return corrected
}

/// colour-science's `matrix_chromatic_adaptation_VonKries` between two xy whites (Y = 1).
func vonKries(from source: SIMD2<Double>, to destination: SIMD2<Double>, transform rows: [SIMD3<Double>]) -> simd_double3x3 {
    func xyz(_ xy: SIMD2<Double>) -> SIMD3<Double> { SIMD3(xy.x / xy.y, 1, (1 - (xy.x + xy.y)) / xy.y) }
    let m = simd_double3x3(rows: rows)
    let gain = (m * xyz(destination)) / (m * xyz(source))
    return m.inverse * simd_double3x3(diagonal: gain) * m
}

extension GPU {
    /// `compute_random_glare_amount`: per pixel a lognormal amount with mean `percent` / 100 and
    /// standard deviation `roughness · percent` / 100 (`fast_lognormal_from_mean_std`), blurred by
    /// `blur` pixels; the same value in all three channels.
    func encodeGlareAmount(on encoder: Encoder, width: Int, height: Int,
                           glare: Parameters.Glare, seed: UInt32) -> any MTLTexture {
        let (mean, deviation) = (glare.percent, glare.roughness * glare.percent)
        let sigma2 = log(1 + deviation * deviation / (mean * mean))
        var muSigma = SIMD2<Float>(Float(log(mean) - sigma2 / 2), Float(sigma2.squareRoot()))
        var seed = seed
        let amount = makeTexture(width: width, height: height)
        encode("glare_lognormal", on: encoder, textures: [amount], grid: amount.size) {
            $0.setBytes(&seed, length: 4, index: 0)
            $0.setBytes(&muSigma, length: MemoryLayout<SIMD2<Float>>.size, index: 1)
        }
        guard glare.blur > 0 else { return amount }
        let blurred = makeTexture(width: width, height: height)
        encodeGaussianBlur(on: encoder, input: amount, output: blurred, sigma: SIMD3(repeating: glare.blur))
        return blurred
    }
}

/// What building a ``Simulation`` costs most — the hanatos2025 spectra, each film's tc LUT and
/// each output space's C_max table — kept for the next simulation built with the same inputs:
/// the app builds one per change of a control. The GPU copies are only ever read, so simulations
/// share them, and ``shared`` keeps them from one photo to the next. The lock guards every access.
public final class SimulationCache: @unchecked Sendable {
    public static let shared = SimulationCache()

    struct FilmingLUTKey: Hashable {
        let film: String
        let method: String
        let filter: String
        let adaptationWindow: Bool
        let inputGamutCompress: Parameters.InputGamutCompressSpec
        let uv, ir: [Double]
        let surface: Bool
        let blur: Double
    }

    struct OutputCompressionKey: Hashable {
        let space: String
        let spec: Parameters.OutputGamutCompressSpec
    }

    private let lock = NSLock()
    private var spectra: (method: String, values: NPYArray)?
    fileprivate var alternates: [String: AlternateGamut] = [:]
    fileprivate var filmingLUTs: [FilmingLUTKey: (values: [SIMD3<Double>], texture: any MTLTexture)] = [:]
    fileprivate var outputCompressions: [OutputCompressionKey: (model: OutputGamutCompression, maxChroma: any MTLBuffer)] = [:]

    public init() {}

    /// Most entries kept per table: a film's LUT takes 2 MB, and dragging a filter makes one per step.
    private static let limit = 64

    fileprivate func value<Key: Hashable, Value>(_ table: ReferenceWritableKeyPath<SimulationCache, [Key: Value]>, _ key: Key,
                                                 make: () throws -> Value) rethrows -> Value {
        if let kept = lock.withLock({ self[keyPath: table][key] }) { return kept }
        let made = try make()
        lock.withLock {
            if self[keyPath: table].count >= Self.limit { self[keyPath: table].removeAll() }
            self[keyPath: table][key] = made
        }
        return made
    }

    fileprivate func spectra(method: String) throws -> NPYArray {
        if let kept = lock.withLock({ spectra }), kept.method == method { return kept.values }
        let values = try Tables.loadSpectraLUT(method: method)
        lock.withLock { spectra = (method, values) }
        return values
    }
}

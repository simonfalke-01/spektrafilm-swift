import CoreGraphics
import simd
import Foundation
import Metal

public enum PipelineError: LocalizedError {
    case invalid(String)
    public var errorDescription: String? {
        switch self { case .invalid(let message): message }
    }
}

extension Parameters {
    /// Accept partial Python-style dictionaries. Unknown settings fail at the boundary.
    public static func overrides(_ data: Data, defaults: Parameters = Parameters()) throws -> Parameters {
        typealias Object = [String: Any]
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        func merge(_ base: Object, _ patch: Object, _ path: String) throws -> Object {
            var result = base
            for (name, value) in patch {
                let key = path == "print_render." && name == "density_curves_morph" ? "chemistry" : name
                guard let old = base[key] else {
                    guard ["taps.inject","taps.collect","film_render.development_time","print_render.development_time","film_render.chemistry.development_time","print_render.chemistry.development_time"].contains(path+key)
                    else { throw PipelineError.invalid("Unknown parameter " + path + key) }
                    result[key] = value
                    continue
                }
                if let a = old as? Object, let b = value as? Object {
                    result[key] = try merge(a, b, path+key+".")
                } else {
                    if let a = old as? [Any], let b = value as? [Any], a.count != b.count {
                        throw PipelineError.invalid("Wrong length for " + path + key)
                    }
                    result[key] = value
                }
            }
            return result
        }
        let base = try JSONSerialization.jsonObject(with: encoder.encode(defaults)) as! Object
        guard let patch = try JSONSerialization.jsonObject(with: data) as? Object else {
            throw PipelineError.invalid("Expected a parameter object")
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(Self.self, from: JSONSerialization.data(withJSONObject: merge(base,patch,"")))
    }

    public mutating func digest(film: Profile, paper: Profile) throws {
        applyNeutralPrintFilters(film: film, print: paper, database: try Tables.loadNeutralPrintFilters())
        if settings.previewMode { applyPreviewMode() }
        applyFilmSpecifics(film)
        if debug.lutMode {
            debug.deactivateSpatialEffects = true
            debug.deactivateStochasticEffects = true
            camera.autoExposure = false
            camera.exposureCompensationEv = 0
            enlarger.printExposureCompensation = false
            enlarger.printExposure = 1
            filmRender.halation.boostEv = 0
            scanner.whiteCorrection = false
            scanner.blackCorrection = false
            // Per-image trims, framing and the acceleration LUTs would bake into the sampled transform.
            enlarger.yFilterShift = 0
            enlarger.mFilterShift = 0
            enlarger.preflashExposure = 0
            enlarger.preflashYFilterShift = 0
            enlarger.preflashMFilterShift = 0
            io.crop = false
            io.upscaleFactor = 1
            settings.useEnlargerLut = false
            settings.useScannerLut = false
        }
        if debug.deactivateSpatialEffects {
            filmRender.halation.active = false
            filmRender.dirCouplers.diffusionSizeUm = 0
            filmRender.grain.blur = 0
            filmRender.grain.blurDyeCloudsUm = 0
            filmRender.grain.multUsmAmount = 0
            printRender.glare.blur = 0
            camera.lensBlurUm = 0
            enlarger.lensBlur = 0
            camera.diffusionFilter.active = false
            enlarger.diffusionFilter.active = false
            scanner.lensBlur = 0
            scanner.unsharpMask = [0,0]
        }
        if debug.deactivateStochasticEffects {
            filmRender.grain.active = false
            printRender.glare.active = false
        }
    }

    func validate(_ tables: Tables) throws {
        for chemistry in [filmRender.chemistry, printRender.chemistry] where chemistry.active {
            guard [chemistry.gammaFactor, chemistry.gammaFactorFast, chemistry.gammaFactorSlow,
                   chemistry.gammaFactorRed, chemistry.gammaFactorGreen, chemistry.gammaFactorBlue].allSatisfy({ $0 > 0 }),
                  (0...1).contains(chemistry.developerExhaustion) else {
                throw PipelineError.invalid("Invalid chemistry gamma or exhaustion")
            }
        }
        let grain = filmRender.grain
        guard [grain.rmsGranularity, grain.uniformity, grain.densityMin, grain.particleScaleSublayers].allSatisfy({ $0.count == 3 }),
              grain.rmsGranularity.allSatisfy({ $0 >= 0 }), grain.particleScaleSublayers.allSatisfy({ $0 > 0 })
        else { throw PipelineError.invalid("Invalid grain parameters") }
        let dir = filmRender.dirCouplers
        guard [dir.langmuirDonorKRgb, dir.langmuirReceiverKRgb].allSatisfy({
            $0.count == 3 && $0.allSatisfy { $0 > 0 }
        }) else { throw PipelineError.invalid("Langmuir constants must be three positive values") }
        guard Workflow.routes.contains(workflow.route), (2...65).contains(settings.convertLutResolution)
        else { throw PipelineError.invalid("Invalid workflow or conversion resolution") }
        let methods = ["center_weighted","average","median","partial","matrix","multi_zone","highlight_weighted"]
        guard methods.contains(camera.autoExposureMethod), (["hanatos2025"] + Tables.reflectanceMethods).contains(settings.rgbToRawMethod),
              tables.hasIlluminant(enlarger.illuminant),
              ["locus", "inscribed_hull"].contains(io.inputGamutCompress.boundary),
              io.inputGamutCompress.hullDetail > 0,
              ["xy","oklch"].contains(io.inputGamutCompress.algorithm),
              ["cam16ucs","off","oklch","oklrab","jzazbz","aces_rgc"].contains(io.outputGamutCompress.algorithm)
        else { throw PipelineError.invalid("Unknown metering, illuminant, spectral or gamut method") }
        guard io.cropCenter.count == 2, io.cropSize.count == 2, (io.cropCenter+io.cropSize).allSatisfy({ (0...1).contains($0) }),
              io.upscaleFactor > 0, io.upscaleFactor <= 64, camera.filmFormatMm > 0,
              camera.filterUv.count == 3, camera.filterIr.count == 3,
              camera.filterUv[2] > 0, camera.filterIr[2] > 0, (0...100).contains(settings.spectralGaussianBlur),
              (2...65).contains(settings.lutResolution), (1...128).contains(filmRender.grain.nSubLayers),
              filmRender.densityCurveGamma > 0, !filmRender.grain.active || filmRender.grain.particleAreaUm2 > 0,
              !(scanner.blackCorrection && scanner.whiteCorrection && scanner.whiteLevel <= scanner.blackLevel)
        else { throw PipelineError.invalid("Invalid geometry, filter, grain, scanner or LUT settings") }
    }
}

/// A reusable single-owner render session. Inputs and taps are interleaved RGB float buffers.
public final class FilmPipeline {
    public private(set) var film, paper: Profile
    public let gpu: GPU
    private let tables: Tables
    private let cache = SimulationCache.shared
    private var last: Simulation?
    private struct ConvertLUTKey: Equatable {
        let film: String
        let convert: Parameters.ConvertFilm
        let inputSpace: String
        let inputDecode: Bool
        let size: Int
    }
    private var convertLUTCache: (key: ConvertLUTKey, converter: FilmConverter, cube: DensityLUT)?
    /// The exposure last metered from each input still on the GPU. It depends on the photo and the
    /// film's response alone, so an edit to anything else doesn't meter the whole photo again.
    private struct Metered {
        weak var input: (any MTLTexture)?
        weak var response: (any MTLTexture)?
        let method: String
        let decoding: Bool
        let space: String
        let ev: Double
    }
    private var metered: [Metered] = []
    public private(set) var elapsedMS = 0.0
    public private(set) var timings: [String: Double] = [:]

    public init(film: String = "kodak_portra_400", paper: String = "kodak_portra_endura") throws {
        let names = try Profile.stocks()
        guard names.contains(film), names.contains(paper) else { throw PipelineError.invalid("Unknown film or paper") }
        self.film = try Profile.load(film)
        self.paper = try Profile.load(paper)
        gpu = try GPU()
        tables = try Tables.load()
    }

    /// Change stocks while retaining the Metal device, shaders and spectral cache.
    public func select(film: Profile, paper: Profile) {
        self.film = film
        self.paper = paper
        last = nil
    }

    private func autoExposureEV(of image: RGBImage, uploaded: any MTLTexture, _ sim: Simulation) -> Double {
        let (camera, io) = (sim.parameters.camera, sim.parameters.io)
        if let hit = metered.first(where: {
            $0.input === uploaded && $0.response === sim.filmingLUT && $0.method == camera.autoExposureMethod
                && $0.decoding == io.inputCctfDecoding && $0.space == io.inputColorSpace
        }) { return hit.ev }
        let ev = sim.rawAutoExposureEV(of: image)
        metered.removeAll { $0.input == nil || $0.response == nil || $0.input === uploaded }
        metered.append(Metered(input: uploaded, response: sim.filmingLUT, method: camera.autoExposureMethod,
                               decoding: io.inputCctfDecoding, space: io.inputColorSpace, ev: ev))
        return ev
    }

    private func cachedConvert(_ sim: Simulation, _ p: Parameters) throws -> (converter: FilmConverter, cube: DensityLUT?) {
        let key = ConvertLUTKey(film: film.info.name, convert: p.filmRender.convert,
                                inputSpace: p.io.inputColorSpace, inputDecode: p.io.inputCctfDecoding,
                                size: p.settings.convertLutResolution)
        if p.settings.useConvertLut, let hit = convertLUTCache, hit.key == key {
            return (hit.converter, hit.cube)
        }
        let converter = try FilmConverter(sim)
        if p.settings.useConvertLut {
            let cube = converter.cube(gpu: gpu, size: p.settings.convertLutResolution)
            convertLUTCache = (key, converter, cube)
            return (converter, cube)
        }
        return (converter, nil)
    }

    public func process(_ source: RGBImage, parameters: Parameters = Parameters(),
                        inject: String? = nil, collect: String? = nil, fast: Bool = false, digested: Bool = false,
                        meteredEV: Double? = nil, uploaded: (any MTLTexture)? = nil) throws -> RGBImage {
        let start = ContinuousClock.now
        timings.removeAll(keepingCapacity: true)
        var p = parameters
        if p.workflow.route != "input > film > print > scan" {
            p.io.scanFilm = !p.workflow.route.contains(" > print > ")
        }
        if !digested { try p.digest(film: film, paper: paper) }
        try p.validate(tables)
        var taps = ["rgb_in", "rgb_pre"]
        if !p.workflow.passthrough {
            if !p.workflow.convert { taps.append("log_e_film") }
            taps.append("cmy_film")
            if !p.io.scanFilm { taps += ["log_e_print", "cmy_print"] }
        }
        taps.append("rgb_out")
        guard let first = taps.firstIndex(of: inject ?? p.taps.inject ?? "rgb_in"),
              let end = taps.firstIndex(of: collect ?? p.taps.collect ?? "rgb_out"), first <= end,
              min(source.width,source.height) > 0, max(source.width,source.height) <= 16384,
              source.pixels.count == source.width*source.height*3
        else { throw PipelineError.invalid("Invalid tap order, route or image dimensions") }
        if first == end { elapsedMS = 0; return source }
        var image = source
        if first == 0 {
            image = try source.prepared(p.io)
            // The crop changes extent, not the physical pitch at which the film was sampled.
            p.camera.filmFormatMm *= Double(max(image.width,image.height)) /
                (Double(max(source.width,source.height))*p.io.upscaleFactor)
        }
        let format: MTLPixelFormat = fast ? .rgba16Float : .rgba32Float
        if last?.parameters != p || last?.intermediateFormat != format {
            last = try Simulation(parameters: p, film: film, print: paper, gpu: gpu, tables: tables,
                                  cache: cache, intermediateFormat: format)
        }
        let sim = last!
        let convert = p.workflow.convert && first <= 1 && end > 1
        let convertBundle = convert ? try cachedConvert(sim, p) : nil
        let converter = convertBundle?.converter
        let cube = convertBundle?.cube
        if let converter, cube == nil {
            for i in stride(from: 0, to: image.pixels.count, by: 3) {
                var v = SIMD3(Double(image.pixels[i]), Double(image.pixels[i+1]), Double(image.pixels[i+2]))
                if converter.decode {
                    for c in 0..<3 { v[c] = converter.space.decode(v[c]) }
                }
                let density = converter.invert(converter.deviceTransform * v)
                for c in 0..<3 { image.pixels[i+c] = Float(density[c]) }
            }
        }
        let ev = first == 0 && !p.workflow.convert && !p.workflow.passthrough && p.camera.autoExposure ? (meteredEV ?? uploaded.map { autoExposureEV(of: source, uploaded: $0, sim) } ?? sim.rawAutoExposureEV(of: source)) : 0
        // `uploaded` holds the source as it came: usable unless a step above changed the pixels.
        let unchanged = first == 0 && !p.io.crop && p.io.upscaleFactor == 1 && (converter == nil || cube != nil)
        let input = uploaded.flatMap { unchanged ? $0 : nil }
            ?? gpu.upload(rgb: image.pixels, width: image.width, height: image.height)
        func stage(_ i: Int, _ texture: any MTLTexture, _ encoder: Encoder) -> any MTLTexture {
            switch taps[i] {
            case "rgb_in": return texture
            case "rgb_pre" where p.workflow.passthrough: return sim.passthrough(texture, on: encoder)
            case "rgb_pre" where p.workflow.convert:
                guard let cube, let converter else { return texture }
                let target = sim.transformInput(texture, matrix: converter.deviceTransform, on: encoder)
                return cube.lookup(target, gpu: gpu, encoder: encoder)
            case "rgb_pre": return sim.encodeExpose(texture, autoExposureEV: ev, on: encoder)
            case "log_e_film": return sim.encodeDevelop(texture, on: encoder)
            case "cmy_film" where !p.io.scanFilm: return sim.encodePrintExpose(texture, on: encoder)
            case "log_e_print": return sim.encodePrintDevelop(texture, on: encoder)
            default: return sim.encodeScan(texture, on: encoder)
            }
        }
        var out = input
        if p.debug.printTimings {
            for i in first..<end {
                let before = ContinuousClock.now
                out = try gpu.run { stage(i, out, $0) }
                timings[taps[i+1]] = (ContinuousClock.now - before) / .milliseconds(1)
            }
        } else {
            out = try gpu.run { encoder in
                (first..<end).reduce(input) { stage($1, $0, encoder) }
            }
        }
        let result = RGBImage(width: out.width, height: out.height, pixels: gpu.download(out))
        elapsedMS = (ContinuousClock.now - start) / .milliseconds(1)
        return result
    }

    /// Uploads an input frame once into GPU VRAM so repeated interactive renders skip CPU RGB->RGBA repacking.
    public func uploadInput(_ source: RGBImage) -> any MTLTexture {
        gpu.upload(rgb: source.pixels, width: source.width, height: source.height)
    }

    /// Runs the full Metal film/print/scan pipeline from a pre-uploaded GPU texture directly to a
    /// packed `CGImage` without downloading float pixels back to CPU or re-uploading.
    public func processToCGImage(
        uploaded input: any MTLTexture,
        autoExposureSource: RGBImage,
        parameters: Parameters = Parameters(),
        fast: Bool = false,
        digested: Bool = false,
        bits: Int = 8,
        colorSpace: CGColorSpace
    ) throws -> CGImage {
        let start = ContinuousClock.now
        var p = parameters
        if p.workflow.route != "input > film > print > scan" {
            p.io.scanFilm = !p.workflow.route.contains(" > print > ")
        }
        if !digested { try p.digest(film: film, paper: paper) }
        try p.validate(tables)
        var taps = ["rgb_in", "rgb_pre"]
        if !p.workflow.passthrough {
            if !p.workflow.convert { taps.append("log_e_film") }
            taps.append("cmy_film")
            if !p.io.scanFilm { taps += ["log_e_print", "cmy_print"] }
        }
        taps.append("rgb_out")

        let format: MTLPixelFormat = fast ? .rgba16Float : .rgba32Float
        if last?.parameters != p || last?.intermediateFormat != format {
            last = try Simulation(parameters: p, film: film, print: paper, gpu: gpu, tables: tables,
                                  cache: cache, intermediateFormat: format)
        }
        let sim = last!
        let convert = p.workflow.convert
        let convertBundle = convert ? try cachedConvert(sim, p) : nil
        let converter = convertBundle?.converter
        let cube = convertBundle?.cube
        let ev = !p.workflow.convert && !p.workflow.passthrough && p.camera.autoExposure ? autoExposureEV(of: autoExposureSource, uploaded: input, sim) : 0

        func stage(_ i: Int, _ texture: any MTLTexture, _ encoder: Encoder) -> any MTLTexture {
            switch taps[i] {
            case "rgb_in": return texture
            case "rgb_pre" where p.workflow.passthrough: return sim.passthrough(texture, on: encoder)
            case "rgb_pre" where p.workflow.convert:
                guard let cube, let converter else { return texture }
                let target = sim.transformInput(texture, matrix: converter.deviceTransform, on: encoder)
                return cube.lookup(target, gpu: gpu, encoder: encoder)
            case "rgb_pre": return sim.encodeExpose(texture, autoExposureEV: ev, on: encoder)
            case "log_e_film": return sim.encodeDevelop(texture, on: encoder)
            case "cmy_film" where !p.io.scanFilm: return sim.encodePrintExpose(texture, on: encoder)
            case "log_e_print": return sim.encodePrintDevelop(texture, on: encoder)
            default: return sim.encodeScan(texture, on: encoder)
            }
        }

        let out = try gpu.run { encoder in
            (0..<(taps.count - 1)).reduce(input) { stage($1, $0, encoder) }
        }
        let cg = try gpu.image(of: out, bits: bits, colorSpace: colorSpace)
        elapsedMS = (ContinuousClock.now - start) / .milliseconds(1)
        return cg
    }
}

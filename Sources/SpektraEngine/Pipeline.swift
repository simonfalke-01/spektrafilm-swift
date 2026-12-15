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
            for (key, value) in patch {
                guard let old = base[key] else {
                    guard ["taps.inject","taps.collect","film_render.development_time","print_render.development_time"].contains(path+key)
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
        }
        if debug.deactivateSpatialEffects {
            filmRender.halation.active = false
            filmRender.dirCouplers.diffusionSizeUm = 0
            filmRender.grain.blur = 0
            filmRender.grain.blurDyeCloudsUm = 0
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
        let methods = ["center_weighted","average","median","partial","matrix","multi_zone","highlight_weighted"]
        guard methods.contains(camera.autoExposureMethod), (["hanatos2025"] + Tables.reflectanceMethods).contains(settings.rgbToRawMethod),
              tables.illuminants[enlarger.illuminant] != nil,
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
    private let cache = SimulationCache()
    private var last: Simulation?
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

    public func process(_ source: RGBImage, parameters: Parameters = Parameters(),
                        inject: String? = nil, collect: String? = nil, fast: Bool = false, digested: Bool = false,
                        meteredEV: Double? = nil) throws -> RGBImage {
        let start = ContinuousClock.now
        timings.removeAll(keepingCapacity: true)
        var p = parameters
        if !digested { try p.digest(film: film, paper: paper) }
        try p.validate(tables)
        let taps = ["rgb_in","rgb_pre","log_e_film","cmy_film"] + (p.io.scanFilm ? [] : ["log_e_print","cmy_print"]) + ["rgb_out"]
        guard let first = taps.firstIndex(of: inject ?? p.taps.inject ?? "rgb_in"),
              let end = taps.firstIndex(of: collect ?? p.taps.collect ?? "rgb_out"), first <= end,
              min(source.width,source.height) > 0, max(source.width,source.height) <= 16384,
              source.pixels.count == source.width*source.height*3
        else { throw PipelineError.invalid("Invalid tap order, route or image dimensions") }
        if first == end { elapsedMS = 0; return source }
        var image = source
        var ev = 0.0
        if first == 0 {
            guard let space = tables.colourSpaces[p.io.inputColorSpace] else {
                throw PipelineError.invalid("Unknown input colour space")
            }
            if p.camera.autoExposure {
                ev = meteredEV ?? autoExposureEV(of: source, colourSpace: space, cctfDecoding: p.io.inputCctfDecoding,
                                    method: p.camera.autoExposureMethod)
            }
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
        let input = gpu.upload(rgb: image.pixels, width: image.width, height: image.height)
        func stage(_ i: Int, _ texture: any MTLTexture, _ encoder: Encoder) -> any MTLTexture {
            switch taps[i] {
            case "rgb_in": return sim.encodePreprocess(texture, autoExposureEV: ev, on: encoder)
            case "rgb_pre": return sim.encodeExpose(texture, on: encoder)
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
}

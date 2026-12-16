import Foundation
import Metal
import simd

/// The per-stock presets of Spektrafilm's `data/presets/*.toml` (with Negs' tables for its stocks),
/// as `tools/negs_stocks.py` writes them: a `defaults.<color|bw>.<positive|negative>` table per film
/// class (couplers: plus `cine.<daylight|tungsten>` under colour negatives) and a table per stock.
struct StockPresets: Sendable {
    typealias Table = [String: [Double]]
    private let stocks: [String: Table]
    /// By "<color|bw>.<positive|negative>", and "color.negative.cine.<daylight|tungsten>".
    private let classes: [String: Table]

    static let grain = StockPresets(file: "grain_presets.json")
    static let couplers = StockPresets(file: "coupler_presets.json")

    private init(file: String) {
        let url = resources.appending(component: file)
        var all = try! JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
        let defaults = all.removeValue(forKey: "defaults") as? [String: Any] ?? [:]
        func table(_ value: Any?) -> Table {
            (value as? [String: Any] ?? [:]).compactMapValues { ($0 as? [NSNumber])?.map(\.doubleValue) }
        }
        stocks = all.mapValues(table)
        var classes: [String: Table] = [:]
        func walk(_ object: [String: Any], _ path: String) {
            let leaf = table(object)
            if !leaf.isEmpty { classes[path] = leaf }
            for (key, value) in object { if let child = value as? [String: Any] { walk(child, path.isEmpty ? key : "\(path).\(key)") } }
        }
        walk(defaults, "")
        self.classes = classes
    }

    func stock(_ stock: String) -> Table? { stocks[stock] }

    /// `params_builder`'s class defaults for this film: by channel model and polarity, and for a
    /// colour cine negative the daylight or tungsten table (by its reference illuminant) on top.
    func defaults(for film: Profile) -> Table {
        let path = "\(film.info.channelModel == .blackAndWhite ? "bw" : "color").\(film.info.type == .positive ? "positive" : "negative")"
        var result = classes[path] ?? [:]
        if path == "color.negative", film.info.use == .cine {
            let branch = film.info.referenceIlluminant.uppercased().hasPrefix("T") ? "tungsten" : "daylight"
            result.merge(classes["\(path).cine.\(branch)"] ?? [:]) { $1 }
        }
        return result
    }
}

extension Parameters.Grain {
    /// `_apply_grain_preset`: for a stock with a preset, its class defaults overridden by the preset.
    /// A value set away from the schema default (an override) is kept.
    mutating func applyPreset(_ profile: Profile) {
        guard let preset = StockPresets.grain.stock(profile.info.stock) else { return }
        let values = StockPresets.grain.defaults(for: profile).merging(preset) { $1 }
        let initial = Self()
        func channels(_ values: [Double]) -> [Double] {
            values.count == 1 ? Array(repeating: values[0], count: 3) : values
        }
        if let v = values["rms_granularity"], rmsGranularity == initial.rmsGranularity { rmsGranularity = channels(v) }
        if let v = values["uniformity"], uniformity == initial.uniformity { uniformity = channels(v) }
        if let v = values["density_min"], densityMin == initial.densityMin { densityMin = channels(v) }
        if let v = values["particle_scale_sublayers"], particleScaleSublayers == initial.particleScaleSublayers {
            particleScaleSublayers = v
        }
    }

    /// Solve for the coarsest particle area at the peak of the summed variance
    /// curves, as measured through a circular aperture of diameter 48 micrometres.
    func particleAreas(layers: [[SIMD3<Double>]], maxima: [SIMD3<Double>]) -> SIMD3<Double> {
        let total = maxima.reduce(.zero, +)
        let fog = SIMD3(densityMin)
        let uniform = SIMD3(uniformity)
        var peak = SIMD3<Double>.zero
        for row in layers {
            var variance = SIMD3<Double>.zero
            for i in maxima.indices {
                let share = maxima[i] / pointwiseMax(total, SIMD3(repeating: 1e-12))
                let d = row[i] + share * fog
                let available = maxima[i] + share * fog - uniform * d
                let weight = particleScaleSublayers[i] / pointwiseMax(share, SIMD3(repeating: 1e-12))
                variance += weight * d * available
            }
            peak = pointwiseMax(peak, variance)
        }
        let rms = SIMD3(rmsGranularity) / 1000
        let area = rms * rms * (Double.pi * 24 * 24) / pointwiseMax(peak, SIMD3(repeating: 1e-9))
        // Retain the editor's particle-size control as a multiplier around its original default.
        return area * (particleAreaUm2 / 0.2)
    }
}

extension GPU {
    /// Sharpen absolute densities, then restore the integral of each channel.
    func sharpenGrain(_ density: any MTLTexture, sigma: Double, amount: Double, on encoder: Encoder) {
        guard amount > 0 && sigma > 0 else { return }
        let blur = makeTexture(like: density)
        encodeGaussianBlur(on: encoder, input: density, output: blur, sigma: SIMD3(repeating: sigma))
        let columns = device.makeBuffer(length: (density.width * 2 + 1) * 16, options: .storageModePrivate)!
        var strength = Float(amount)
        var width = UInt32(density.width)
        encode("grain_sharpen", on: encoder, textures: [density, blur],
               grid: MTLSize(width: density.width, height: 1, depth: 1)) {
            $0.setBuffer(columns, offset: 0, index: 0)
            $0.setBytes(&strength, length: 4, index: 1)
        }
        encode("grain_integral", on: encoder, textures: [], grid: MTLSize(width: 1, height: 1, depth: 1)) {
            $0.setBuffer(columns, offset: 0, index: 0)
            $0.setBytes(&width, length: 4, index: 1)
        }
        encode("grain_restore", on: encoder, textures: [density], grid: density.size) {
            $0.setBuffer(columns, offset: 0, index: 0)
        }
    }
}

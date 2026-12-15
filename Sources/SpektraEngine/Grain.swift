import Foundation
import Metal
import simd

extension Parameters.Grain {
    private struct Preset: Decodable {
        let rmsGranularity, uniformity, densityMin, particleScaleSublayers: [Double]
    }

    private static let presets: [String: Preset] = {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let url = resources.appending(component: "grain_presets.json")
        return try! decoder.decode([String: Preset].self, from: Data(contentsOf: url))
    }()

    mutating func applyPreset(_ profile: Profile) {
        guard let preset = Self.presets[profile.info.stock] else { return }
        let initial = Self()
        func channels(_ values: [Double]) -> [Double] {
            values.count == 1 ? Array(repeating: values[0], count: 3) : values
        }
        if rmsGranularity == initial.rmsGranularity { rmsGranularity = channels(preset.rmsGranularity) }
        if uniformity == initial.uniformity { uniformity = channels(preset.uniformity) }
        if densityMin == initial.densityMin { densityMin = channels(preset.densityMin) }
        if particleScaleSublayers == initial.particleScaleSublayers {
            particleScaleSublayers = preset.particleScaleSublayers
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

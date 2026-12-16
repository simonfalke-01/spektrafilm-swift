import Foundation
import Metal
import simd

extension Parameters {
    public struct Workflow: Codable, Sendable, Equatable {
        public var route = "input > film > print > scan"
        var convert: Bool { route.contains("convert-film") }
        var withoutBase: Bool { route.hasSuffix("scan-minus-base") }
        var passthrough: Bool { route == "input" }
        static let routes = ["input", "input > film > scan", "input > film > print > scan",
                             "input > convert-film > print > scan", "input > convert-film > scan",
                             "input > convert-film > scan-minus-base"]
    }

    public struct ConvertFilm: Codable, Sendable, Equatable {
        public var scanIlluminant = "D55"
        public var exposureCompensationEv = 0.0
        public var calibration = "1 0 0  0 1 0  0 0 1"

        var transform: simd_double3x3 {
            let parts = calibration.split { $0.isWhitespace || ",;[]()".contains($0) }
            let v = parts.compactMap { Double($0) }
            guard parts.count == 9, v.count == 9, v.allSatisfy(\.isFinite) else { return matrix_identity_double3x3 }
            return simd_double3x3(columns: (SIMD3(v[0],v[1],v[2]), SIMD3(v[3],v[4],v[5]), SIMD3(v[6],v[7],v[8])))
        }
    }
}

/// Bounded Gauss-Newton inversion of a calibrated transmission scan.
struct FilmConverter: Sendable {
    let dyes, weights: [SIMD3<Double>]
    let maximum, logMid: SIMD3<Double>
    let seed: simd_double3x3
    let deviceTransform: simd_double3x3
    let space: Tables.ColourSpace
    let decode: Bool

    init(_ sim: Simulation) throws {
        let p = sim.parameters.filmRender.convert
        let tables = sim.tables, data = sim.film.data
        let light = try tables.illuminant(p.scanIlluminant)
        let xyz = zip(light, tables.cmfs).reduce(SIMD3<Double>.zero) { $0 + $1.0 * $1.1 }
        let white = SIMD2(xyz.x, xyz.y) / xyz.sum()
        let cs = sim.inputColourSpace
        space = cs
        decode = sim.parameters.io.inputCctfDecoding
        deviceTransform = p.transform * exp2(p.exposureCompensationEv)
        let matrix = simd_double3x3(rows: cs.xyzToRGB) * vonKries(from: white, to: cs.whitepoint,
                                                                 transform: tables.chromaticAdaptation["CAT02"]!)
        let valid = light.indices.filter { data.channelDensity[$0].sum().isFinite && data.baseDensity[$0].isFinite }
        let d = valid.map { data.channelDensity[$0] }
        let w = valid.map { (matrix * tables.cmfs[$0]) * (light[$0] * pow(10, -data.baseDensity[$0]) / xyz.y) }
        dyes = d
        weights = w
        let hi = sim.filmCurves.reduce(.zero, pointwiseMax)
        maximum = hi
        let (rgb, jac) = Self.forward(hi * 0.5, d, w)
        let safe = pointwiseMax(rgb, SIMD3(repeating: 1e-12))
        logMid = SIMD3(log10(safe.x), log10(safe.y), log10(safe.z))
        let g = simd_double3x3(diagonal: -1 / (safe * log(10.0))) * jac
        seed = abs(g.determinant) > 1e-12 ? g.inverse :
            (g.transpose * g + matrix_identity_double3x3 * 1e-10).inverse * g.transpose
    }

    static func forward(_ x: SIMD3<Double>, _ dyes: [SIMD3<Double>], _ weights: [SIMD3<Double>])
    -> (SIMD3<Double>, simd_double3x3) {
        var rgb = SIMD3<Double>.zero
        var jac = simd_double3x3(diagonal: .zero)
        for i in dyes.indices {
            let v = weights[i] * pow(10, -dot(dyes[i], x))
            rgb += v
            for c in 0..<3 { jac[c] -= v * (log(10.0) * dyes[i][c]) }
        }
        return (rgb, jac)
    }

    func invert(_ y: SIMD3<Double>) -> SIMD3<Double> {
        let v = pointwiseMax(y, SIMD3(repeating: 1e-12))
        let start = maximum * 0.5 + seed * (logMid - SIMD3(log10(v.x), log10(v.y), log10(v.z)))
        var x = simd_clamp(start, .zero, maximum)
        for _ in 0..<8 {
            let (f, j) = Self.forward(x, dyes, weights)
            let r = f - y
            if simd_reduce_max(simd_abs(r)) < 1e-6 { break }
            let normal = j.transpose * j + matrix_identity_double3x3 * 1e-7
            x = simd_clamp(x - normal.inverse * (j.transpose * r), .zero, maximum)
        }
        return x
    }

    func cube(gpu: GPU, size: Int) -> DensityLUT {
        var lo = SIMD3<Double>(repeating: .infinity), hi = -lo
        for i in 0..<1728 {
            let pos = SIMD3(Double(i/144), Double(i/12%12), Double(i%12))
            let rgb = Self.forward(maximum * pos / 11, dyes, weights).0
            lo = pointwiseMin(lo, rgb)
            hi = pointwiseMax(hi, rgb)
        }
        let margin = 0.02 * (hi - lo)
        return DensityLUT(gpu: gpu, size: size, low: lo - margin, high: hi + margin,
                          dyes: [], weights: [], inverse: invert)
    }
}

extension Simulation {
    func transformInput(_ input: any MTLTexture, matrix: simd_double3x3, on encoder: Encoder) -> any MTLTexture {
        let result = gpu.makeTexture(width: input.width, height: input.height)
        var m = simd_float3x3(matrix)
        var transfer = parameters.io.inputCctfDecoding ? inputColourSpace.transferIndex : 0
        var gamma = Float(inputColourSpace.gamma ?? 1)
        gpu.encode("transform_input", on: encoder, textures: [input, result], grid: result.size) {
            $0.setBytes(&m, length: 48, index: 0)
            $0.setBytes(&transfer, length: 4, index: 1)
            $0.setBytes(&gamma, length: 4, index: 2)
        }
        return result
    }

    func passthrough(_ input: any MTLTexture, on encoder: Encoder) -> any MTLTexture {
        let out = tables.colourSpaces[parameters.io.outputColorSpace]!
        let cat = vonKries(from: inputColourSpace.whitepoint, to: out.whitepoint,
                           transform: tables.chromaticAdaptation["CAT02"]!)
        let m = simd_double3x3(rows: out.xyzToRGB) * cat * simd_double3x3(rows: inputColourSpace.rgbToXYZ)
        return encodeOutputEncoding(transformInput(input, matrix: m, on: encoder), on: encoder)
    }
}

import Foundation
import simd

/// Calibrate the scan endpoints and preserve middle grey as in ColorReferenceService.
struct ScannerReference {
    var slope = 1.0
    var intercept = 0.0
    var filmGain = 1.0
    var printGain = 1.0

    init(_ p: Parameters, film: Profile, paper: Profile, scanLight: [Double],
         tables: Tables, printRaw: (SIMD3<Double>) -> SIMD3<Double>) {
        let scanner = p.scanner
        let slide = p.io.scanFilm
        let stock = slide ? film : paper
        guard scanner.blackCorrection || scanner.whiteCorrection,
              slide ? stock.info.type == .positive : stock.info.type == .negative else { return }
        let data = stock.data
        let maximum = film.data.densityCurves.reduce(SIMD3<Double>.zero, pointwiseMax)
        func develop(_ density: SIMD3<Double>) -> SIMD3<Double> {
            let raw = printRaw(density)
            var out = SIMD3<Double>.zero
            for c in 0..<3 {
                out[c] = interp(log10(max(raw[c], 0) + 1e-10), data.logExposure, data.densityCurves.map { $0[c] })
            }
            return out
        }
        func luminance(_ density: SIMD3<Double>) -> Double {
            var sum = 0.0, total = 0.0
            for i in scanLight.indices {
                let weight = scanLight[i] * tables.cmfs[i].y
                let d = (density * data.channelDensity[i]).sum() + data.baseDensity[i]
                if d.isFinite { sum += weight * pow(10, -d) }
                total += weight
            }
            return sum / total + 1e-10
        }
        let black = luminance(slide ? maximum : develop(-SIMD3(p.filmRender.grain.densityMin)))
        let white = luminance(slide ? .zero : develop(maximum))
        let srgb = tables.colourSpaces["sRGB"]!
        let low = scanner.blackCorrection ? srgb.decode(scanner.blackLevel) : black
        let high = scanner.whiteCorrection ? srgb.decode(scanner.whiteLevel) : white
        slope = (high - low) / (white - black + 1e-10)
        intercept = low - slope * black
        let base = data.baseDensity.filter { $0.isFinite }
        let mean = base.reduce(0, +) / Double(base.count)
        let sign = slide ? -1.0 : 1.0
        let axis = data.densityCurves.map { sign * $0.sum() / 3 }
        func exposure(_ y: Double) -> Double {
            interp(sign * (-log10(max(y, 1e-10)) - mean), axis, data.logExposure)
        }
        let gain = pow(10, exposure((0.184 - intercept) / slope) - exposure(0.184))
        if slide { filmGain = gain } else { printGain = gain }
    }
}

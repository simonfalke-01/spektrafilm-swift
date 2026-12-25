import Foundation

/// Spectral and colorimetric tables from colour-science and Spektrafilm, sampled on the
/// 380–780 nm / 5 nm grid (`Resources/tables.json`, written by `tools/export_tables.py`).
public struct Tables: Decodable, Sendable {
    public let spektrafilmCommit: String
    public let wavelengths: [Double]
    /// CIE 1931 2° colour matching functions x̄ ȳ z̄.
    public let cmfs: [SIMD3<Double>]
    /// Spektrafilm's `standard_illuminant(label)`: spectra normalised to a mean of 1.
    public let illuminants: [String: [Double]]
    /// Transmittance of the enlarger's analytic C, M, Y dichroic filters at full strength.
    public let dichroicFilters: [SIMD3<Double>]
    public let colourSpaces: [String: ColourSpace]
    /// CIE 1931 2° spectral locus in xy, 380–700 nm at 5 nm, closed (first vertex repeated).
    public let spectralLocus: [SIMD2<Double>]
    /// 3 × 3 cone-response matrices (rows) for von Kries adaptation: CAT02, CAT16, Bradford.
    public let chromaticAdaptation: [String: [SIMD3<Double>]]

    public struct ColourSpace: Decodable, Sendable {
        /// Normalised primary matrix, rows.
        public let rgbToXYZ: [SIMD3<Double>]
        /// Its inverse as colour-science stores it, rows.
        public let xyzToRGB: [SIMD3<Double>]
        /// CIE 1931 xy.
        public let whitepoint: SIMD2<Double>
        /// Transfer function: `sRGB`, `gamma`, `BT.2020`, `ROMM RGB` or `linear`.
        public let cctf: String
        public let gamma: Double?
    }

    /// The illuminant `name`'s spectrum, as `standard_illuminant` makes it: one of ``illuminants``
    /// (colour-science's illuminants and light sources, and TH-KG3, TH-KG3-L, T and K75P;
    /// `tools/export_illuminants.py`), or `BB<kelvin>`, any black body, normalised to a mean of 1.
    /// Any other name is an error rather than a crash, so a profile naming one fails cleanly.
    public func illuminant(_ name: String) throws -> [Double] {
        if let spectrum = illuminants[name] { return spectrum }
        if let spectrum = blackBody(name) { return spectrum }
        throw PipelineError.invalid("Unknown illuminant \(name)")
    }

    public func hasIlluminant(_ name: String) -> Bool { illuminants[name] != nil || blackBody(name) != nil }

    /// `black_body_spectrum`: Planck's law at `BB<kelvin>` (colour-science's second radiation
    /// constant, 0.014388; the first cancels in the normalisation), normalised to a mean of 1.
    private func blackBody(_ name: String) -> [Double]? {
        guard name.hasPrefix("BB"), let kelvin = Double(name.dropFirst(2)), kelvin.isFinite, kelvin > 0 else { return nil }
        let c2 = 0.014388
        let radiance = wavelengths.map { nm -> Double in
            let metres = nm * 1e-9
            return 1 / (pow(metres, 5) * expm1(c2 / (metres * kelvin)))
        }
        let mean = radiance.reduce(0, +) / Double(radiance.count)
        guard mean.isFinite, mean > 0 else { return nil }
        return radiance.map { $0 / mean }
    }

    /// xy chromaticity of an illuminant spectrum under the CMFs (`_illuminant_to_xy`).
    public func chromaticity(of spectrum: [Double]) -> SIMD2<Double> {
        let xyz = zip(spectrum, cmfs).reduce(SIMD3<Double>.zero) { $0 + $1.0 * $1.1 }
        return SIMD2(xyz.x, xyz.y) / xyz.sum()
    }

    // The bundled files never change, and every render's parameters read them: decoded once.
    private static let loaded = Result {
        try JSONDecoder().decode(Tables.self, from: Data(contentsOf: resources.appending(component: "tables.json")))
    }
    private static let neutralPrintFilters = Result {
        try JSONDecoder().decode([String: [String: [String: SIMD3<Double>]]].self,
                                 from: Data(contentsOf: resources.appending(component: "neutral_print_filters.json")))
    }

    public static func load() throws -> Tables { try loaded.get() }

    /// Neutral enlarger filters (Kodak CC values, C M Y) keyed by paper → illuminant → film.
    public static func loadNeutralPrintFilters() throws -> [String: [String: [String: SIMD3<Double>]]] {
        try neutralPrintFilters.get()
    }

    static let reflectanceMethods = ["arctic2026beta04", "jakob2019", "otsu2018", "mallett2019", "gauss-lasers"]

    public static func loadSpectraLUT(method: String = "hanatos2025") throws -> NPYArray {
        let file: String
        if method == "hanatos2025" {
            file = "irradiance_xy_tc.npy"
        } else {
            guard reflectanceMethods.contains(method) else {
                throw PipelineError.invalid("Unknown spectral method: \(method)")
            }
            file = method.replacingOccurrences(of: "-", with: "_") + "_reflectance_xy_tc.npy"
        }
        return try NPYArray(contentsOf: resources.appending(component: file))
    }
}

extension Tables.ColourSpace {
    /// The transfer function's number in the Metal kernels (`decode_channel`, `encode_channel`).
    var transferIndex: UInt32 {
        ["linear": 0, "sRGB": 1, "gamma": 2, "BT.2020": 3, "ROMM RGB": 4, "DaVinci Intermediate": 5, "V-Log": 6][cctf]!
    }

    /// colour-science's `cctf_decoding` for this space: encoded value → linear, in f64.
    public func decode(_ value: Double) -> Double {
        switch cctf {
        case "DaVinci Intermediate":
            return value <= 0.02740668 ? value / 10.44426855 : exp2(value / 0.07329248 - 7) - 0.0075
        case "V-Log":
            return value < 0.181 ? (value - 0.125) / 5.6 : pow(10, (value - 0.598206) / 0.241514) - 0.00873
        case "sRGB":
            return 0.0031308 * 12.92 >= value ? value / 12.92 : spow((value + 0.055) / 1.055, 2.4)
        case "gamma":
            // "Indeterminate" negatives: NaN, as numpy's power gives.
            return pow(value, gamma!)
        case "BT.2020":
            let (alpha, beta) = (1.099, 0.018)
            let threshold = alpha * spow(beta, 0.45) - (alpha - 1)
            return value < threshold ? value / 4.5 : spow((value + (alpha - 1)) / alpha, 1 / 0.45)
        case "ROMM RGB":
            let threshold = 16 * pow(16, 1.8 / (1 - 1.8))
            return value < threshold ? value / 16 : spow(value, 1.8)
        default:
            return value
        }
    }
}

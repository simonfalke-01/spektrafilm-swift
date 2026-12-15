import simd

/// Spektrafilm's `RuntimePhotoParams` after `digest_params`, field for field. Property names are
/// the Python names in camelCase, so the JSON the golden data records decodes directly
/// (`JSONDecoder.KeyDecodingStrategy.convertFromSnakeCase`). Grows as stages are ported.
public struct Parameters: Codable, Sendable, Equatable {
    public var workflow = Workflow()
    public var camera = Camera()
    public var filmRender = FilmRender()
    public var enlarger = Enlarger()
    public var printRender = PrintRender()
    public var scanner = Scanner()
    public var io = IO()
    public var settings = Settings()
    public var debug = Debug()
    public var taps = Taps()

    public struct Debug: Codable, Sendable, Equatable {
        public var deactivateSpatialEffects = false
        public var deactivateStochasticEffects = false
        public var printTimings = false
        public var lutMode = false
    }
    public struct Taps: Codable, Sendable, Equatable {
        public var inject: String?
        public var collect: String?
    }

    public init() {}

    /// Scanner optics and reference levels.
    public struct Scanner: Codable, Sendable, Equatable {
        public var whiteCorrection = false
        public var blackCorrection = false
        public var whiteLevel = 0.98
        public var blackLevel = 0.01
        /// Gaussian σ of the scanner lens, in pixels.
        public var lensBlur = 0.0
        /// σ in pixels, amount; either 0 is off.
        public var unsharpMask = [0.7, 0.7]
    }

    public struct Camera: Codable, Sendable, Equatable {
        public var exposureCompensationEv = 0.0
        public var autoExposure = true
        public var autoExposureMethod = "center_weighted"
        public var colorFilter = "none"
        public var filterUv = [0.0, 410, 8]
        public var filterIr = [0.0, 675, 15]
        public var lensBlurUm = 0.0
        public var filmFormatMm = 35.0
        public var diffusionFilter = DiffusionFilter()
    }

    /// Spektrafilm's `DiffusionFilterParams`: a diffusion filter on the lens (Pro-Mist and the
    /// like), with independent core, halo and bloom controls.
    public struct DiffusionFilter: Codable, Sendable, Hashable {
        public var active = false
        public var filterFamily = Family.blackProMist
        /// Commercial filter stops: 1/8, 1/4, 1/2, 1, 2, interpolated between.
        public var strength = 0.5
        /// Multiplier on the glow's widths.
        public var spatialScale = 1.0
        /// Added to the family's halo warmth: above 0 the halo's outer rim is warmer and its inner
        /// part cooler, below 0 the reverse.
        public var haloWarmth = 0.0
        public var coreIntensity = 1.0
        public var coreSize = 1.0
        public var haloIntensity = 1.0
        public var haloSize = 1.0
        public var bloomIntensity = 1.0
        public var bloomSize = 1.0

        public enum Family: String, Codable, Sendable, CaseIterable {
            case glimmerglass
            case blackProMist = "black_pro_mist"
            case proMist = "pro_mist"
            case cinebloom
        }
    }

    public struct IO: Codable, Sendable, Equatable {
        /// A key of ``Tables/colourSpaces``.
        public var inputColorSpace = "ProPhoto RGB"
        public var inputCctfDecoding = false
        public var inputGamutCompress = InputGamutCompressSpec()
        /// A key of ``Tables/colourSpaces``.
        public var outputColorSpace = "sRGB"
        public var outputCctfEncoding = true
        public var outputGamutCompress = OutputGamutCompressSpec()
        /// Scan the developed film itself (slides, or viewing the negative) instead of a print.
        public var scanFilm = false
        public var crop = false
        public var cropCenter = [0.5, 0.5]
        public var cropSize = [0.1, 0.1]
        public var upscaleFactor = 1.0
    }

    /// Spektrafilm's `InputGamutCompressSpec`.
    public struct InputGamutCompressSpec: Codable, Sendable, Hashable {
        public var active = true
        public var algorithm = "xy"
        public var boundary = "inscribed_hull"
        public var hullDetail = 5.0

        private enum CodingKeys: String, CodingKey { case active, algorithm, boundary, hullDetail, knee }

        public init() {}

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            active = try c.decode(Bool.self, forKey: .active)
            algorithm = try c.decode(String.self, forKey: .algorithm)
            knee = try c.decode([Double].self, forKey: .knee)
            // Older saved edits used the unsmoothed locus.
            boundary = try c.decodeIfPresent(String.self, forKey: .boundary) ?? "locus"
            hullDetail = try c.decodeIfPresent(Double.self, forKey: .hullDetail) ?? 5
        }
        /// Reinhard knee (threshold, limit, power).
        public var knee = [0.815, 1.0, 1.2]
    }

    /// Spektrafilm's `OutputGamutCompressSpec`.
    public struct OutputGamutCompressSpec: Codable, Sendable, Hashable {
        public var algorithm = "oklch"
        /// Reinhard knee on chroma / C_max (threshold, limit, power).
        public var knee = [0.95, 1.0, 1.6]
        /// One-sided Reinhard knee on lightness / the white's lightness, or `nil` for none.
        public var lightnessCompression: [Double]? = [0.95, 1.0, 1.6]
    }
}

extension Parameters {
    public struct Settings: Codable, Sendable, Equatable {
        public var applyHanatos2025AdaptationWindow = true
        public var applyHanatos2025AdaptationSurface = false
        public var spectralGaussianBlur = 0.0
        public var rgbToRawMethod = "hanatos2025"
        public var previewMode = false
        public var previewMaxSize = 640
        public var useEnlargerLut = false
        public var useScannerLut = false
        public var useConvertLut = false
        public var convertLutResolution = 33
        public var lutResolution = 17
        public var useFastStats = true
        public var neutralPrintFiltersFromDatabase = true
    }

    /// `digest_params` with `settings.preview_mode`: the preview leaves out the blurs and grain
    /// (scatter and halation stay).
    public mutating func applyPreviewMode() {
        settings.previewMode = true
        enlarger.lensBlur = 0
        filmRender.dirCouplers.diffusionSizeUm = 0
        filmRender.grain.active = false
        filmRender.grain.particleAreaUm2 = 0
        filmRender.grain.blur = 0
        printRender.glare.blur = 0
        camera.lensBlurUm = 0
        scanner.lensBlur = 0
        scanner.unsharpMask = [0, 0]
    }

    /// What a LUT can hold: `digest_params` with `debug.deactivate_spatial_effects` and
    /// `deactivate_stochastic_effects`, and no highlight boost (it scales by the image's maximum),
    /// as `debug.lut_mode` has it, nor burn (its mask depends on the pixels around). Unlike
    /// lut_mode it keeps the exposure and print settings, which the LUT carries.
    public mutating func applyPerPixelMode() {
        filmRender.halation.active = false
        filmRender.halation.boostEv = 0
        filmRender.dirCouplers.diffusionSizeUm = 0
        filmRender.grain.active = false
        printRender.glare.active = false
        camera.lensBlurUm = 0
        camera.diffusionFilter.active = false
        enlarger.lensBlur = 0
        enlarger.diffusionFilter.active = false
        enlarger.burn = nil
        scanner.lensBlur = 0
        scanner.unsharpMask = [0, 0]
    }

    public struct PrintRender: Codable, Sendable, Equatable {
        public var base = BaseDensity()
        /// As ``FilmRender/developmentTime``, for a black-and-white print film.
        public var developmentTime: Double?
        public var chemistry = PrintCurvesMorph()
        public var densityCurvesMorph: PrintCurvesMorph {
            get { chemistry }
            set { chemistry = newValue }
        }
        public var glare = Glare()
    }

    /// Spektrafilm's `GlareParams`: flare in the print viewing, as a random field of the viewing
    /// illuminant added to the scanned XYZ.
    public struct Glare: Codable, Sendable, Equatable {
        public var active = true
        /// Mean, in percent of the illuminant.
        public var percent = 0.03
        /// Standard deviation relative to the mean.
        public var roughness = 0.7
        /// Gaussian σ of the field, in pixels.
        public var blur = 0.5
    }

    /// Spektrafilm's `PrintCurvesMorphParams`: coupled-gamma reshaping of the paper's fitted
    /// sub-layer curves (fast = lowest-threshold layer) plus developer exhaustion. Off by default.
    public struct PrintCurvesMorph: Codable, Sendable, Equatable {
        public var developmentTime: Double?
        public var active = true
        public var gammaFactor = 1.0
        public var gammaFactorFast = 1.0
        public var gammaFactorSlow = 1.0
        public var gammaFactorRed = 1.0
        public var gammaFactorGreen = 1.0
        public var gammaFactorBlue = 1.0
        /// 0…1: blends every sub-layer toward a Gumbel-max CDF.
        public var developerExhaustion = 0.0
    }

    /// Spektrafilm's `EnlargerParams`. Filter values are Kodak CC units (100 = density 1.0).
    public struct Enlarger: Codable, Sendable, Equatable {
        /// A key of ``Tables/illuminants``.
        public var illuminant = "TH-KG3"
        public var printExposure = 1.0
        public var printExposureCompensation = true
        public var normalizePrintExposure = true
        public var yFilterShift = 0.0
        public var mFilterShift = 0.0
        public var yFilterNeutral = 55.0
        public var mFilterNeutral = 65.0
        public var cFilterNeutral = 0.0
        public var lensBlur = 0.0
        public var diffusionFilter = DiffusionFilter()
        public var preflashExposure = 0.0
        public var preflashYFilterShift = 0.0
        public var preflashMFilterShift = 0.0
        /// Not Spektrafilm's, which has no burn: `nil` there and in the golden data, as when off.
        public var burn: Burn?

        /// The filters the print is exposed through: neutral plus the user's shifts.
        var printFilters: SIMD3<Double> {
            SIMD3(cFilterNeutral, mFilterNeutral + mFilterShift, yFilterNeutral + yFilterShift)
        }

        /// The filters for the preflash exposure.
        var preflashFilters: SIMD3<Double> {
            SIMD3(cFilterNeutral, mFilterNeutral + preflashMFilterShift, yFilterNeutral + preflashYFilterShift)
        }
    }

    /// A darkroom printer's burn, for a sky or anything else bright: `stops` of extra print
    /// exposure where the film's exposure is over `threshold` stops above mid-grey, through a mask
    /// that follows the photo's edges (``Simulation/encodeBurnMask(_:on:)``).
    public struct Burn: Codable, Sendable, Equatable {
        public var stops: Double
        public var threshold: Double
    }

    /// `apply_database_neutral_print_filters`: the C, M, Y filters that print a grey neutral for
    /// this film, paper and enlarger lamp. Unknown combinations keep the current values.
    public mutating func applyNeutralPrintFilters(film: Profile, print: Profile,
                                                  database: [String: [String: [String: SIMD3<Double>]]]) {
        guard settings.neutralPrintFiltersFromDatabase,
              let filters = database[print.info.stock]?[enlarger.illuminant]?[film.info.stock]
        else { return }
        enlarger.cFilterNeutral = filters.x
        enlarger.mFilterNeutral = filters.y
        enlarger.yFilterNeutral = filters.z
    }
}

extension Parameters {
    public struct FilmRender: Codable, Sendable, Equatable {
        public var convert = ConvertFilm()
        public var base = BaseDensity()
        /// The minutes a black-and-white film is developed for (`chemistry.development_time`, of
        /// Spektrafilm's `dev`): the nearest its profile was measured at, or without a time its
        /// standard one (``Profile/developed(minutes:)``). A colour film is developed one way.
        public var developmentTime: Double?
        /// Scales the film's contrast: the exposure axis of its density curves is divided by it.
        public var chemistry = PrintCurvesMorph()
        public var densityCurveGamma = 1.0
        public var halation = Halation()
        public var dirCouplers = DirCouplers()
        public var grain = Grain()
        public var glare = Glare()
    }

    /// Spektrafilm's `GrainParams`.
    public struct Grain: Codable, Sendable, Equatable {
        public var sublayersActive = true
        public var nSubLayers = 1
        public var active = true
        /// Area of one silver halide particle in µm², before the scales.
        public var particleAreaUm2 = 0.2
        /// Particle area scale per channel (C, M, Y layers) and per sub-layer (fast to slow).
        public var particleScale = [1.6, 1.6, 3.2]
        public var rmsGranularity = [6.0, 8.0, 10.0]
        public var particleScaleSublayers = [1.0, 0.5, 0.25]
        public var particleScaleLayers: [Double] {
            get { particleScaleSublayers }
            set { particleScaleSublayers = newValue }
        }
        public var multUsmSigma = 0.7
        public var multUsmAmount = 1.5
        /// Density of fog, per channel.
        public var densityMin = [0.03, 0.03, 0.03]
        /// How evenly particles are spread, per channel: 1 is a perfect grid.
        public var uniformity = [0.97, 0.97, 0.97]
        /// Final Gaussian σ in pixels.
        public var blur = 0.89
        public var blurDyeCloudsUm = 2.0
        /// Clumping: blur in µm, lognormal spread in nm.
        public var microStructure = [0.2, 30]
    }

    /// Spektrafilm's `DirCouplersParams`: development inhibitor release, within a layer
    /// (contrast, local sharpening) and between layers (saturation).
    public struct DirCouplers: Codable, Sendable, Equatable {
        public var active = true
        public var amount = 1.0
        public var inhibitionSamelayer = 1.0
        public var inhibitionInterlayer = 1.0
        public var gammaSamelayerRgb = [0.341, 0.324, 0.273]
        public var gammaInterlayerRToGb = [0.355, 0.305]
        public var gammaInterlayerGToRb = [0.154, 0.358]
        public var gammaInterlayerBToRg = [0.171, 0.225]
        public var diffusionSizeUm = 20.0
        /// Exponential tail of the inhibitor diffusion.
        public var diffusionTailUm = 200.0
        public var diffusionTailWeight = 0.03
        public var langmuirDonorKRgb = [1.0, 1.0, 1.0]
        public var langmuirReceiverKRgb = [1.0, 1.0, 1.0]

        /// `compute_dir_couplers_matrix` × amount: row = donor layer, column = receiving layer.
        var matrix: simd_double3x3 { amount * unitMatrix }

        var unitMatrix: simd_double3x3 {
            let r = gammaInterlayerRToGb, g = gammaInterlayerGToRb, b = gammaInterlayerBToRg
            let same = gammaSamelayerRgb.map { $0 * inhibitionSamelayer }
            let i = inhibitionInterlayer
            return simd_double3x3(rows: [
                SIMD3(same[0], r[0] * i, r[1] * i),
                SIMD3(g[0] * i, same[1], g[1] * i),
                SIMD3(b[0] * i, b[1] * i, same[2]),
            ])
        }
    }

    /// Spektrafilm's `HalationParams`: highlight boost, in-emulsion scatter and back-reflection
    /// halation. Per-channel values are R, G, B.
    public struct Halation: Codable, Sendable, Equatable {
        public var active = true
        public var scatterAmount = 1.0
        public var scatterSpatialScale = 1.0
        public var halationAmount = 1.0
        public var halationSpatialScale = 1.0
        public var scatterCoreUm = [2.2, 2.0, 1.6]
        public var scatterTailUm = [9.3, 9.7, 9.1]
        public var scatterTailWeight = [0.78, 0.65, 0.67]
        public var boostEv = 0.0
        public var boostRange = 0.3
        public var protectEv = 4.0
        public var halationStrength = [0.05, 0.015, 0.0]
        public var halationFirstSigmaUm = [65.0, 65.0, 65.0]
        public var halationNBounces = 3
        public var halationBounceDecay = 0.5
        public var halationRenormalize = true
    }

    /// The film-dependent settings `digest_params` applies (`_apply_film_specifics`): DIR coupler
    /// strengths for positive and negative films and two slide stocks, and the halation preset
    /// keyed by the profile's use and antihalation layer. Then, for a black-and-white film, the
    /// first layer's values in every channel.
    public mutating func applyFilmSpecifics(_ film: Profile) {
        func setCouplers(_ same: [Double], _ r: [Double], _ g: [Double], _ b: [Double]) {
            filmRender.dirCouplers.gammaSamelayerRgb = same
            filmRender.dirCouplers.gammaInterlayerRToGb = r
            filmRender.dirCouplers.gammaInterlayerGToRb = g
            filmRender.dirCouplers.gammaInterlayerBToRg = b
        }
        filmRender.grain.applyPreset(film)
        applyHalationPreset(film)
        switch film.info.stock {
        // The Negs infrared slides have steep reversal curves. Experimental's
        // generic slide preset folds their corrected exposure axes at mid-grey.
        case "fotufilm_infrared_color", "kodak_aerochrome_1443":
            setCouplers([0.12, 0.08, 0.06], [0.12, 0.06], [0.08, 0.06], [0.06, 0.06])
        case "fujifilm_velvia_100": setCouplers([0.2398, 0.0662, 0.144], [0.0707, 0.2367], [0.0119, 0.038], [0.0111, 0.1413])
        case "kodak_ektachrome_100": setCouplers([0.2291, 0.1029, 0.2651], [0.1449, 0.156], [0.0496, 0.0874], [0.0571, 0.2462])
        case "kodak_kodachrome_64": setCouplers([0.2942, 0.0841, 0.2492], [0.1699, 0.2188], [0.0625, 0.0692], [0.1153, 0.2359])
        case "fujifilm_provia_100f": setCouplers([0.2786, 0.1257, 0.348], [0.1448, 0.2003], [0.0516, 0.125], [0.0518, 0.3089])
        default:
            if film.info.type == .positive {
                setCouplers([0.2291, 0.1029, 0.2651], [0.1449, 0.156], [0.0496, 0.0874], [0.0571, 0.2462])
            } else if film.info.use == .cine && film.info.channelModel == .colour {
                if film.info.referenceIlluminant.uppercased().hasPrefix("T") {
                    setCouplers([0.4601, 0.4433, 0.4414], [0.4313, 0.3157], [0.3145, 0.389], [0.2423, 0.2506])
                } else {
                    setCouplers([0.5456, 0.5434, 0.3766], [0.4263, 0.2781], [0.2051, 0.5015], [0.295, 0.2449])
                }
            } else {
                setCouplers([0.5159, 0.5934, 0.2829], [0.4032, 0.2488], [0.2227, 0.434], [0.1829, 0.1799])
            }
        }
        if film.info.channelModel == .blackAndWhite {
            // One layer, read into three channels (``Profile``): it takes the first of each
            // per-channel setting (`match_channels`) and inhibits only itself
            // (`compute_dir_couplers_matrix` with one channel). Without this, each copy would be
            // inhibited by the other two as well.
            func first(_ values: [Double]) -> [Double] { [Double](repeating: values[0], count: values.count) }
            setCouplers(first(filmRender.dirCouplers.gammaSamelayerRgb), [0, 0], [0, 0], [0, 0])
            filmRender.halation.scatterCoreUm = first(filmRender.halation.scatterCoreUm)
            filmRender.halation.scatterTailUm = first(filmRender.halation.scatterTailUm)
            filmRender.halation.scatterTailWeight = first(filmRender.halation.scatterTailWeight)
            filmRender.halation.halationStrength = first(filmRender.halation.halationStrength)
            filmRender.halation.halationFirstSigmaUm = first(filmRender.halation.halationFirstSigmaUm)
        }
    }

    private mutating func applyHalationPreset(_ film: Profile) {
        guard film.info.support == .film else { return }
        // sigma_h from the base (still: triacetate, cine: PET); strength from the antihalation layer.
        let sigma = film.info.use == .still ? 65.0 : 50.0
        let strength: [Double] = switch film.info.antihalation {
        case .strong: [0.015, 0.005, 0.0]
        case .weak: [0.08, 0.02, 0.0]
        case .no: [0.30, 0.10, 0.015]
        }
        filmRender.halation.halationFirstSigmaUm = [sigma, sigma, sigma]
        filmRender.halation.halationStrength = strength
    }
}

extension SIMD3 where Scalar == Double {
    /// A per-channel parameter as Python stores it, a 3-element list.
    init(_ values: [Double]) { self.init(values[0], values[1], values[2]) }
}

extension Parameters {
    public struct BaseDensity: Codable, Sendable, Equatable {
        public var active = true
        public var scale = 1.0
        public var cyan = 1.0
        public var magenta = 1.0
        public var yellow = 1.0
        public var tilt = 0.0
    }
}

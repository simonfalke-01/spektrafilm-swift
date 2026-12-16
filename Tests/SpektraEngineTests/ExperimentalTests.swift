import Testing
@testable import SpektraEngine

@Test(.tags(.logic), arguments: Tables.reflectanceMethods)
func reflectanceMatchesExperimental(method: String) throws {
    let film = try Profile.load("kodak_portra_400")
    let tables = try Tables.load()
    var p = Parameters()
    p.settings.rgbToRawMethod = method
    let spectra = try Tables.loadSpectraLUT(method: method)
    let lut = try filmingTCLUT(film: film, parameters: p, tables: tables, spectra: spectra)
    let reference = try #require(spectralProbes[method])
    let errors = zip(spectralCells, reference).map { cell, expected in
        let raw = lut[cell.0 * spectra.shape[0] + cell.1]
        return (0..<3).map { abs(raw[$0] - expected[$0]) }.max()!
    }
    expectParity(errors.max()!, below: 1e-5, "raw LUT max abs", case: method)
}

@Test(.tags(.logic), arguments: developmentProbes.keys.sorted())
func developMatchesExperimental(stock: String) throws {
    let pipeline = try FilmPipeline(film: stock)
    var p = Parameters()
    p.filmRender.developmentTime = 8
    p.filmRender.dirCouplers.amount = 0.8
    p.debug.deactivateSpatialEffects = true
    p.debug.deactivateStochasticEffects = true
    let bw = pipeline.film.info.channelModel == .blackAndWhite
    let pixels = bw ? developmentInput.indices.map { developmentInput[$0 / 3 * 3] } : developmentInput
    let input = RGBImage(width: 3, height: 1, pixels: pixels)
    let output = try pipeline.process(input, parameters: p, inject: "log_e_film", collect: "cmy_film")
    let expected = try #require(developmentProbes[stock])
    let errors = output.pixels.indices.map { abs(output.pixels[$0] - expected[bw ? $0 / 3 : $0]) }
    expectParity(Double(errors.max()!), below: 1e-5, "density max abs", case: stock)
}

@Test(.tags(.logic)) func baseDensityMatchesExperimental() throws {
    let wavelengths = try Tables.load().wavelengths
    var p = Parameters.BaseDensity()
    p.scale = 1.1
    p.cyan = 0.7
    p.yellow = 1.25
    p.tilt = 0.15
    for (stock, expected) in [("kodak_portra_400", filmBaseProbe), ("kodak_portra_endura", printBaseProbe)] {
        let tuned = try Profile.load(stock).tuningBase(p, wavelengths: wavelengths)
        let errors = zip([12, 21, 38, 49, 59], expected).map { abs(tuned.data.baseDensity[$0] - $1) }
        expectParity(errors.max()!, below: 1e-10, "base max abs", case: stock)
    }
}

@Test(.tags(.logic)) func spectralMeterAndCache() throws {
    let pipeline = try FilmPipeline()
    let image = RGBImage(width: 8, height: 8, pixels: .init(repeating: 0.184, count: 192))
    let patch = #"{"settings":{"rgb_to_raw_method":"arctic2026beta04"},"camera":{"color_filter":"hoya_y2"},"film_render":{"dir_couplers":{"langmuir_donor_k_rgb":[1,2,3]}}}"#
    var p = try Parameters.overrides(.init(patch.utf8))
    #expect(p.filmRender.dirCouplers.langmuirDonorKRgb == [1, 2, 3])
    p.debug.deactivateSpatialEffects = true
    p.debug.deactivateStochasticEffects = true
    let raw = try pipeline.process(image, parameters: p, collect: "log_e_film")
    #expect(raw.pixels.allSatisfy { abs($0) < 0.001 })
    let patchImage = RGBImage(width: 1, height: 1, pixels: [0.3, 0.2, 0.05])
    p.camera.autoExposure = false
    let filtered = try pipeline.process(patchImage, parameters: p, collect: "log_e_film")
    p.camera.colorFilter = "none"
    let clear = try pipeline.process(patchImage, parameters: p, collect: "log_e_film")
    #expect(filtered.pixels != clear.pixels)
    p.settings.rgbToRawMethod = "otsu2018"
    let alternate = try pipeline.process(patchImage, parameters: p, collect: "log_e_film")
    #expect(alternate.pixels != clear.pixels)
}

@Test(.tags(.logic), arguments: ["input", "convert", "minus", "scan", "film", "mono", "print", "chemistry", "meter", "arctic", "vlog", "dwg", "lut"])
func workflowMatchesExperimental(name: String) throws {
    let mono = name == "mono"
    let pipeline = try FilmPipeline(film: mono ? "kodak_doublex" : "kodak_portra_400",
                                    paper: mono ? "kodak_2302" : "kodak_portra_endura")
    let input = RGBImage(width: 4, height: 1, pixels: workflowInput)
    var p = Parameters()
    p.workflow.route = ["input": "input", "convert": "input > convert-film > print > scan",
                        "minus": "input > convert-film > scan-minus-base", "scan": "input > convert-film > scan",
                        "film": "input > film > scan"][name] ?? p.workflow.route
    p.debug.deactivateSpatialEffects = true
    p.debug.deactivateStochasticEffects = true
    p.camera.autoExposure = false
    p.camera.autoExposure = name == "meter"
    if name == "arctic" {
        p.settings.rgbToRawMethod = "arctic2026beta04"
        p.camera.colorFilter = "hoya_y2"
    }
    if name == "vlog" || name == "dwg" {
        p.io.inputColorSpace = name == "vlog" ? "V-Gamut" : "DaVinci Wide Gamut"
        p.io.inputCctfDecoding = true
    }
    if name == "lut" {
        p.workflow.route = "input > convert-film > scan"
        p.settings.useConvertLut = true
        p.settings.convertLutResolution = 17
    }
    if name == "chemistry" {
        p.filmRender.chemistry.gammaFactorFast = 1.15
        p.filmRender.chemistry.developerExhaustion = 0.35
    }
    _ = try #require(workflowProbes[name + "/rgb_out"])
    for tap in ["log_e_film", "cmy_film", "log_e_print", "cmy_print", "rgb_out"] {
        guard let reference = workflowProbes[name + "/" + tap] else { continue }
        let output = try pipeline.process(input, parameters: p, collect: tap)
        let error = zip(output.pixels, reference).map { abs($0 - $1) }.max()!
        #expect(error < 0.0001)
    }
}

@Test(.tags(.logic)) func grainStatisticsMatchExperimental() throws {
    let gpu = try GPU(), tables = try Tables.load(), paper = try Profile.load("kodak_portra_endura")
    let input = gpu.upload(rgb: .init(repeating: 0.6, count: 256 * 256 * 3), width: 256, height: 256)
    for (name, reference) in [("kodak_portra_400", negativeGrain), ("fujifilm_velvia_100", reversalGrain),
                              ("kodak_doublex", silverGrain)] {
        let film = try Profile.load(name)
        var p = Parameters()
        try p.digest(film: film, paper: paper)
        let sim = try Simulation(parameters: p, film: film, print: paper, gpu: gpu, tables: tables,
                                 intermediateFormat: .rgba32Float)
        let pixels = gpu.download(try gpu.run { sim.encodeGrain(input, pixelSizeUm: 5, on: $0) })
        for c in reference.indices {
            let values = stride(from: c, to: pixels.count, by: 3).map { Double(pixels[$0]) }
            let mean = values.reduce(0, +) / Double(values.count)
            let variance = values.reduce(0.0) { $0 + ($1 - mean) * ($1 - mean) } / Double(values.count)
            #expect(abs(mean - 0.6) < 0.002)
            let error = abs(variance.squareRoot() / reference[c] - 1)
            #expect(error < 0.04, "\(name) channel \(c)")
        }
    }
}

/// `apply_database_neutral_print_filters`: a combination missing from the database prints with C0 M50 Y50.
@Test(.tags(.logic)) func missingNeutralFiltersFallBack() throws {
    var p = Parameters()
    p.enlarger.cFilterNeutral = 10
    p.applyNeutralPrintFilters(film: try Profile.load("kodak_portra_400"), print: try Profile.load("kodak_portra_endura"),
                               database: [:])
    #expect([p.enlarger.cFilterNeutral, p.enlarger.mFilterNeutral, p.enlarger.yFilterNeutral] == [0, 50, 50])
}

/// `standard_illuminant`: any `BB<kelvin>` (values from experimental 28bf883) and colour-science's named sources.
@Test(.tags(.logic)) func anyIlluminant() throws {
    let tables = try Tables.load()
    let bb = try tables.illuminant("BB5000.5")
    for (i, value) in [(0, 0.6704563684362316), (40, 1.10896461819248), (80, 0.9161326790836821)] {
        #expect(abs(bb[i] - value) < 1e-9)
    }
    let bb3101 = try tables.illuminant("BB3101")
    #expect(abs(bb3101[40] - 1.0259826866123654) < 1e-9)
    #expect(tables.hasIlluminant("FL2") && tables.hasIlluminant("LED-B1") && tables.hasIlluminant("Kinoton 75P"))
    #expect(throws: PipelineError.self) { try tables.illuminant("BBx") }
    var p = Parameters()
    p.enlarger.illuminant = "BB3200"
    #expect(throws: Never.self) { try p.validate(tables) }
}

/// Negs' presets: a stock's table over its class defaults (`_apply_grain_preset`, `_apply_couplers_preset`).
@Test(.tags(.logic)) func negsPresets() throws {
    var p = Parameters()
    p.applyFilmSpecifics(try Profile.load("fujifilm_superia_200"))
    #expect(p.filmRender.dirCouplers.gammaSamelayerRgb == [0.4632, 0.5328, 0.2540])
    #expect(p.filmRender.dirCouplers.gammaInterlayerBToRg == [0.1642, 0.1615])
    p = Parameters()
    p.applyFilmSpecifics(try Profile.load("cinestill_800t"))
    #expect(p.filmRender.grain.rmsGranularity == [9, 13, 30])
    #expect(p.filmRender.grain.uniformity == [0.93, 0.97, 0.99])
    #expect(p.filmRender.grain.densityMin == [0.03, 0.03, 0.03])
    #expect(p.filmRender.grain.particleScaleSublayers == [1.0, 0.3, 0.25])
    p = Parameters()
    p.applyFilmSpecifics(try Profile.load("fujifilm_velvia_50"))
    #expect(p.filmRender.grain.rmsGranularity == [9, 9, 9])
    #expect(p.filmRender.grain.particleScaleSublayers == [1.0, 0.4, 0.25])
    #expect(p.filmRender.dirCouplers.gammaSamelayerRgb == [0.1596, 0.0717, 0.1846])
}

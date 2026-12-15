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

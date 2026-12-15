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

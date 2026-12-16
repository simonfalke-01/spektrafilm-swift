import Metal
import Testing
@testable import SpektraEngine

/// The experimental Python runs from tools/golden.py. Each stage receives the preceding
/// reference tap, and a separate test covers their composition. The alternate development
/// requests 8 and 2.5 minutes for the film and paper, whose nearest times are 9 and 2.
private let blackAndWhiteCases = [
    "chart-kodak_doublex-kodak_2302", "chart-kodak_doublex-kodak_2302-developed_8_2.5",
    "chart-kodak_doublex-kodak_portra_endura", "chart-kodak_doublex-scan", "chart-kodak_trix-scan",
    "chart-kodak_portra_400-kodak_2302", "photo-kodak_doublex-kodak_2302",
]
private let printedCases = blackAndWhiteCases.filter { !$0.hasSuffix("scan") }

/// One tap of a case as the engine holds it: a one-layer stock's single channel in all three
/// (``Profile``).
private func tap(_ caseName: String, _ name: String) throws -> RGBImage {
    let array = try golden(caseName, name)
    return RGBImage(width: array.shape[1], height: array.shape[0],
                    pixels: array.shape[2] == 1 ? array.values.flatMap { [$0, $0, $0] } : array.values)
}

/// A stage's output for `input`, the tap before it.
private func run(_ caseName: String, from input: String,
                 _ stage: (Simulation, Double, any MTLTexture, Encoder) -> any MTLTexture) throws -> [Float] {
    let oracle = try GoldenCase(caseName)
    let gpu = try GPU()
    let simulation = try Simulation(parameters: oracle.params, film: Profile.load(oracle.film),
                                    print: oracle.printProfile(), gpu: gpu, tables: Tables.load(),
                                    intermediateFormat: .rgba32Float)
    let reference = try tap(caseName, input)
    let texture = gpu.upload(rgb: reference.pixels, width: reference.width, height: reference.height)
    return gpu.download(try gpu.run { stage(simulation, oracle.autoexposureEv, texture, $0) })
}

@Test(.tags(.parity), arguments: blackAndWhiteCases.filter { $0.hasPrefix("chart") })
func blackAndWhiteFilmingLUTMatchesExperimental(caseName: String) throws {
    let oracle = try GoldenCase(caseName)
    let lut = try filmingTCLUT(film: Profile.load(oracle.film), parameters: oracle.params, tables: Tables.load(),
                           spectra: try Tables.loadSpectraLUT())
    let difference = Difference(lut.flatMap { [$0.x, $0.y, $0.z] }, try tap(caseName, "tc_lut").pixels, floor: 1e-3)
    expectParity(difference.maxRelative, below: 1e-6, "compressed tc LUT max rel", case: caseName)
}

@Test(.tags(.parity), arguments: blackAndWhiteCases)
func blackAndWhiteExposeMatchesExperimental(caseName: String) throws {
    let result = try run(caseName, from: "rgb_pre") { $0.encodeExpose($2, autoExposureEV: $1, on: $3) }
    let difference = Difference(result, try tap(caseName, "log_e_film").pixels, floor: 1)
    expectParity(difference.maxAbsolute, below: 2e-5, "log_e_film max abs", case: caseName)
}

@Test(.tags(.parity), arguments: blackAndWhiteCases)
func blackAndWhiteDevelopMatchesExperimental(caseName: String) throws {
    let result = try run(caseName, from: "log_e_film") { simulation, _, input, encoder in
        simulation.encodeDevelop(input, on: encoder)
    }
    let difference = Difference(result, try tap(caseName, "cmy_film").pixels, floor: 1)
    expectParity(difference.maxAbsolute, below: hasPhotoEffects(caseName) ? 5e-2 : 4e-6, "cmy_film max abs", case: caseName)
}

@Test(.tags(.parity), arguments: printedCases)
func blackAndWhitePrintExposeMatchesExperimental(caseName: String) throws {
    let result = try run(caseName, from: "cmy_film") { simulation, _, input, encoder in
        simulation.encodePrintExpose(input, on: encoder)
    }
    let difference = Difference(result, try tap(caseName, "log_e_print").pixels, floor: 1)
    expectParity(difference.maxAbsolute, below: 2e-6, "log_e_print max abs", case: caseName)
}

@Test(.tags(.parity), arguments: printedCases)
func blackAndWhitePrintDevelopMatchesExperimental(caseName: String) throws {
    let result = try run(caseName, from: "log_e_print") { simulation, _, input, encoder in
        simulation.encodePrintDevelop(input, on: encoder)
    }
    let difference = Difference(result, try tap(caseName, "cmy_print").pixels, floor: 1)
    expectParity(difference.maxAbsolute, below: 2e-6, "cmy_print max abs", case: caseName)
}

/// The whole chain, using Swift's raw meter and FilmPipeline's normal entry point.
@Test(.tags(.parity), arguments: blackAndWhiteCases)
func blackAndWhiteChainMatchesExperimental(caseName: String) throws {
    let oracle = try GoldenCase(caseName)
    let pipeline = try FilmPipeline(film: oracle.film, paper: oracle.print ?? "kodak_portra_endura")
    let input = try tap(caseName, "rgb_in")
    let result = try pipeline.process(input, parameters: oracle.params, digested: true).pixels
    let reference = try tap(caseName, "rgb_out").pixels
    let difference = Difference(result, reference, floor: 1)
    func eightBit(_ v: Float) -> Int { Int((min(max(v, 0), 1) * 255).rounded()) }
    let steps = zip(result, reference).map { abs(eightBit($0) - eightBit($1)) }
    let identical = Double(steps.filter { $0 == 0 }.count) / Double(steps.count)
    let photo = hasPhotoEffects(caseName)
    expectParity(difference.maxAbsolute, below: photo ? 2e-2 : 2e-5, "rgb_out max abs", case: caseName)
    expectParity(Double(steps.max()!), atMost: photo ? 3 : 2, "8-bit steps, max", case: caseName)
    expectParity(1 - identical, atMost: photo ? 0.02 : 0.003, "8-bit values not identical", case: caseName)
}

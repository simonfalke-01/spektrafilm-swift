import Foundation
import Testing
@testable import SpektraEngine

@Test func tapRoundtrip() throws {
    let pipeline = try FilmPipeline()
    var p = Parameters()
    p.debug.deactivateStochasticEffects = true
    let src = RGBImage(width: 80, height: 60, pixels: (0..<14400).map { Float($0 % 101)/101 })
    let result = try pipeline.process(src, parameters: p)
    let film = try pipeline.process(src, parameters: p, collect: "cmy_film")
    let resumed = try pipeline.process(film, parameters: p, inject: "cmy_film")
    #expect(result.pixels == resumed.pixels)
    p.io.scanFilm = true
    #expect(throws: PipelineError.self) { try pipeline.process(src, parameters: p, collect: "cmy_print") }
}

@Test func partialConfigurationAndGrain() throws {
    let json = #"{"film_render":{"grain":{"sublayers_active":false,"n_sub_layers":2}},"io":{"crop":true,"crop_size":[0.5,0.25],"upscale_factor":2}}"#
    let p = try Parameters.overrides(Data(json.utf8))
    let src = RGBImage(width: 64, height: 48, pixels: Array(repeating: 0.2, count: 64*48*3))
    let output = try FilmPipeline().process(src, parameters: p)
    #expect(output.width == 64 && output.height == 32)
    #expect(output.pixels.allSatisfy { $0.isFinite })
    #expect(Set(output.pixels).count > 3)
    #expect(throws: PipelineError.self) { try Parameters.overrides(Data(#"{"camera":{"filter_uv":[1]}}"#.utf8)) }
    #expect(throws: PipelineError.self) { try Parameters.overrides(Data(#"{"typo":1}"#.utf8)) }
}

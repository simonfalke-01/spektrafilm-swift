import Foundation
import Testing
@testable import SpektraEngine

/// A small frame: mid-grey (18.4 %, linear ProPhoto as `Parameters` takes it) over a ten-stop ramp.
private func greyFrame() -> RGBImage {
    let (width, height) = (32, 24)
    var pixels = [Float](repeating: 0.184, count: width * height * 3)
    for y in 20..<height {
        for x in 0..<width {
            let value = Float(0.002 * pow(2.0, Double(x) / Double(width - 1) * 10))
            for channel in 0..<3 { pixels[(y * width + x) * 3 + channel] = value }
        }
    }
    return RGBImage(width: width, height: height, pixels: pixels)
}

/// The mean of the frame's grey middle.
private func centre(_ image: RGBImage) -> SIMD3<Double> {
    var sum = SIMD3<Double>.zero
    for y in 8..<16 {
        for x in 12..<20 {
            let i = (y * image.width + x) * 3
            sum += SIMD3(Double(image.pixels[i]), Double(image.pixels[i + 1]), Double(image.pixels[i + 2]))
        }
    }
    return sum / 64
}

/// Every bundled profile loads and renders through FilmPipeline, so a profile that doesn't can't be
/// added unnoticed. A film is printed on its target print (Double-X on the black-and-white print film,
/// a film without a target on Portra Endura), a slide scanned. A paper prints Portra 400, or Double-X
/// if it's black and white. Every output is finite with every effect on. With the effects that vary
/// across the frame off, the grey comes out a plausible mid-grey, and a print comes out neutral, as
/// its neutral print filters are meant to make it.
@Test(.tags(.logic)) func everyBundledProfileRenders() throws {
    let tables = try Tables.load()
    let profiles = try Dictionary(uniqueKeysWithValues: Profile.stocks().map { ($0, try Profile.load($0)) })
    #expect(profiles.count == 82)
    // The tungsten stocks, whose black-body reference illuminants once crashed the engine.
    #expect(["cinestill_800t", "fujifilm_eterna_500", "fujifilm_eterna_vivid_500"].allSatisfy {
        profiles[$0]?.info.referenceIlluminant == "BB3200"
    })
    #expect(profiles["fujifilm_64t_type_ii"]?.info.referenceIlluminant == "BB3100")

    var cases: [(film: String, paper: String, scan: Bool)] = []
    for (stock, profile) in profiles {
        let info = profile.info
        for illuminant in [info.referenceIlluminant, info.viewingIlluminant] {
            #expect(tables.illuminants[illuminant] != nil, "\(stock): \(illuminant)")
        }
        if info.stage == .printing {
            cases.append((info.channelModel == .blackAndWhite ? "kodak_doublex" : "kodak_portra_400", stock, false))
        } else if info.type == .positive {
            cases.append((stock, "kodak_portra_endura", true))
        } else {
            cases.append((stock, info.targetPrint ?? (stock == "kodak_doublex" ? "kodak_2302" : "kodak_portra_endura"), false))
        }
    }
    #expect(cases.count == profiles.count)

    let image = greyFrame()
    let pipeline = try FilmPipeline()
    for (film, paper, scan) in cases.sorted(by: { ($0.film, $0.paper) < ($1.film, $1.paper) }) {
        let name = "\(film) on \(scan ? "the scanner" : paper)"
        pipeline.select(film: profiles[film]!, paper: profiles[paper]!)
        var parameters = Parameters()
        parameters.io.scanFilm = scan
        let full = try pipeline.process(image, parameters: parameters)
        #expect(full.pixels.allSatisfy { $0.isFinite }, "\(name)")
        parameters.debug.deactivateSpatialEffects = true
        parameters.debug.deactivateStochasticEffects = true
        let grey = centre(try pipeline.process(image, parameters: parameters))
        #expect(grey.min() > 0.3 && grey.max() < 0.6, "\(name): \(grey)")
        if !scan {
            #expect(grey.max() - grey.min() < 0.01, "\(name): \(grey)")
        }
    }
}

/// A profile naming an illuminant the tables don't have fails to render with an error, rather than
/// stopping the app.
@Test(.tags(.logic)) func unknownIlluminantFailsCleanly() throws {
    let url = resources.appending(components: "profiles", "cinestill_800t.json")
    let unknown = "unknown-illuminant"
    let json = try String(contentsOf: url, encoding: .utf8)
        .replacing(#""reference_illuminant": "BB3200""#, with: #""reference_illuminant": "\#(unknown)""#)
    let film = try JSONDecoder().decode(Profile.self, from: Data(json.utf8))
    #expect(film.info.referenceIlluminant == unknown)
    let pipeline = try FilmPipeline()
    pipeline.select(film: film, paper: try Profile.load("kodak_portra_endura"))
    #expect(throws: PipelineError.self) { try pipeline.process(greyFrame()) }
    #expect(throws: PipelineError.self) { try Tables.load().illuminant(unknown) }
}

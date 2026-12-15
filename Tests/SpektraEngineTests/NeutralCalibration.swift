import Foundation
import Testing
@testable import SpektraEngine

/// Generate a candidate database without changing the bundled resources.
@Test(.enabled(if: ProcessInfo.processInfo.environment["SPEKTRA_CALIBRATE"] != nil))
func calibratePrintFilters() throws {
    let destination = try #require(ProcessInfo.processInfo.environment["SPEKTRA_CALIBRATE"])
    var database = try Tables.loadNeutralPrintFilters()
    let pipeline = try FilmPipeline()
    let grey = RGBImage(width: 4, height: 4, pixels: .init(repeating: 0.184, count: 48))
    let stocks = try Profile.stocks().map { try Profile.load($0) }
    let papers = stocks.filter { $0.info.stage == .printing && $0.info.channelModel == .colour }
    for film in stocks where film.info.stage == .filming && film.info.type == .negative && film.info.channelModel == .colour {
        for paper in papers {
            let stock = film.info.stock, target = paper.info.stock
            var p = Parameters()
            let lamp = p.enlarger.illuminant
            guard let seed = database[target]?[lamp]?[stock] else { continue }
            p.debug.deactivateSpatialEffects = true
            p.debug.deactivateStochasticEffects = true
            p.camera.autoExposure = true
            p.settings.neutralPrintFiltersFromDatabase = false
            try p.digest(film: film, paper: paper)
            pipeline.select(film: film, paper: paper)
            func residual(_ x: SIMD3<Double>) throws -> SIMD2<Double> {
                p.enlarger.cFilterNeutral = x.x
                p.enlarger.mFilterNeutral = x.y
                p.enlarger.yFilterNeutral = x.z
                let rgb = try pipeline.process(grey, parameters: p, digested: true).pixels
                return SIMD2(Double(rgb[1] - rgb[0]), Double(rgb[2] - rgb[0]))
            }
            var x = seed
            var error = try residual(x)
            for _ in 0..<7 {
                if max(abs(error.x), abs(error.y)) < 0.0001 { break }
                let m = try residual(x + SIMD3(0, 1, 0)) - error
                let y = try residual(x + SIMD3(0, 0, 1)) - error
                let det = m.x * y.y - m.y * y.x
                guard abs(det) > 1e-12 else { break }
                x.y -= (error.x * y.y - error.y * y.x) / det
                x.z -= (m.x * error.y - m.y * error.x) / det
                error = try residual(x)
            }
            try #require(max(abs(error.x), abs(error.y)) < 0.001, "\(stock) on \(target): \(error)")
            database[target]?[lamp]?[stock] = x
        }
    }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
    try encoder.encode(database).write(to: URL(filePath: destination), options: .atomic)
}

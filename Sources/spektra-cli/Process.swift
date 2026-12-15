import Foundation
import CoreGraphics
import SpektraEngine
import UniformTypeIdentifiers

func processPhoto(_ args: [String]) throws {
    guard args.count >= 2 else { usage() }
    let input = URL(filePath: args[0]), output = URL(filePath: args[1])
    var options = args.dropFirst(2)
    var flags = Set<String>(), values = [String:String]()
    while let key = options.popFirst() {
        if ["--fast","--scan-film","--preview","--timings"].contains(key) { flags.insert(key) }
        else if ["--film","--paper","--params","--inject","--collect"].contains(key),
                let value = options.popFirst() { values[key] = value }
        else { throw PipelineError.invalid("Unknown or incomplete option \(key)") }
    }
    let film = values["--film"] ?? "kodak_portra_400"
    let paper = values["--paper"] ?? "kodak_portra_endura"
    let pipeline = try FilmPipeline(film: film, paper: paper)
    let array = input.pathExtension.lowercased() == "npy"
    var p = Parameters()
    if !array { p.io.inputColorSpace = "ITU-R BT.2020" }
    if let path = values["--params"] { p = try Parameters.overrides(Data(contentsOf: URL(filePath: path)), defaults: p) }
    if flags.contains("--scan-film") { p.io.scanFilm = true }
    if flags.contains("--timings") { p.debug.printTimings = true }
    if flags.contains("--preview") { p.settings.previewMode = true }
    if !array && (p.io.inputColorSpace != "ITU-R BT.2020" || p.io.inputCctfDecoding) {
        throw PipelineError.invalid("Photo files decode to linear BT.2020. Use NPY for custom input spaces.")
    }
    var image = try array ? RGBImage(npy: input) : RGBImage(contentsOf: input)
    if p.settings.previewMode { image = image.preview(maxSize: p.settings.previewMaxSize) }
    let result = try pipeline.process(image, parameters: p, inject: values["--inject"], collect: values["--collect"],
                                      fast: flags.contains("--fast"))
    if output.pathExtension.lowercased() == "npy" {
        try result.writeNPY(to: output)
    } else {
        let spaces = ["sRGB": CGColorSpace.sRGB, "Display P3": CGColorSpace.displayP3,
                      "Adobe RGB (1998)": CGColorSpace.adobeRGB1998, "ITU-R BT.2020": CGColorSpace.itur_2020]
        guard let type = UTType(filenameExtension: output.pathExtension),
              [UTType.jpeg, .png, .tiff].contains(type),
              (values["--collect"] ?? p.taps.collect ?? "rgb_out") == "rgb_out",
              p.io.outputCctfEncoding, let name = spaces[p.io.outputColorSpace],
              let space = CGColorSpace(name: name) else {
            throw PipelineError.invalid("Use NPY for intermediate taps, linear output or untagged colour spaces")
        }
        let gpu = pipeline.gpu
        let texture = gpu.upload(rgb: result.pixels, width: result.width, height: result.height)
        let cg = try gpu.image(of: texture, bits: type == .jpeg ? 8 : 16, colorSpace: space)
        let record = EditRecord(software: "Spektrafilm Swift", summary: "\(film) / \(paper)", keywords: [], controls: Controls())
        try cg.write(to: output, as: type, metadata: nil, record: record)
    }
    print("\(result.width) × \(result.height) on \(pipeline.gpu.device.name), \(pipeline.elapsedMS) ms")
    if p.debug.printTimings { print(pipeline.timings) }
}

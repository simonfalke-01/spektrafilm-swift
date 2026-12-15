import Foundation
import Metal
import simd

private let gamutFolder = resources.appending(component: "gamuts")

struct AlternateGamut {
    let table: any MTLBuffer
    let white: Float
    let mode: UInt32

    init(gpu: GPU, space: String, algorithm: String) throws {
        mode = ["aces_rgc": 0, "oklch": 1, "oklrab": 2, "jzazbz": 3][algorithm]!
        let file = algorithm == "aces_rgc" ? "input" : algorithm + "-" + space
        let values = try NPYArray(contentsOf: gamutFolder.appending(component: file + ".npy")).values
        table = gpu.device.makeBuffer(bytes: values, length: values.count * 4, options: .storageModeShared)!
        let whites = try JSONDecoder().decode([String:Float].self, from: Data(contentsOf: gamutFolder.appending(component: "white.json")))
        white = mode == 3 ? whites[space]! : 1
    }

    func encode(_ sim: Simulation, _ rgb: any MTLTexture, _ encoder: Encoder) {
        let spec = sim.parameters.io.outputGamutCompress
        var forward = simd_float3x3(simd_double3x3(rows: sim.outputColourSpace.rgbToXYZ))
        var inverse = simd_float3x3(simd_double3x3(rows: sim.outputColourSpace.xyzToRGB))
        var knee = SIMD3<Float>(SIMD3<Double>(spec.knee))
        var light = SIMD4(SIMD3<Float>(SIMD3<Double>(spec.lightnessCompression ?? [0,0,0])), white)
        var kind = mode
        sim.gpu.encode("compress_alternate", on: encoder, textures: [rgb], grid: rgb.size) {
            $0.setBytes(&forward, length: 48, index: 0)
            $0.setBytes(&inverse, length: 48, index: 1)
            $0.setBytes(&knee, length: 16, index: 2)
            $0.setBytes(&light, length: 16, index: 3)
            $0.setBytes(&kind, length: 4, index: 4)
            $0.setBuffer(table, offset: 0, index: 5)
        }
    }
}

extension InputGamutCompression {
    private static let toLMS = simd_double3x3(rows: [
        SIMD3(0.8189330101,0.3618667424,-0.1288597137), SIMD3(0.0329845436,0.9293118715,0.0361456387),
        SIMD3(0.0482003018,0.2643662691,0.633851707)])
    private static let toLab = simd_double3x3(rows: [
        SIMD3(0.2104542553,0.793617785,-0.0040720468), SIMD3(1.9779984951,-2.428592205,0.4505937099),
        SIMD3(0.0259040371,0.7827717662,-0.808675766)])
    private static let inputLimits = try! NPYArray(contentsOf: gamutFolder.appending(component: "input.npy")).values

    static func perceptual(_ xy: SIMD2<Double>, knee: [Double]) -> SIMD2<Double> {
        let y = max(xy.y, 1e-12)
        let cone = toLMS * SIMD3(xy.x/y, 1, (1-xy.x-xy.y)/y)
        let lab = toLab * SIMD3(cbrt(cone.x), cbrt(cone.y), cbrt(cone.z))
        let h = (atan2(lab.z, lab.y) + .pi) * (360 / .pi)
        let v = max(0, min(1, (lab.x-0.05)/0.95)) * 63
        let row = min(62, Int(v)), t = v - Double(row), f = h-floor(h)
        func sample(_ i: Int) -> Double {
            let offset = i*720
            return Double(inputLimits[offset+Int(h)%720])*(1-f) + Double(inputLimits[offset+(Int(h)+1)%720])*f
        }
        let limit = max(1e-9, sample(row)*(1-t) + sample(row+1)*t)
        let c = hypot(lab.y, lab.z)
        let gain = reinhardKnee(c/limit, knee)*limit/max(1e-20,c)
        let lms = toLab.inverse * SIMD3(lab.x, lab.y*gain, lab.z*gain)
        let xyz = toLMS.inverse * (lms*lms*lms)
        return SIMD2(xyz.x,xyz.y)/max(xyz.sum(),1e-12)
    }
}

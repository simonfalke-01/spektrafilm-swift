import Foundation
import Metal
import simd

/// Python's optional log-domain spectral cubes, interpolated tetrahedrally as experimental does.
struct DensityLUT {
    let buffer: any MTLBuffer
    let low, scale: SIMD3<Float>
    let size: UInt32
    let linear: Bool

    init(gpu: GPU, size n: Int, low: SIMD3<Double>, high: SIMD3<Double>,
         dyes: [SIMD4<Float>], weights: [SIMD4<Float>], gain: Double = 1, offset: SIMD3<Double> = .zero,
         inverse: (@Sendable (SIMD3<Double>) -> SIMD3<Double>)? = nil) {
        linear = inverse != nil
        size = UInt32(n)
        self.low = SIMD3(low)
        scale = SIMD3(SIMD3<Double>(repeating: Double(n-1)) / (high-low))
        let count = n*n*n
        var nodes = [SIMD3<Float>](repeating: .zero, count: count)
        let bands = dyes.map { SIMD4<Double>($0) }
        let response = weights.map { SIMD3<Double>(SIMD3($0.x, $0.y, $0.z)) }
        let span = high - low
        let invDenom = 1.0 / Double(n - 1)
        nodes.withUnsafeMutableBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            nonisolated(unsafe) let ptr = base
            DispatchQueue.concurrentPerform(iterations: n) { iz in
                let z = Double(iz)
                for iy in 0..<n {
                    let y = Double(iy)
                    let rowBase = (iz * n + iy) * n
                    for ix in 0..<n {
                        let pos = SIMD3(z, y, Double(ix))
                        let density = SIMD4(low + span * pos * invDenom, 1)
                        if let inverse {
                            ptr[rowBase + ix] = SIMD3<Float>(inverse(SIMD3(density.x, density.y, density.z)))
                            continue
                        }
                        var v = SIMD3<Double>.zero
                        for b in bands.indices { v += pow(10, -dot(density, bands[b])) * response[b] }
                        v = pointwiseMax(v * gain + offset, .zero) + SIMD3(repeating: 1e-10)
                        ptr[rowBase + ix] = SIMD3<Float>(SIMD3(log10(v.x), log10(v.y), log10(v.z)))
                    }
                }
            }
        }
        buffer = gpu.device.makeBuffer(bytes: nodes, length: nodes.count*16, options: .storageModeShared)!
    }

    func lookup(_ input: any MTLTexture, gpu: GPU, encoder: Encoder) -> any MTLTexture {
        let out = gpu.makeTexture(width: input.width, height: input.height)
        var outputLinear: UInt32 = linear ? 1 : 0
        var n = size, origin = low, multiplier = scale
        gpu.encode("density_lookup", on: encoder, textures: [input,out], grid: input.size) {
            $0.setBuffer(buffer, offset: 0, index: 0)
            $0.setBytes(&origin, length: 16, index: 1)
            $0.setBytes(&multiplier, length: 16, index: 2)
            $0.setBytes(&n, length: 4, index: 3)
            $0.setBytes(&outputLinear, length: 4, index: 4)
        }
        return out
    }
}

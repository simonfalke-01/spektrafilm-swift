import Metal
import simd

/// Python's optional log-domain spectral cubes. Each node holds the value
/// followed by the three axis derivatives for monotone Hermite interpolation.
struct DensityLUT {
    let buffer: any MTLBuffer
    let low, scale: SIMD3<Float>
    let size: UInt32
    let linear: Bool

    init(gpu: GPU, size n: Int, low: SIMD3<Double>, high: SIMD3<Double>,
         dyes: [SIMD4<Float>], weights: [SIMD4<Float>], gain: Double = 1, offset: SIMD3<Double> = .zero,
         inverse: ((SIMD3<Double>) -> SIMD3<Double>)? = nil) {
        linear = inverse != nil
        size = UInt32(n)
        self.low = SIMD3(low)
        scale = SIMD3(SIMD3<Double>(repeating: Double(n-1)) / (high-low))
        let count = n*n*n
        var nodes = [SIMD3<Float>](repeating: .zero, count: 4*count)
        let bands = dyes.map { SIMD4<Double>($0) }
        let response = weights.map { SIMD3<Double>(SIMD3($0.x, $0.y, $0.z)) }
        for i in 0..<count {
            let pos = SIMD3(Double(i/n/n), Double(i/n%n), Double(i%n))
            let density = SIMD4(low + (high-low)*pos/Double(n-1), 1)
            if let inverse {
                nodes[4*i] = SIMD3<Float>(inverse(SIMD3(density.x, density.y, density.z)))
                continue
            }
            var v = SIMD3<Double>.zero
            for b in bands.indices { v += pow(10, -dot(density,bands[b])) * response[b] }
            v = pointwiseMax(v*gain + offset, .zero) + SIMD3(repeating: 1e-10)
            nodes[4*i] = SIMD3<Float>(SIMD3(log10(v.x),log10(v.y),log10(v.z)))
        }
        for (axis,step) in [n*n,n,1].enumerated() {
            for i in 0..<count {
                let k = i/step%n
                for c in 0..<3 {
                    func delta(_ j: Int) -> Float { nodes[4*(j+step)][c] - nodes[4*j][c] }
                    var slope: Float = 0
                    if n == 2 { slope = delta(i-k*step) }
                    else if k == 0 || k == n-1 {
                        let a = delta(k == 0 ? i : i-step)
                        let b = delta(k == 0 ? i+step : i-2*step)
                        slope = (3*a-b)/2
                        if slope*a <= 0 { slope = 0 }
                        else if a*b < 0 && abs(slope) > abs(3*a) { slope = 3*a }
                    } else {
                        let a = delta(i-step), b = delta(i)
                        if a*b > 0 { slope = 2*a*b/(a+b) }
                    }
                    nodes[4*i+axis+1][c] = slope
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

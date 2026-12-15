import Foundation

extension RGBImage {
    /// Center and size use (x,y). Both size components refer to the original long edge.
    func prepared(_ io: Parameters.IO) throws -> RGBImage {
        let length = Double(max(width, height))
        func axis(_ i: Int, _ count: Int) -> (Int, Int) {
            guard io.crop else { return (0, count) }
            let size = min(count, Int((length * io.cropSize[i]).rounded(.toNearestOrEven)))
            let center = (Double(count) * io.cropCenter[i]).rounded(.toNearestOrEven)
            let start = Int((center - Double(size)/2).rounded(.toNearestOrEven))
            return (max(0, min(start, count-size)), size)
        }
        let (x, w) = axis(0, width), (y, h) = axis(1, height)
        guard min(w,h) > 0 else { throw PipelineError.invalid("Empty crop") }
        let outW = max(1, Int((Double(w) * io.upscaleFactor).rounded(.toNearestOrEven)))
        let outH = max(1, Int((Double(h) * io.upscaleFactor).rounded(.toNearestOrEven)))
        guard max(outW,outH) <= 16384 else { throw PipelineError.invalid("Resolution exceeds Metal texture limit") }
        var source = self
        if w != width || h != height {
            var values = [Float]()
            values.reserveCapacity(w*h*3)
            for row in y..<(y+h) {
                let offset = 3*(row*width + x)
                values.append(contentsOf: pixels[offset..<(offset+3*w)])
            }
            source = RGBImage(width: w, height: h, pixels: values)
        }
        return source.resized(outW, outH, cubic: true)
    }

    public func preview(maxSize: Int = 640) -> RGBImage {
        let scale = min(1, Double(max(1,maxSize)) / Double(max(width,height)))
        return resized(max(1,Int(Double(width)*scale)), max(1,Int(Double(height)*scale)), cubic: false)
    }

    private func resized(_ w: Int, _ h: Int, cubic: Bool) -> RGBImage {
        guard width != w || height != h else { return self }
        let horizontal = resizeLines(pixels, length: width, rows: height, target: w, cubic: cubic)
        var data = resizeLines(horizontal, length: height, rows: w, target: h, cubic: cubic)
        if cubic, let low = pixels.min(), let high = pixels.max() {
            for i in data.indices { data[i] = min(high, max(low, data[i])) }
        }
        return RGBImage(width: w, height: h, pixels: data)
    }
}

// Separable resize, transposing after each pass. Mirror at pixel centers like
// skimage's reflect mode. Solve the cubic B-spline coefficients once per row.
private func resizeLines(_ src: [Float], length n: Int, rows: Int, target: Int, cubic: Bool) -> [Float] {
    var result = [Float](repeating: 0, count: rows*target*3)
    let ratio = Double(n)/Double(target)
    let sigma = max(0, (ratio-1)/2)
    let radius = Int(4*sigma + 0.5)
    let kernel = radius == 0 ? [1.0] : (-radius...radius).map { exp(-0.5*pow(Double($0)/sigma, 2)) }
    let weight = kernel.reduce(0, +)
    func mirror(_ i: Int) -> Int {
        if n == 1 { return 0 }
        let period = 2*(n-1)
        let j = abs(i) % period
        return min(j, period-j)
    }
    var line = [Double](repeating: 0, count: n)
    var upper = line
    for row in 0..<rows {
        for c in 0..<3 {
            for i in 0..<n {
                var sum = 0.0
                for j in kernel.indices {
                    sum += kernel[j] * Double(src[3*(row*n + mirror(i+j-radius)) + c])
                }
                line[i] = sum/weight
            }
            if cubic && n > 1 {
                upper[0] = 0.5
                line[0] *= 1.5
                for i in 1..<n {
                    let lower = i == n-1 ? 2.0 : 1.0
                    upper[i] = 1 / (4 - lower*upper[i-1])
                    line[i] = (6*line[i] - lower*line[i-1])*upper[i]
                }
                for i in (0..<(n-1)).reversed() { line[i] -= upper[i]*line[i+1] }
            }
            for j in 0..<target {
                let position = (Double(j)+0.5)*ratio - 0.5
                let i = Int(floor(position)), t = position - Double(i), u = 1-t
                let a = line[mirror(i)], b = line[mirror(i+1)]
                var value = u*a + t*b
                if cubic {
                    let outside = u*u*u*line[mirror(i-1)] + t*t*t*line[mirror(i+2)]
                    value = (outside + (4-6*t*t+3*t*t*t)*a + (4-6*u*u+3*u*u*u)*b)/6
                }
                result[3*(j*rows+row)+c] = Float(value)
            }
        }
    }
    return result
}

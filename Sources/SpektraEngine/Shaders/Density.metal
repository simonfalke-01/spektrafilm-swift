#include <metal_stdlib>
using namespace metal;
kernel void density_lookup(texture2d<float,access::read> image [[texture(0)]],
                           texture2d<float,access::write> out [[texture(1)]],
                           device const float3 *nodes [[buffer(0)]],
                           constant float3 &low [[buffer(1)]], constant float3 &scale [[buffer(2)]],
                           constant uint &n [[buffer(3)]], constant uint &linear [[buffer(4)]], uint2 id [[thread_position_in_grid]]) {
    float3 p = clamp((image.read(id).rgb-low)*scale,0.f,float(n-1));
    uint3 base = min(uint3(p),uint3(n-2));
    float3 t = p-float3(base);
    // Sort fractional coordinates to select one of the six tetrahedra.
    uint3 axis = uint3(0,1,2);
    if (t[axis.x] < t[axis.y]) axis.xy = axis.yx;
    if (t[axis.y] < t[axis.z]) axis.yz = axis.zy;
    if (t[axis.x] < t[axis.y]) axis.xy = axis.yx;
    uint3 step = uint3(n*n,n,1);
    uint a = base.x*n*n + base.y*n + base.z;
    uint b = a + step[axis.x], c = b + step[axis.y], d = c + step[axis.z];
    float3 value = nodes[a] * (1-t[axis.x])
                 + nodes[b] * (t[axis.x]-t[axis.y])
                 + nodes[c] * (t[axis.y]-t[axis.z])
                 + nodes[d] * t[axis.z];
    out.write(float4(linear ? value : exp10(value), 1), id);
}

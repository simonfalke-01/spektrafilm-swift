#include <metal_stdlib>
using namespace metal;
struct DensityNode { float3 value, dx, dy, dz; };
static float3 hermite3(float3 a, float3 b, float3 m, float3 n, float t) {
    return mix(a,b,t*t*(3-2*t)) + t*(1-t)*((1-t)*m-t*n);
}
kernel void density_lookup(texture2d<float,access::read> image [[texture(0)]],
                           texture2d<float,access::write> out [[texture(1)]],
                           device const DensityNode *nodes [[buffer(0)]],
                           constant float3 &low [[buffer(1)]], constant float3 &scale [[buffer(2)]],
                           constant uint &n [[buffer(3)]], constant uint &linear [[buffer(4)]], uint2 id [[thread_position_in_grid]]) {
    float3 p = clamp((image.read(id).rgb-low)*scale,0.f,float(n-1));
    uint3 base = min(uint3(p),uint3(n-2));
    float3 t = p-float3(base);
    float3 v[2], dz[2], lo=INFINITY, hi=-INFINITY;
    for (uint z=0;z<2;z++) {
        float3 u[2], sy[2], sz[2];
        for (uint y=0;y<2;y++) {
            uint j=(base.x*n+base.y+y)*n+base.z+z;
            DensityNode a=nodes[j], b=nodes[j+n*n];
            u[y]=hermite3(a.value,b.value,a.dx,b.dx,t.x);
            sy[y]=mix(a.dy,b.dy,t.x);
            sz[y]=mix(a.dz,b.dz,t.x);
            lo=min(lo,min(a.value,b.value));
            hi=max(hi,max(a.value,b.value));
        }
        v[z]=hermite3(u[0],u[1],sy[0],sy[1],t.y);
        dz[z]=mix(sz[0],sz[1],t.y);
    }
    float3 value=clamp(hermite3(v[0],v[1],dz[0],dz[1],t.z),lo,hi);
    out.write(float4(linear ? value : exp10(value),1),id);
}

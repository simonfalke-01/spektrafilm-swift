#include <metal_stdlib>
using namespace metal;

kernel void lens_profile(texture2d<float, access::sample> src [[texture(0)]],
                         texture2d<float, access::write> dst [[texture(1)]],
                         constant float4 *k [[buffer(0)]], uint2 id [[thread_position_in_grid]]) {
    float2 halfSize = float2(src.get_width(),src.get_height())*.5f;
    float2 delta = float2(id)+.5f-halfSize;
    float r = length(delta)/min(halfSize.x,halfSize.y);
    float4 powers = float4(1,r,r*r,r*r*r);
    float d = dot(k[0],powers)+k[1].x*r*r*r*r;
    float v = dot(delta,delta)/dot(halfSize,halfSize);
    float gain = max(.1f,1.f+v*(k[1].y+v*(k[1].z+v*k[1].w)));
    constexpr sampler s(coord::pixel,address::clamp_to_edge,filter::linear);
    float2 offset = delta*d;
    float red = src.sample(s,halfSize+offset*dot(k[2],powers)).r;
    float green = src.sample(s,halfSize+offset).g;
    float blue = src.sample(s,halfSize+offset*dot(k[3],powers)).b;
    dst.write(float4(float3(red,green,blue)/gain,1),id);
}

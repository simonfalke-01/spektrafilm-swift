#include <metal_stdlib>
using namespace metal;

// OutputCompressionConstants in GamutCompression.swift.
struct OutputCompression {
    float3x3 to_cone;          // output RGB → CAM16 cone responses (D_RGB · M16 · 100 · RGB→XYZ)
    float3x3 from_cone;        // cone responses → output RGB
    float4 lightness_knee;     // threshold, limit, power, 1 if on
    float4 chroma_knee;        // threshold, limit, power
    float f_l, n_bb, white_a, cz;
    float k;                   // 50000/13 · N_c · N_cb
    float k_n;                 // (1.64 − 0.29^n)^0.73
    float f_l_quarter;         // F_L^0.25
    float white_lightness;     // J' of the output white
    float hue_start, hue_step; // the C_max table's h' grid
};

// spow (Filming.metal) per channel.
inline float3 spow(float3 x, float p) { return copysign(pow(fabs(x), p), x); }

// reinhard_knee: identity up to the threshold, then a smooth approach to the limit. The
// rational part rewritten for large x so x^power can't overflow in float.
static float reinhard_knee(float d, float3 knee) {
    if (!(d > knee.x)) return d;
    float scale = knee.y - knee.x;
    float x = (d - knee.x) / scale;
    float y = x <= 1.0f ? x / powr(1.0f + powr(x, knee.z), 1.0f / knee.z)
                        : 1.0f / powr(powr(x, -knee.z) + 1.0f, 1.0f / knee.z);
    return knee.x + scale * y;
}

// _c_max_lookup: bilinear in the 64 × 720 table, J' clamped to [1, 110], h' wrapping around.
static float max_chroma(constant float *table, float lightness, float2 hue, constant OutputCompression &p) {
    float l = (clamp(lightness, 1.0f, 110.0f) - 1.0f) / 109.0f * 63.0f;
    int l_low = clamp(int(floor(l)), 0, 62);
    float l_fraction = l - float(l_low);
    float h = (atan2(hue.y, hue.x) - p.hue_start) / p.hue_step;
    int h_low = int(floor(h)) % 720;
    h_low = h_low < 0 ? h_low + 720 : h_low;
    int h_high = (h_low + 1) % 720;
    float h_fraction = h - floor(h);
    return table[l_low * 720 + h_low] * (1.0f - l_fraction) * (1.0f - h_fraction)
         + table[l_low * 720 + h_high] * (1.0f - l_fraction) * h_fraction
         + table[(l_low + 1) * 720 + h_low] * l_fraction * (1.0f - h_fraction)
         + table[(l_low + 1) * 720 + h_high] * l_fraction * h_fraction;
}

// compress_rgb_cam16ucs_chroma: output RGB → CAM16-UCS (L_A 64, Y_b 20, Average surround) →
// lightness knee toward white, chroma knee against C_max(J', h') → back. The same maths as
// colour's XYZ_to_CAM16UCS / CAM16UCS_to_XYZ, arranged for float: the hue travels as a unit
// vector (no degrees, no polar round trip), e_t uses cos(2 + h) = cos 2 cos h − sin 2 sin h, and
// the opponent dimensions are solved in the division-free form a, b = P2 t (cos h, sin h) /
// (K e_t + t (11/23 cos h + 108/23 sin h)), which equals colour's branch on |sin h| ≥ |cos h|.
kernel void compress_cam16ucs(texture2d<float, access::read> input [[texture(0)]],
                              texture2d<float, access::write> output [[texture(1)]],
                              constant OutputCompression &p [[buffer(0)]],
                              constant float *table [[buffer(1)]],
                              uint2 gid [[thread_position_in_grid]]) {
    // Forward: post-adaptation cone responses, then lightness J and colourfulness M.
    float3 cone = p.to_cone * input.read(gid).rgb;
    float3 f = powr(p.f_l * abs(cone) / 100.0f, 0.42f);
    float3 rgb_a = 400.0f * sign(cone) * f / (27.13f + f) + 0.1f;
    float2 ab = float2(rgb_a.r - 12.0f * rgb_a.g / 11.0f + rgb_a.b / 11.0f,
                       (rgb_a.r + rgb_a.g - 2.0f * rgb_a.b) / 9.0f);
    float radius = length(ab);
    float2 hue = radius > 0.0f ? ab / radius : float2(1.0f, 0.0f);
    float e_t = 0.25f * (cos(2.0f) * hue.x - sin(2.0f) * hue.y + 3.8f);
    float achromatic = (2.0f * rgb_a.r + rgb_a.g + rgb_a.b / 20.0f - 0.305f) * p.n_bb;
    float j = 100.0f * spow(achromatic / p.white_a, p.cz);
    float t = p.k * e_t * radius / (rgb_a.r + rgb_a.g + 21.0f * rgb_a.b / 20.0f);
    t = isfinite(t) ? t : 0.0f;
    float m = spow(t, 0.9f) * spow(j / 100.0f, 0.5f) * p.k_n * p.f_l_quarter;

    // CAM16-UCS (c1 = 0.007, c2 = 0.0228). A negative M' is a chroma along the opposite hue. A
    // NaN one (M < −1/c2, outside CAM16's domain) comes back achromatic in Python, whose inverse
    // leaves a = b = 0 for the NaN hue that follows: chroma 0 does the same here.
    float lightness = 1.7f * j / (1.0f + 0.007f * j);
    float chroma = log1p_accurate(0.0228f * m) / 0.0228f;
    if (isnan(chroma)) {
        chroma = 0.0f;
    } else if (chroma < 0.0f) {
        chroma = -chroma;
        hue = -hue;
    }

    if (p.lightness_knee.w > 0.0f) {
        lightness = reinhard_knee(lightness / p.white_lightness, p.lightness_knee.xyz) * p.white_lightness;
    }
    float limit = fmax(max_chroma(table, lightness, hue, p), 1e-9f);
    chroma = reinhard_knee(chroma / limit, p.chroma_knee.xyz) * limit;

    // Inverse.
    j = -lightness / (0.007f * lightness - 1.7f);
    m = expm1_accurate(0.0228f * chroma) / 0.0228f;
    t = spow(m / p.f_l_quarter / (sqrt(fmax(j, 2.220446e-16f) / 100.0f) * p.k_n), 1.0f / 0.9f);
    achromatic = p.white_a * spow(j / 100.0f, 1.0f / p.cz);
    float p2 = achromatic / p.n_bb + 0.305f;
    e_t = 0.25f * (cos(2.0f) * hue.x - sin(2.0f) * hue.y + 3.8f);
    ab = p2 * t * hue / (p.k * e_t + t * (11.0f / 23.0f * hue.x + 108.0f / 23.0f * hue.y));
    rgb_a = (460.0f * p2 + float3(451.0f, -891.0f, -220.0f) * ab.x + float3(288.0f, -261.0f, -6300.0f) * ab.y)
          / 1403.0f;
    float3 offset = abs(rgb_a - 0.1f);
    cone = sign(rgb_a - 0.1f) * 100.0f / p.f_l * spow(27.13f * offset / (400.0f - offset), 1.0f / 0.42f);
    output.write(float4(p.from_cone * cone, 1.0f), gid);
}

// Colour-science's OkLab and Safdar 2017 JzAzBz transforms. The Jz scale uses
// a 100 cd/m² reference white. Matrix literals here are rows, multiplied on the left.
static float3 polar_forward(float3 xyz, uint mode) {
    if (mode == 3) {
        float3 adapted = float3(1.15f*xyz.x-0.15f*xyz.z, 0.66f*xyz.y+0.34f*xyz.x, xyz.z);
        float3 lms = adapted * float3x3(float3(.41478972,.579999,.014648),
            float3(-.20151,1.120649,.0531008),float3(-.0166008,.2648,.6684799));
        float3 p = sign(lms)*powr(abs(lms)*.01f, .1593017578125f);
        float3 q = (.8359375f + 18.8515625f*p)/(1.0f+18.6875f*p);
        float3 r = sign(q)*powr(abs(q),134.034375f);
        float i = .5f*(r.x+r.y);
        return float3(.44f*i/(1-.56f*i)-1.62955e-11f,
                      dot(r,float3(3.524,-4.066708,.542708)),dot(r,float3(.199076,1.096799,-1.295875)));
    }
    float3 v = xyz * float3x3(float3(.81893301,.36186674,-.12885971),
        float3(.03298454,.92931187,.03614564),float3(.04820030,.26436627,.63385171));
    float3 lab = (sign(v)*powr(abs(v),1.f/3.f)) * float3x3(float3(.21045426,.79361779,-.00407205),
        float3(1.9779985,-2.42859221,.45059371),float3(.02590404,.78277177,-.80867577));
    if (mode == 2) {
        float a = lab.x * (1.206f/1.03f);
        float t = a - .206f;
        lab.x = .5f*(t + sqrt(t*t + .12f*a));
    }
    return lab;
}

static float3 polar_inverse(float3 lab, uint mode) {
    if (mode == 3) {
        float j = lab.x + 1.62955e-11f;
        lab.x = j/(.44f + .56f*j);
        float3 r = lab * float3x3(float3(1,.13860504,.05804732),
            float3(1,-.13860504,-.05804732),float3(1,-.09601924,-.8118919));
        float3 q = sign(r)*powr(abs(r),1.f/134.034375f);
        float3 p = max(q-.8359375f,0.f)/(18.8515625f-18.6875f*q);
        float3 xyz = (100.f*sign(p)*powr(abs(p),1.f/.1593017578125f)) *
            float3x3(float3(1.92422644,-1.00479231,.0376514),float3(.35031676,.72648119,-.06538442),
                     float3(-.09098281,-.31272829,1.52276656));
        xyz.x = (xyz.x+.15f*xyz.z)/1.15f;
        xyz.y = (xyz.y-.34f*xyz.x)/.66f;
        return xyz;
    }
    if (mode == 2) lab.x = lab.x*(lab.x+.206f)/((1.206f/1.03f)*(lab.x+.03f));
    float3 v = lab * float3x3(float3(1,.39633779,.21580376),float3(1,-.10556134,-.06385417),
                             float3(1,-.08948418,-1.29148554));
    return (v*v*v) * float3x3(float3(1.22701385,-.55779998,.28125615),
        float3(-.04058018,1.11225687,-.07167668),float3(-.07638128,-.42148198,1.58616322));
}

// m · x (x times m's columns) in double-float pairs: Blur.metal's error-free transforms (the
// shader sources are compiled together, in name order, without fast maths).
static df3 df_mat_vec(float3x3 m, df3 x) {
    df3 sum = df_mul(df3{float3(x.hi.x), float3(x.lo.x)}, df3{m[0], float3(0.0f)});
    sum = df_add(sum, df_mul(df3{float3(x.hi.y), float3(x.lo.y)}, df3{m[1], float3(0.0f)}));
    return df_add(sum, df_mul(df3{float3(x.hi.z), float3(x.lo.z)}, df3{m[2], float3(0.0f)}));
}

// polar_inverse for OkLab and OkLrab (modes 1, 2), then `inverse` to the output RGB, carried in
// double-float pairs and rounded once at the end. Near the cube's faces, where the chroma knee
// leaves compressed colours, a small component is the difference of terms near 1; rounded at each
// step in float it was off by 4e-7, which DCI-P3's 2.6 gamma magnified to 3e-5 near black.
static float3 oklab_to_rgb(float3 lab, uint mode, float3x3 inverse) {
    if (mode == 2) lab.x = lab.x*(lab.x+.206f)/((1.206f/1.03f)*(lab.x+.03f));
    float3x3 toLMS = transpose(float3x3(float3(1,.39633779,.21580376),float3(1,-.10556134,-.06385417),
                                        float3(1,-.08948418,-1.29148554)));
    float3x3 toXYZ = transpose(float3x3(float3(1.22701385,-.55779998,.28125615),
        float3(-.04058018,1.11225687,-.07167668),float3(-.07638128,-.42148198,1.58616322)));
    df3 v = df_mat_vec(toLMS, df3{lab, float3(0.0f)});
    df3 rgb = df_mat_vec(inverse, df_mat_vec(toXYZ, df_mul(df_mul(v, v), v)));
    return rgb.hi + rgb.lo;
}

kernel void compress_alternate(texture2d<float,access::read_write> image [[texture(0)]],
    constant float3x3 &forward [[buffer(0)]], constant float3x3 &inverse [[buffer(1)]],
    constant float3 &knee [[buffer(2)]], constant float4 &light [[buffer(3)]],
    constant uint &mode [[buffer(4)]], constant float *limits [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
    float3 rgb = image.read(gid).rgb;
    if (mode == 0) {
        float peak = max(max(rgb.x,rgb.y),rgb.z);
        if (peak > 1e-12f) for (uint c=0; c<3; ++c)
            rgb[c] = peak*(1.f-reinhard_knee((peak-rgb[c])/peak,knee));
    } else {
        float3 lab = polar_forward(forward*rgb, mode);
        if (light.z > 0) lab.x = light.w*reinhard_knee(lab.x/light.w, light.xyz);
        float h = (atan2(lab.z,lab.y)+M_PI_F)*(360.f/M_PI_F);
        float v = 63.f*saturate(mode == 3 ? (lab.x-.002f)/.178f : (lab.x-.02f)/.98f);
        uint row = min(62u,uint(v)), x = uint(h)%720, y=(x+1)%720;
        uint a = row*720+x, b = row*720+y;
        float limit = max(1e-9f,mix(mix(limits[a],limits[b],fract(h)),
                    mix(limits[a+720],limits[b+720],fract(h)),v-float(row)));
        float c = length(lab.yz);
        lab.yz *= reinhard_knee(c/limit,knee)*limit/max(c,1e-20f);
        rgb = mode == 3 ? inverse*polar_inverse(lab,mode) : oklab_to_rgb(lab, mode, inverse);
    }
    image.write(float4(rgb,1),gid);
}

#version 460 core

#include "../common/tonemap.glsl"

in vec2 vUV;

uniform sampler2D u_InputTex;
uniform int u_DisplayMode; // 0=ToneMapped, 1=RawLinear, 2=Albedo, 3=Normal, 4=BVHHeatmap
uniform float u_Exposure;
uniform int u_HasInput;

layout(location = 0) out vec4 FragColor;

vec3 SanitizeColor(vec3 c) {
    vec3 res = c;
    // NaN -> 0.0; +Inf -> 65504.0 (tonemaps to finite ~1.0); -Inf or < 0 -> 0.0
    if (isnan(res.x)) res.x = 0.0;
    else if (isinf(res.x)) res.x = (res.x > 0.0) ? 65504.0 : 0.0;
    if (isnan(res.y)) res.y = 0.0;
    else if (isinf(res.y)) res.y = (res.y > 0.0) ? 65504.0 : 0.0;
    if (isnan(res.z)) res.z = 0.0;
    else if (isinf(res.z)) res.z = (res.z > 0.0) ? 65504.0 : 0.0;
    return max(res, vec3(0.0));
}

vec3 TurboHeatmap(float t) {
    float x = clamp(t, 0.0, 1.0);
    // Smooth dark-blue -> cyan -> green -> yellow -> red heat ramp
    vec3 c0 = vec3(0.08, 0.08, 0.28);
    vec3 c1 = vec3(0.05, 0.55, 0.85);
    vec3 c2 = vec3(0.15, 0.85, 0.35);
    vec3 c3 = vec3(0.98, 0.82, 0.12);
    vec3 c4 = vec3(0.95, 0.12, 0.08);
    if (x < 0.25) return mix(c0, c1, x * 4.0);
    if (x < 0.50) return mix(c1, c2, (x - 0.25) * 4.0);
    if (x < 0.75) return mix(c2, c3, (x - 0.50) * 4.0);
    return mix(c3, c4, (x - 0.75) * 4.0);
}

void main() {
    if (u_HasInput == 0) {
        FragColor = vec4(0.02, 0.02, 0.03, 1.0);
        return;
    }

    vec4 raw = texture(u_InputTex, vUV);

    if (u_DisplayMode == 3) {
        // World normal G-buffer in [-1, 1] -> [0, 1]
        vec3 n = raw.rgb;
        if (isnan(n.x) || isinf(n.x)) n.x = 0.0;
        if (isnan(n.y) || isinf(n.y)) n.y = 0.0;
        if (isnan(n.z) || isinf(n.z)) n.z = 0.0;
        float len = length(n);
        vec3 vis = (len > 1e-4) ? (normalize(n) * 0.5 + 0.5) : vec3(0.0);
        FragColor = vec4(clamp(vis, 0.0, 1.0), 1.0);
        return;
    }

    vec3 c = SanitizeColor(raw.rgb);

    if (u_DisplayMode == 1) {
        FragColor = vec4(clamp(c * max(u_Exposure, 0.0), 0.0, 1.0), 1.0);
        return;
    }
    if (u_DisplayMode == 2) {
        // Albedo G-buffer (already linear [0, 1]) -> sRGB
        FragColor = vec4(LinearToSRGB(clamp(c, 0.0, 1.0)), 1.0);
        return;
    }
    if (u_DisplayMode == 4) {
        // BVH traversal heatmap: .r holds raw BVH node+tri traversal cost (0..64+)
        float heat = clamp(log2(1.0 + max(c.r, 0.0)) / log2(1.0 + 48.0), 0.0, 1.0);
        FragColor = vec4(TurboHeatmap(heat), 1.0);
        return;
    }

    // Default (0 = ToneMapped, and safe fallback for out-of-range enum values)
    vec3 exposed = c * max(u_Exposure, 0.0);
    vec3 mapped = ACESFilmicToneMap(exposed);
    vec3 srgb = LinearToSRGB(mapped);
    FragColor = vec4(clamp(srgb, 0.0, 1.0), 1.0);
}

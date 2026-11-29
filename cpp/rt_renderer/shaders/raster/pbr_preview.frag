#version 460 core

#define RT_USE_CAMERA_UBO
#define RT_USE_RASTER_OBJECT_UBO
#include "../common/gpu_structs.glsl"

in vec3 vWorldPos;
in vec3 vWorldNormal;
in vec2 vTexUV;

uniform vec4 u_AlbedoRoughness;   // .rgb = albedo, .a = roughness
uniform vec4 u_EmissionStrength;  // .rgb = emissionColor, .a = emissionStrength
uniform vec4 u_PBRParams;         // .x = metallic, .y = ior, .z = transmission, .w = hasAlbedoTex
uniform vec4 u_SkyZenithIntensity;
uniform vec4 u_SkyHorizonType;    // .w = envType (0 = sky, 1 = solid)
uniform vec4 u_GroundColor;
uniform vec4 u_KeyLightPosInt;    // .xyz = lightPos, .w = intensity
uniform vec4 u_KeyLightColor;     // .rgb = color
uniform sampler2D u_AlbedoTex;

layout(location = 0) out vec4 FragColor;

const float PI = 3.14159265359;

float DistributionGGX(float NdotH, float alpha) {
    float a2 = alpha * alpha;
    float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-6);
}

float GeometrySchlickGGX(float NdotV, float k) {
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-6);
}

vec3 FresnelSchlick(float cosTheta, vec3 F0) {
    float x = clamp(1.0 - cosTheta, 0.0, 1.0);
    float x2 = x * x;
    return F0 + (1.0 - F0) * (x2 * x2 * x);
}

vec3 EvalDirectLight(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, float roughness, float metallic, vec3 F0) {
    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 1e-4);
    if (NdotL <= 0.0) {
        return vec3(0.0);
    }
    vec3 H = normalize(V + L);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);

    float alpha = max(roughness * roughness, 0.002);
    float D = DistributionGGX(NdotH, alpha);
    float k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    float G = GeometrySchlickGGX(NdotV, k) * GeometrySchlickGGX(NdotL, k);
    vec3 F = FresnelSchlick(VdotH, F0);

    vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-5);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    vec3 diff = kD * albedo / PI;
    return (diff + spec) * radiance * NdotL;
}

void main() {
    // Reference u_Object.objectMeta so std140 UBO stays active for introspection
    float metaKeep = float(u_Object.objectMeta.x & 1u) * 0.0;

    vec3 N = normalize(vWorldNormal);
    if (!gl_FrontFacing) {
        N = -N;
    }
    vec3 V = normalize(u_Camera.position_fov.xyz - vWorldPos);

    vec3 albedo = u_AlbedoRoughness.rgb;
    if (u_PBRParams.w > 0.5) {
        albedo *= texture(u_AlbedoTex, vTexUV).rgb;
    }
    float roughness = clamp(u_AlbedoRoughness.a, 0.04, 1.0);
    float metallic = clamp(u_PBRParams.x, 0.0, 1.0);
    float ior = max(u_PBRParams.y, 1.01);
    float transmission = clamp(u_PBRParams.z, 0.0, 1.0);

    float f0Diel = (1.0 - ior) / (1.0 + ior);
    vec3 F0 = mix(vec3(f0Diel * f0Diel), albedo, metallic);

    // Key point/area proxy light
    vec3 toLight = u_KeyLightPosInt.xyz - vWorldPos;
    float distSq = max(dot(toLight, toLight), 0.25);
    vec3 Lkey = normalize(toLight);
    vec3 keyRad = u_KeyLightColor.rgb * (u_KeyLightPosInt.w / (1.0 + 0.12 * distSq));

    // Soft fill directional light from upper front-left
    vec3 Lfill = normalize(vec3(0.45, 0.80, 0.40));
    vec3 fillRad = mix(u_SkyHorizonType.rgb, u_SkyZenithIntensity.rgb, 0.5) * max(u_SkyZenithIntensity.a, 0.35) * 0.85;

    vec3 color = EvalDirectLight(N, V, Lkey, keyRad, albedo, roughness, metallic, F0);
    color += EvalDirectLight(N, V, Lfill, fillRad, albedo, roughness, metallic, F0);

    // Hemisphere sky-ground ambient IBL approximation
    float hemi = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 skyAmb = mix(u_GroundColor.rgb, mix(u_SkyHorizonType.rgb, u_SkyZenithIntensity.rgb, 0.45), hemi);
    float envInt = max(u_SkyZenithIntensity.a, 0.25);
    vec3 F_amb = FresnelSchlick(max(dot(N, V), 0.0), F0);
    vec3 kD_amb = (vec3(1.0) - F_amb) * (1.0 - metallic);
    color += (kD_amb * albedo * 0.35 + F_amb * 0.25 * (1.0 - 0.6 * roughness)) * skyAmb * envInt;

    // Subtle rim highlight for transmissive/ghost surfaces in raster preview
    if (transmission > 0.05) {
        float rim = pow(1.0 - max(dot(N, V), 0.0), 2.2);
        color = mix(color, color * 0.45 + albedo * (0.35 + 0.9 * rim), transmission * 0.75);
    }

    // Emissive contribution
    color += u_EmissionStrength.rgb * u_EmissionStrength.a;
    color += vec3(metaKeep);

    FragColor = vec4(max(color, vec3(0.0)), 1.0);
}

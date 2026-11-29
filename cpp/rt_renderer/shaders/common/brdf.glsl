#pragma once

#include "gpu_structs.glsl"
#include "random.glsl"

struct BSDFSample {
    vec3 dir;
    vec3 weight;
    float pdf;
    bool isDelta;
};

float D_GGX(float NdotH, float alpha) {
    float a2 = alpha * alpha;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / max(RT_PI * denom * denom, 1e-12);
}

float Vis_SmithGGX(float NdotV, float NdotL, float alpha) {
    float a2 = alpha * alpha;
    float gv = NdotL * sqrt(max(0.0, NdotV * NdotV * (1.0 - a2) + a2));
    float gl = NdotV * sqrt(max(0.0, NdotL * NdotL * (1.0 - a2) + a2));
    return 0.5 / max(gv + gl, 1e-7);
}

float G1_GGX(float NdotW, float alpha) {
    float cosW = clamp(NdotW, 0.0, 1.0);
    if (cosW <= 1e-6) {
        return 0.0;
    }
    float a2 = alpha * alpha;
    return (2.0 * cosW) / (cosW + sqrt(a2 + (1.0 - a2) * cosW * cosW));
}

float SmithG2OverG1_GGX(float NdotV, float NdotL, float alpha) {
    float cosV = clamp(NdotV, 0.0, 1.0);
    float cosL = clamp(NdotL, 0.0, 1.0);
    if (cosL <= 1e-6) {
        return 0.0;
    }
    float a2 = alpha * alpha;
    float termV = sqrt(a2 + (1.0 - a2) * cosV * cosV);
    float termL = sqrt(a2 + (1.0 - a2) * cosL * cosL);
    float denom = max(cosL * termV + cosV * termL, 1e-7);
    return clamp((cosL * (cosV + termV)) / denom, 0.0, 1.0);
}

vec3 FresnelSchlick(float cosTheta, vec3 F0) {
    float x = clamp(1.0 - cosTheta, 0.0, 1.0);
    float x2 = x * x;
    return F0 + (1.0 - F0) * (x2 * x2 * x);
}

float DielectricFresnelSchlick(float cosTheta, float ior) {
    float r0 = (1.0 - ior) / max(1.0 + ior, 1e-4);
    r0 = r0 * r0;
    float x = clamp(1.0 - cosTheta, 0.0, 1.0);
    float x2 = x * x;
    return r0 + (1.0 - r0) * (x2 * x2 * x);
}

float ComputeSpecProb(MaterialGPU mat, float NdotV) {
    float metallic = clamp(mat.pbrParams.x, 0.0, 1.0);
    if (metallic >= 0.999) {
        return 1.0;
    }
    vec3 albedo = clamp(mat.albedo_roughness.rgb, vec3(0.0), vec3(1.0));
    float ior = max(mat.pbrParams.y, 1.0001);
    float f0Diel = (1.0 - ior) / (1.0 + ior);
    vec3 F0 = mix(vec3(f0Diel * f0Diel), albedo, metallic);
    vec3 F_view = FresnelSchlick(clamp(NdotV, 0.0, 1.0), F0);

    float lumS = dot(F_view, vec3(0.2126, 0.7152, 0.0722));
    float lumD = (1.0 - metallic) * dot((vec3(1.0) - F_view) * albedo, vec3(0.2126, 0.7152, 0.0722));
    float total = lumS + lumD;
    if (total <= 1e-6) {
        return 0.5;
    }
    return clamp(lumS / total, 0.02, 0.98);
}

bool IsDeltaSurface(MaterialGPU mat) {
    float roughness = clamp(mat.albedo_roughness.a, 0.0, 1.0);
    float metallic = clamp(mat.pbrParams.x, 0.0, 1.0);
    float transmission = clamp(mat.pbrParams.z, 0.0, 1.0);
    if (transmission >= 0.999) {
        return true;
    }
    if (metallic > 0.95 && roughness <= 0.02) {
        return true;
    }
    return false;
}

vec3 EvalDiffuseLobe(vec3 albedo, float roughness, vec3 N, vec3 V, vec3 L, bool enableOrenNayar) {
    if (!enableOrenNayar || roughness <= 1e-4) {
        return albedo * RT_INV_PI;
    }

    float NdotL = clamp(dot(N, L), 0.0, 1.0);
    float NdotV = clamp(dot(N, V), 0.0, 1.0);
    float sigma = roughness * (RT_PI * 0.5);
    float sigma2 = sigma * sigma;
    float A = 1.0 - 0.5 * (sigma2 / (sigma2 + 0.33));
    float B = 0.45 * (sigma2 / (sigma2 + 0.09));

    float sinThetaI = sqrt(max(0.0, 1.0 - NdotL * NdotL));
    float sinThetaO = sqrt(max(0.0, 1.0 - NdotV * NdotV));
    float cosPhiDiff = 0.0;
    if (sinThetaI > 1e-4 && sinThetaO > 1e-4) {
        vec3 lProj = normalize(L - N * NdotL);
        vec3 vProj = normalize(V - N * NdotV);
        cosPhiDiff = max(0.0, dot(lProj, vProj));
    }

    float maxCos = max(max(NdotL, NdotV), 1e-4);
    float sinAlphaTanBeta = (sinThetaI * sinThetaO) / maxCos;
    return albedo * RT_INV_PI * (A + B * cosPhiDiff * sinAlphaTanBeta);
}

vec3 EvalBSDF(MaterialGPU mat, vec3 N, vec3 V, vec3 L, bool enableOrenNayar) {
    float NdotL = dot(N, L);
    float NdotV = dot(N, V);
    if (NdotL <= 1e-5 || NdotV <= 1e-5) {
        return vec3(0.0);
    }

    float transmission = clamp(mat.pbrParams.z, 0.0, 1.0);
    float opaqueWeight = 1.0 - transmission;
    if (opaqueWeight <= 1e-5) {
        return vec3(0.0);
    }

    vec3 albedo = clamp(mat.albedo_roughness.rgb, vec3(0.0), vec3(1.0));
    float roughness = clamp(mat.albedo_roughness.a, 0.0, 1.0);
    float metallic = clamp(mat.pbrParams.x, 0.0, 1.0);
    float ior = max(mat.pbrParams.y, 1.0001);
    float alpha = max(roughness * roughness, 1e-4);

    vec3 H = normalize(V + L);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);

    float f0Diel = (1.0 - ior) / (1.0 + ior);
    f0Diel = f0Diel * f0Diel;
    vec3 F0 = mix(vec3(f0Diel), albedo, metallic);
    vec3 F = FresnelSchlick(VdotH, F0);

    float D = D_GGX(NdotH, alpha);
    float Vis = Vis_SmithGGX(NdotV, NdotL, alpha);
    vec3 specular = D * Vis * F;

    vec3 F_view = FresnelSchlick(NdotV, F0);
    vec3 kD = (1.0 - metallic) * (vec3(1.0) - F_view);
    vec3 diffuse = kD * EvalDiffuseLobe(albedo, roughness, N, V, L, enableOrenNayar);

    return opaqueWeight * (diffuse + specular);
}

float EvalBSDFPdf(MaterialGPU mat, vec3 N, vec3 V, vec3 L) {
    float NdotL = dot(N, L);
    float NdotV = dot(N, V);
    if (NdotL <= 1e-5 || NdotV <= 1e-5) {
        return 0.0;
    }

    float transmission = clamp(mat.pbrParams.z, 0.0, 1.0);
    if (transmission > 0.999) {
        return 0.0;
    }

    float roughness = clamp(mat.albedo_roughness.a, 0.0, 1.0);
    float alpha = max(roughness * roughness, 1e-4);
    float specProb = ComputeSpecProb(mat, NdotV);

    vec3 H = normalize(V + L);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 1e-5);

    float D = D_GGX(NdotH, alpha);
    float G1V = G1_GGX(NdotV, alpha);
    float pdfSpec = (D * G1V) / (4.0 * max(NdotV, 1e-5));
    float pdfDiff = NdotL * RT_INV_PI;

    return (1.0 - transmission) * (specProb * pdfSpec + (1.0 - specProb) * pdfDiff);
}

vec3 SampleGGXHalfVector(vec2 xi, vec3 N, float alpha) {
    float phi = RT_TWO_PI * xi.x;
    float a2 = alpha * alpha;
    float cosTheta = sqrt(max(0.0, (1.0 - xi.y) / max(1.0 + (a2 - 1.0) * xi.y, 1e-7)));
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));

    vec3 tangent;
    vec3 bitangent;
    BuildONB(N, tangent, bitangent);

    return normalize(
        tangent * (cos(phi) * sinTheta) +
        bitangent * (sin(phi) * sinTheta) +
        N * cosTheta);
}

vec3 SampleGGXVNDF(vec2 xi, vec3 N, vec3 V, float alpha) {
    vec3 tangent;
    vec3 bitangent;
    BuildONB(N, tangent, bitangent);

    vec3 Ve = vec3(dot(V, tangent), dot(V, bitangent), max(dot(V, N), 1e-5));
    vec3 Vh = normalize(vec3(alpha * Ve.x, alpha * Ve.y, Ve.z));

    float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    vec3 T1 = (lensq > 1e-12) ? (vec3(-Vh.y, Vh.x, 0.0) * inversesqrt(lensq)) : vec3(1.0, 0.0, 0.0);
    vec3 T2 = cross(Vh, T1);

    float r = sqrt(clamp(xi.x, 0.0, 1.0));
    float phi = RT_TWO_PI * xi.y;
    float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    float s = 0.5 * (1.0 + Vh.z);
    t2 = (1.0 - s) * sqrt(max(0.0, 1.0 - t1 * t1)) + s * t2;

    vec3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
    vec3 Ne = normalize(vec3(alpha * Nh.x, alpha * Nh.y, max(0.0, Nh.z)));
    return normalize(tangent * Ne.x + bitangent * Ne.y + N * Ne.z);
}

BSDFSample SampleBSDF(
    MaterialGPU mat,
    vec3 N,
    vec3 V,
    bool frontFace,
    bool enableOrenNayar,
    inout uint rngState)
{
    BSDFSample bsdfSample;
    bsdfSample.dir = N;
    bsdfSample.weight = vec3(0.0);
    bsdfSample.pdf = 0.0;
    bsdfSample.isDelta = false;

    vec3 albedo = clamp(mat.albedo_roughness.rgb, vec3(0.0), vec3(1.0));
    float roughness = clamp(mat.albedo_roughness.a, 0.0, 1.0);
    float metallic = clamp(mat.pbrParams.x, 0.0, 1.0);
    float ior = max(mat.pbrParams.y, 1.0001);
    float transmission = clamp(mat.pbrParams.z, 0.0, 1.0);

    // Stochastic selection between transmissive dielectric lobe and opaque lobe
    if (transmission > 0.0 && (transmission >= 0.999 || RandFloat(rngState) < transmission)) {
        float eta = frontFace ? (1.0 / ior) : ior;
        bool smoothGlass = (roughness <= 0.05);
        float alpha = max(roughness * roughness, 1e-4);
        float NdotV = max(dot(N, V), 1e-5);
        vec3 H = smoothGlass ? N : SampleGGXVNDF(RandFloat2(rngState), N, V, alpha);
        if (dot(V, H) < 0.0) {
            H = -H;
        }

        float cosThetaI = clamp(dot(V, H), 0.0, 1.0);
        float sin2ThetaT = eta * eta * max(0.0, 1.0 - cosThetaI * cosThetaI);

        bool tir = (sin2ThetaT >= 1.0);
        float Fr = 1.0;
        if (!tir) {
            float cosThetaT = sqrt(1.0 - sin2ThetaT);
            float cosFresnel = frontFace ? cosThetaI : cosThetaT;
            Fr = DielectricFresnelSchlick(cosFresnel, ior);
        }

        // Transmission lobe is not evaluated by NEE, so skip MIS against zero NEE BTDF
        bsdfSample.isDelta = true;
        bsdfSample.pdf = 1.0;

        if (tir || RandFloat(rngState) < Fr) {
            vec3 L = normalize(reflect(-V, H));
            if (smoothGlass) {
                bsdfSample.dir = L;
                bsdfSample.weight = vec3(1.0);
            } else {
                float NdotL = dot(N, L);
                if (NdotL <= 1e-5) {
                    bsdfSample.weight = vec3(0.0);
                    bsdfSample.pdf = 0.0;
                    return bsdfSample;
                }
                bsdfSample.dir = L;
                bsdfSample.weight = vec3(SmithG2OverG1_GGX(NdotV, NdotL, alpha));
            }
        } else {
            vec3 refracted = refract(-V, H, eta);
            if (dot(refracted, refracted) < 1e-8) {
                vec3 L = normalize(reflect(-V, H));
                if (smoothGlass) {
                    bsdfSample.dir = L;
                    bsdfSample.weight = vec3(1.0);
                } else {
                    float NdotL = dot(N, L);
                    if (NdotL <= 1e-5) {
                        bsdfSample.weight = vec3(0.0);
                        bsdfSample.pdf = 0.0;
                        return bsdfSample;
                    }
                    bsdfSample.dir = L;
                    bsdfSample.weight = vec3(SmithG2OverG1_GGX(NdotV, NdotL, alpha));
                }
            } else {
                vec3 L = normalize(refracted);
                vec3 tint = frontFace ? albedo : vec3(1.0);
                if (smoothGlass) {
                    bsdfSample.dir = L;
                    bsdfSample.weight = tint;
                } else {
                    float negNdotL = -dot(N, L);
                    if (negNdotL <= 1e-5) {
                        bsdfSample.weight = vec3(0.0);
                        bsdfSample.pdf = 0.0;
                        return bsdfSample;
                    }
                    bsdfSample.dir = L;
                    bsdfSample.weight = tint * G1_GGX(negNdotL, alpha);
                }
            }
        }
        return bsdfSample;
    }

    // Smooth metallic mirror fast-path
    if (metallic > 0.95 && roughness <= 0.02) {
        float NdotV = max(dot(N, V), 1e-5);
        float f0Diel = (1.0 - ior) / (1.0 + ior);
        vec3 F0 = mix(vec3(f0Diel * f0Diel), albedo, metallic);
        bsdfSample.dir = normalize(reflect(-V, N));
        bsdfSample.weight = FresnelSchlick(NdotV, F0);
        bsdfSample.pdf = 1.0;
        bsdfSample.isDelta = true;
        return bsdfSample;
    }

    float alpha = max(roughness * roughness, 1e-4);
    float NdotV_sample = max(dot(N, V), 1e-5);
    float specProb = ComputeSpecProb(mat, NdotV_sample);
    float lobeChoice = RandFloat(rngState);
    vec2 xi = RandFloat2(rngState);

    vec3 L;
    if (lobeChoice < specProb) {
        vec3 H = SampleGGXVNDF(xi, N, V, alpha);
        L = reflect(-V, H);
    } else {
        float dummyPdf;
        L = SampleCosineHemisphere(xi, N, dummyPdf);
    }

    float NdotL = dot(N, L);
    if (NdotL <= 1e-5) {
        return bsdfSample;
    }

    float pdf = EvalBSDFPdf(mat, N, V, L);
    if (pdf <= 1e-7) {
        return bsdfSample;
    }

    vec3 f = EvalBSDF(mat, N, V, L, enableOrenNayar);
    bsdfSample.dir = normalize(L);
    bsdfSample.pdf = pdf;
    bsdfSample.weight = f * NdotL / pdf;
    bsdfSample.isDelta = false;
    return bsdfSample;
}

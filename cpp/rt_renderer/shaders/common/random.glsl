#pragma once

const float RT_PI     = 3.14159265358979323846;
const float RT_TWO_PI = 6.28318530717958647692;
const float RT_INV_PI = 0.31830988618379067154;

uint PCGHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

uint PCGNext(inout uint rngState) {
    rngState = rngState * 747796405u + 2891336453u;
    uint word = ((rngState >> ((rngState >> 28u) + 4u)) ^ rngState) * 277803737u;
    return (word >> 22u) ^ word;
}

float RandFloat(inout uint rngState) {
    return float(PCGNext(rngState) >> 8u) * (1.0 / 16777216.0);
}

vec2 RandFloat2(inout uint rngState) {
    return vec2(RandFloat(rngState), RandFloat(rngState));
}

void BuildONB(vec3 n, out vec3 tangent, out vec3 bitangent) {
    float s = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float b = n.x * n.y * a;
    tangent = vec3(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    bitangent = vec3(b, s + n.y * n.y * a, -n.y);
}

vec3 SampleCosineHemisphere(vec2 xi, vec3 n, out float pdf) {
    float phi = RT_TWO_PI * xi.x;
    float cosTheta = sqrt(max(0.0, 1.0 - xi.y));
    float sinTheta = sqrt(max(0.0, xi.y));

    vec3 localDir = vec3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
    vec3 tangent;
    vec3 bitangent;
    BuildONB(n, tangent, bitangent);

    pdf = cosTheta * RT_INV_PI;
    return normalize(tangent * localDir.x + bitangent * localDir.y + n * localDir.z);
}

float PowerHeuristic(float pdfA, float pdfB) {
    float a2 = pdfA * pdfA;
    float b2 = pdfB * pdfB;
    return a2 / max(a2 + b2, 1e-12);
}

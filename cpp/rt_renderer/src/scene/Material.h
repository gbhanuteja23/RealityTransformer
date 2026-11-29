#pragma once

#include <glm/vec3.hpp>

#include <cstdint>
#include <string>

namespace RealityTransformer {

namespace MaterialFlags {
inline constexpr uint32_t None                    = 0u;
inline constexpr uint32_t DoubleSided             = 1u << 0;
inline constexpr uint32_t AlphaCutout             = 1u << 1;
inline constexpr uint32_t HasAlbedoTexture        = 1u << 2;
inline constexpr uint32_t HasNormalTexture        = 1u << 3;
inline constexpr uint32_t HasMetallicRoughnessTex = 1u << 4;
inline constexpr uint32_t HasEmissiveTexture      = 1u << 5;
} // namespace MaterialFlags

struct Material {
    std::string name = "DefaultMaterial";

    glm::vec3 albedo{ 0.8f, 0.8f, 0.8f };
    float roughness = 0.5f;
    float metallic = 0.0f;
    float ior = 1.5f;
    float transmission = 0.0f;

    glm::vec3 emissionColor{ 0.0f, 0.0f, 0.0f };
    float emissionStrength = 0.0f;
    float absorptionDensity = 0.0f;

    std::string albedoTexturePath;
    std::string normalTexturePath;
    std::string metallicRoughnessTexturePath;
    std::string emissiveTexturePath;

    int32_t albedoTextureIndex = -1;
    int32_t normalTextureIndex = -1;
    int32_t metallicRoughnessTextureIndex = -1;
    int32_t emissiveTextureIndex = -1;

    uint32_t flags = MaterialFlags::None;

    bool IsEmissive() const noexcept {
        return emissionStrength > 0.0f &&
               (emissionColor.r > 0.0f || emissionColor.g > 0.0f || emissionColor.b > 0.0f);
    }
};

} // namespace RealityTransformer

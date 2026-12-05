#pragma once

#include "rt_usd/usd_types.hpp"

#include <filesystem>
#include <string>
#include <string_view>

namespace rt::usd {

struct UsdaResult {
    bool success = false;
    std::string error;
};

// Parse flattened OpenUSD ASCII (#usda 1.0) text into a UsdStage.
// Logs warnings into outStage.warnings for unsupported composition arcs
// (references, payload, subLayers, variantSets, over) and rejects binary PXR-USDC cleanly.
UsdaResult ParseUsdaString(std::string_view usdaText, UsdStage& outStage);

// Load a flattened .usda file from disk.
UsdaResult LoadUsdaFile(const std::filesystem::path& path, UsdStage& outStage);

// Serialize a UsdStage into valid OpenUSD ASCII (#usda 1.0) with spec-compliant
// MaterialBindingAPI, UsdPreviewSurface, outputs:surface.connect, and PhysicsMaterialAPI.
std::string SerializeUsdaString(const UsdStage& stage);

// Write a UsdStage to a .usda file on disk.
UsdaResult SaveUsdaFile(const UsdStage& stage, const std::filesystem::path& path);

} // namespace rt::usd

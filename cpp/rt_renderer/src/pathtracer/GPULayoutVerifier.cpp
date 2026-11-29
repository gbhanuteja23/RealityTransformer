#include "pathtracer/GPULayoutVerifier.h"

#include "core/Logger.h"
#include "pathtracer/GPUStructs.h"
#include "rhi/ComputeShader.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace RealityTransformer {

namespace {

struct ExpectedMember {
    const char* name;
    GLint offset;
};

struct ExpectedSSBOBlock {
    const char* blockName;
    GLint binding;
    GLint expectedStride;
    const ExpectedMember* members;
    size_t memberCount;
};

struct ExpectedUBOBlock {
    const char* blockName;
    GLint binding;
    GLint expectedSizeBytes;
    const ExpectedMember* members;
    size_t memberCount;
};

constexpr std::array<ExpectedMember, 2> kBVHMembers = {{
    { "nodes.minLeft",  static_cast<GLint>(offsetof(BVHNodeGPU, minLeft)) },
    { "nodes.maxCount", static_cast<GLint>(offsetof(BVHNodeGPU, maxCount)) }
}};

constexpr std::array<ExpectedMember, 7> kTriangleMembers = {{
    { "triangles.v0_u0", static_cast<GLint>(offsetof(TriangleGPU, v0_u0)) },
    { "triangles.v1_v0", static_cast<GLint>(offsetof(TriangleGPU, v1_v0)) },
    { "triangles.v2_u1", static_cast<GLint>(offsetof(TriangleGPU, v2_u1)) },
    { "triangles.n0_v1", static_cast<GLint>(offsetof(TriangleGPU, n0_v1)) },
    { "triangles.n1_u2", static_cast<GLint>(offsetof(TriangleGPU, n1_u2)) },
    { "triangles.n2_v2", static_cast<GLint>(offsetof(TriangleGPU, n2_v2)) },
    { "triangles.meta",  static_cast<GLint>(offsetof(TriangleGPU, meta)) }
}};

constexpr std::array<ExpectedMember, 4> kMaterialMembers = {{
    { "materials.albedo_roughness",  static_cast<GLint>(offsetof(MaterialGPU, albedo_roughness)) },
    { "materials.emission_strength", static_cast<GLint>(offsetof(MaterialGPU, emission_strength)) },
    { "materials.pbrParams",         static_cast<GLint>(offsetof(MaterialGPU, pbrParams)) },
    { "materials.texIndices_flags",  static_cast<GLint>(offsetof(MaterialGPU, texIndices_flags)) }
}};

constexpr std::array<ExpectedMember, 4> kLightMembers = {{
    { "lights.v0_area",      static_cast<GLint>(offsetof(LightGPU, v0_area)) },
    { "lights.edge1_type",   static_cast<GLint>(offsetof(LightGPU, edge1_type)) },
    { "lights.edge2_pad",    static_cast<GLint>(offsetof(LightGPU, edge2_pad)) },
    { "lights.emission_pdf", static_cast<GLint>(offsetof(LightGPU, emission_pdf)) }
}};

constexpr std::array<ExpectedSSBOBlock, 4> kSSBOBlocks = {{
    { "BVHBuffer",      0, static_cast<GLint>(sizeof(BVHNodeGPU)),  kBVHMembers.data(),      kBVHMembers.size() },
    { "TriangleBuffer", 1, static_cast<GLint>(sizeof(TriangleGPU)), kTriangleMembers.data(), kTriangleMembers.size() },
    { "MaterialBuffer", 2, static_cast<GLint>(sizeof(MaterialGPU)), kMaterialMembers.data(), kMaterialMembers.size() },
    { "LightBuffer",    3, static_cast<GLint>(sizeof(LightGPU)),    kLightMembers.data(),    kLightMembers.size() }
}};

constexpr std::array<ExpectedMember, 6> kCameraUBOMembers = {{
    { "view",                static_cast<GLint>(offsetof(CameraUBO, view)) },
    { "projection",          static_cast<GLint>(offsetof(CameraUBO, projection)) },
    { "invView",             static_cast<GLint>(offsetof(CameraUBO, invView)) },
    { "invProjection",       static_cast<GLint>(offsetof(CameraUBO, invProjection)) },
    { "position_fov",        static_cast<GLint>(offsetof(CameraUBO, position_fov)) },
    { "near_far_aspect_pad", static_cast<GLint>(offsetof(CameraUBO, near_far_aspect_pad)) }
}};

constexpr std::array<ExpectedMember, 5> kPathTracerUBOMembers = {{
    { "dims_sample",         static_cast<GLint>(offsetof(PathTracerParamsUBO, dims_sample)) },
    { "config",              static_cast<GLint>(offsetof(PathTracerParamsUBO, config)) },
    { "sceneCounts",         static_cast<GLint>(offsetof(PathTracerParamsUBO, sceneCounts)) },
    { "skyZenith_intensity", static_cast<GLint>(offsetof(PathTracerParamsUBO, skyZenith_intensity)) },
    { "skyHorizon_pad",      static_cast<GLint>(offsetof(PathTracerParamsUBO, skyHorizon_pad)) }
}};

constexpr std::array<ExpectedMember, 2> kDenoiserUBOMembers = {{
    { "dims_step", static_cast<GLint>(offsetof(DenoiserParamsUBO, dims_step)) },
    { "phiParams", static_cast<GLint>(offsetof(DenoiserParamsUBO, phiParams)) }
}};

constexpr std::array<ExpectedMember, 3> kRasterObjectUBOMembers = {{
    { "model",        static_cast<GLint>(offsetof(RasterObjectUBO, model)) },
    { "normalMatrix", static_cast<GLint>(offsetof(RasterObjectUBO, normalMatrix)) },
    { "objectMeta",   static_cast<GLint>(offsetof(RasterObjectUBO, objectMeta)) }
}};

constexpr std::array<ExpectedUBOBlock, 4> kUBOBlocks = {{
    { "CameraUBO",           0, static_cast<GLint>(sizeof(CameraUBO)),           kCameraUBOMembers.data(),       kCameraUBOMembers.size() },
    { "PathTracerParamsUBO", 1, static_cast<GLint>(sizeof(PathTracerParamsUBO)), kPathTracerUBOMembers.data(),   kPathTracerUBOMembers.size() },
    { "DenoiserParamsUBO",   2, static_cast<GLint>(sizeof(DenoiserParamsUBO)),   kDenoiserUBOMembers.data(),     kDenoiserUBOMembers.size() },
    { "RasterObjectUBO",     3, static_cast<GLint>(sizeof(RasterObjectUBO)),     kRasterObjectUBOMembers.data(), kRasterObjectUBOMembers.size() }
}};

bool IsValidLinkedProgram(GLuint program) {
    if (program == 0 || glIsProgram(program) != GL_TRUE) {
        return false;
    }
    GLint linked = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    return linked == GL_TRUE;
}

std::string NormalizeSSBOName(std::string name, std::string_view blockName) {
    if (name.size() > blockName.size() + 1 &&
        name.compare(0, blockName.size(), blockName) == 0 &&
        name[blockName.size()] == '.') {
        name.erase(0, blockName.size() + 1);
    }
    const size_t arrPos = name.find("[0]");
    if (arrPos != std::string::npos) {
        name.erase(arrPos, 3);
    }
    return name;
}

std::string NormalizeUBOName(std::string name, std::string_view blockName) {
    if (name.size() > blockName.size() + 1 &&
        name.compare(0, blockName.size(), blockName) == 0 &&
        name[blockName.size()] == '.') {
        name.erase(0, blockName.size() + 1);
    }
    return name;
}

std::string GetResourceName(GLuint program, GLenum iface, GLuint index) {
    const GLenum propNameLen = GL_NAME_LENGTH;
    GLint nameLen = 0;
    glGetProgramResourceiv(program, iface, index, 1, &propNameLen, 1, nullptr, &nameLen);
    if (nameLen <= 1) {
        return {};
    }
    std::string result(static_cast<size_t>(nameLen), '\0');
    GLsizei written = 0;
    glGetProgramResourceName(program, iface, index, nameLen, &written, result.data());
    if (written >= 0 && static_cast<size_t>(written) < result.size()) {
        result.resize(static_cast<size_t>(written));
    } else if (!result.empty() && result.back() == '\0') {
        result.pop_back();
    }
    return result;
}

bool VerifySSBOProgramImpl(GLuint program, bool requireAllBlocks, bool requireAllMembers) {
    if (!IsValidLinkedProgram(program)) {
        Logger::Warn("GPULayoutVerifier", "VerifySSBOProgram called with invalid or unlinked GL program.");
        return false;
    }

    GLint totalSSBOs = 0;
    glGetProgramInterfaceiv(program, GL_SHADER_STORAGE_BLOCK, GL_ACTIVE_RESOURCES, &totalSSBOs);
    if (totalSSBOs <= 0) {
        Logger::Error("GPULayoutVerifier", "Shader program has no active SSBO blocks.");
        return false;
    }

    size_t verifiedBlocks = 0;
    for (const ExpectedSSBOBlock& spec : kSSBOBlocks) {
        const GLuint blockIdx = glGetProgramResourceIndex(program, GL_SHADER_STORAGE_BLOCK, spec.blockName);
        if (blockIdx == GL_INVALID_INDEX) {
            if (requireAllBlocks) {
                Logger::Error("GPULayoutVerifier",
                              std::string("Missing required SSBO block: ") + spec.blockName);
                return false;
            }
            continue;
        }

        ++verifiedBlocks;

        const std::array<GLenum, 3> props = {
            GL_BUFFER_BINDING,
            GL_BUFFER_DATA_SIZE,
            GL_NUM_ACTIVE_VARIABLES
        };
        std::array<GLint, 3> values = { -1, -1, 0 };
        glGetProgramResourceiv(
            program,
            GL_SHADER_STORAGE_BLOCK,
            blockIdx,
            static_cast<GLsizei>(props.size()),
            props.data(),
            static_cast<GLsizei>(values.size()),
            nullptr,
            values.data());

        if (values[0] != spec.binding) {
            Logger::Error("GPULayoutVerifier",
                          std::string("SSBO binding mismatch on ") + spec.blockName +
                              ": expected " + std::to_string(spec.binding) +
                              ", got " + std::to_string(values[0]));
            return false;
        }

        if (values[1] < spec.expectedStride) {
            Logger::Error("GPULayoutVerifier",
                          std::string("SSBO buffer data size too small on ") + spec.blockName +
                              ": expected >= " + std::to_string(spec.expectedStride) +
                              ", got " + std::to_string(values[1]));
            return false;
        }

        const GLint numActive = values[2];
        if (numActive <= 0) {
            Logger::Error("GPULayoutVerifier",
                          std::string("SSBO block has zero active variables: ") + spec.blockName);
            return false;
        }

        std::vector<GLint> activeVars(static_cast<size_t>(numActive), 0);
        const GLenum propActive = GL_ACTIVE_VARIABLES;
        glGetProgramResourceiv(
            program,
            GL_SHADER_STORAGE_BLOCK,
            blockIdx,
            1,
            &propActive,
            numActive,
            nullptr,
            activeVars.data());

        std::unordered_set<std::string> seenMembers;
        for (const GLint varIdx : activeVars) {
            const std::string rawName = GetResourceName(program, GL_BUFFER_VARIABLE, static_cast<GLuint>(varIdx));
            const std::string normName = NormalizeSSBOName(rawName, spec.blockName);

            const ExpectedMember* matched = nullptr;
            for (size_t i = 0; i < spec.memberCount; ++i) {
                if (normName == spec.members[i].name) {
                    matched = &spec.members[i];
                    break;
                }
            }

            if (!matched) {
                Logger::Error("GPULayoutVerifier",
                              std::string("Unexpected/extra SSBO member in ") + spec.blockName +
                                  ": " + rawName + " (normalized: " + normName + ")");
                return false;
            }

            const std::array<GLenum, 2> varProps = {
                GL_OFFSET,
                GL_TOP_LEVEL_ARRAY_STRIDE
            };
            std::array<GLint, 2> varValues = { -1, -1 };
            glGetProgramResourceiv(
                program,
                GL_BUFFER_VARIABLE,
                static_cast<GLuint>(varIdx),
                static_cast<GLsizei>(varProps.size()),
                varProps.data(),
                static_cast<GLsizei>(varValues.size()),
                nullptr,
                varValues.data());

            if (varValues[0] != matched->offset) {
                Logger::Error("GPULayoutVerifier",
                              std::string("SSBO offset mismatch for ") + rawName +
                                  ": expected " + std::to_string(matched->offset) +
                                  ", got " + std::to_string(varValues[0]));
                return false;
            }

            if (varValues[1] != spec.expectedStride) {
                Logger::Error("GPULayoutVerifier",
                              std::string("SSBO GL_TOP_LEVEL_ARRAY_STRIDE mismatch for ") + rawName +
                                  ": expected " + std::to_string(spec.expectedStride) +
                                  ", got " + std::to_string(varValues[1]));
                return false;
            }

            seenMembers.insert(normName);
        }

        if (requireAllMembers && seenMembers.size() != spec.memberCount) {
            Logger::Error("GPULayoutVerifier",
                          std::string("SSBO block ") + spec.blockName +
                              " has stripped members: expected " + std::to_string(spec.memberCount) +
                              ", active " + std::to_string(seenMembers.size()));
            return false;
        }
    }

    if (verifiedBlocks == 0) {
        Logger::Error("GPULayoutVerifier", "Program contains none of the expected RealityTransformer SSBO blocks.");
        return false;
    }

    return true;
}

bool VerifyUBOProgramImpl(
    GLuint program,
    const std::vector<std::string_view>& requiredBlocks,
    bool requireAllMembers) {
    if (!IsValidLinkedProgram(program)) {
        Logger::Warn("GPULayoutVerifier", "VerifyUBOProgram called with invalid or unlinked GL program.");
        return false;
    }

    GLint totalUBOs = 0;
    glGetProgramInterfaceiv(program, GL_UNIFORM_BLOCK, GL_ACTIVE_RESOURCES, &totalUBOs);
    if (totalUBOs <= 0) {
        Logger::Error("GPULayoutVerifier", "Shader program has no active UBO blocks.");
        return false;
    }

    size_t verifiedBlocks = 0;
    for (const ExpectedUBOBlock& spec : kUBOBlocks) {
        const bool isRequired = std::find(
            requiredBlocks.begin(),
            requiredBlocks.end(),
            std::string_view(spec.blockName)) != requiredBlocks.end();

        const GLuint blockIdx = glGetProgramResourceIndex(program, GL_UNIFORM_BLOCK, spec.blockName);
        if (blockIdx == GL_INVALID_INDEX) {
            if (isRequired) {
                Logger::Error("GPULayoutVerifier",
                              std::string("Missing required UBO block: ") + spec.blockName);
                return false;
            }
            continue;
        }

        ++verifiedBlocks;

        const std::array<GLenum, 3> props = {
            GL_BUFFER_BINDING,
            GL_BUFFER_DATA_SIZE,
            GL_NUM_ACTIVE_VARIABLES
        };
        std::array<GLint, 3> values = { -1, -1, 0 };
        glGetProgramResourceiv(
            program,
            GL_UNIFORM_BLOCK,
            blockIdx,
            static_cast<GLsizei>(props.size()),
            props.data(),
            static_cast<GLsizei>(values.size()),
            nullptr,
            values.data());

        if (values[0] != spec.binding) {
            Logger::Error("GPULayoutVerifier",
                          std::string("UBO binding mismatch on ") + spec.blockName +
                              ": expected " + std::to_string(spec.binding) +
                              ", got " + std::to_string(values[0]));
            return false;
        }

        if (values[1] != spec.expectedSizeBytes) {
            Logger::Error("GPULayoutVerifier",
                          std::string("UBO GL_BUFFER_DATA_SIZE mismatch on ") + spec.blockName +
                              ": expected " + std::to_string(spec.expectedSizeBytes) +
                              ", got " + std::to_string(values[1]));
            return false;
        }

        const GLint numActive = values[2];
        if (numActive <= 0) {
            Logger::Error("GPULayoutVerifier",
                          std::string("UBO block has zero active variables: ") + spec.blockName);
            return false;
        }

        std::vector<GLint> activeVars(static_cast<size_t>(numActive), 0);
        const GLenum propActive = GL_ACTIVE_VARIABLES;
        glGetProgramResourceiv(
            program,
            GL_UNIFORM_BLOCK,
            blockIdx,
            1,
            &propActive,
            numActive,
            nullptr,
            activeVars.data());

        std::unordered_set<std::string> seenMembers;
        for (const GLint varIdx : activeVars) {
            const std::string rawName = GetResourceName(program, GL_UNIFORM, static_cast<GLuint>(varIdx));
            const std::string normName = NormalizeUBOName(rawName, spec.blockName);

            const ExpectedMember* matched = nullptr;
            for (size_t i = 0; i < spec.memberCount; ++i) {
                if (normName == spec.members[i].name) {
                    matched = &spec.members[i];
                    break;
                }
            }

            if (!matched) {
                Logger::Error("GPULayoutVerifier",
                              std::string("Unexpected/extra UBO member in ") + spec.blockName +
                                  ": " + rawName + " (normalized: " + normName + ")");
                return false;
            }

            const GLenum propOffset = GL_OFFSET;
            GLint offset = -1;
            glGetProgramResourceiv(
                program,
                GL_UNIFORM,
                static_cast<GLuint>(varIdx),
                1,
                &propOffset,
                1,
                nullptr,
                &offset);

            if (offset != matched->offset) {
                Logger::Error("GPULayoutVerifier",
                              std::string("UBO offset mismatch for ") + rawName +
                                  ": expected " + std::to_string(matched->offset) +
                                  ", got " + std::to_string(offset));
                return false;
            }

            seenMembers.insert(normName);
        }

        if (requireAllMembers && seenMembers.size() != spec.memberCount) {
            Logger::Error("GPULayoutVerifier",
                          std::string("UBO block ") + spec.blockName +
                              " has stripped members: expected " + std::to_string(spec.memberCount) +
                              ", active " + std::to_string(seenMembers.size()));
            return false;
        }
    }

    if (verifiedBlocks == 0) {
        Logger::Error("GPULayoutVerifier", "Program contains none of the expected RealityTransformer UBO blocks.");
        return false;
    }

    return true;
}

std::optional<ComputeShader> CompileLayoutProbeShader(const std::filesystem::path& shadersDir) {
    ShaderPreprocessOptions opts;
    opts.includeDirs = { shadersDir, shadersDir / "common" };
    opts.defines = {
        { "RT_USE_SSBO_BUFFERS", "1" },
        { "RT_USE_CAMERA_UBO", "1" },
        { "RT_USE_PATHTRACER_UBO", "1" },
        { "RT_USE_DENOISER_UBO", "1" },
        { "RT_USE_RASTER_OBJECT_UBO", "1" }
    };

    const char* probeSource = R"(#version 460 core
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

#include "gpu_structs.glsl"

layout(std430, binding = 4) writeonly buffer LayoutProbeOut {
    vec4 probeResult[];
};

void main() {
    uint idx = gl_GlobalInvocationID.x;
    BVHNodeGPU n = nodes[idx];
    TriangleGPU t = triangles[idx];
    MaterialGPU m = materials[idx];
    LightGPU l = lights[idx];

    vec4 acc = vec4(0.0);
    acc += n.minLeft + n.maxCount;
    acc += t.v0_u0 + t.v1_v0 + t.v2_u1 + t.n0_v1 + t.n1_u2 + t.n2_v2 + vec4(t.meta);
    acc += m.albedo_roughness + m.emission_strength + m.pbrParams + vec4(m.texIndices_flags);
    acc += l.v0_area + l.edge1_type + l.edge2_pad + l.emission_pdf;

    acc += u_Camera.view[0] + u_Camera.projection[0] + u_Camera.invView[0] + u_Camera.invProjection[0];
    acc += u_Camera.position_fov + u_Camera.near_far_aspect_pad;

    acc += vec4(u_Params.dims_sample) + vec4(u_Params.config) + vec4(u_Params.sceneCounts);
    acc += u_Params.skyZenith_intensity + u_Params.skyHorizon_pad;

    acc += vec4(u_Denoiser.dims_step) + u_Denoiser.phiParams;

    acc += u_Object.model[0] + u_Object.normalMatrix[0] + vec4(u_Object.objectMeta);

    probeResult[idx] = acc;
}
)";

    std::string errLog;
    auto probe = ComputeShader::CreateFromSource(probeSource, "gpu_structs_layout_probe.comp", opts, &errLog);
    if (!probe) {
        Logger::Error("GPULayoutVerifier", "Failed to compile gpu_structs.glsl layout probe:\n" + errLog);
    }
    return probe;
}

} // namespace

bool GPULayoutVerifier::VerifySSBOProgram(GLuint program) {
    return VerifySSBOProgramImpl(program, false, false);
}

bool GPULayoutVerifier::VerifyUBOProgram(GLuint program) {
    return VerifyUBOProgramImpl(program, {}, false);
}

bool GPULayoutVerifier::VerifyUBOs(const std::filesystem::path& shadersDir) {
    ShaderPreprocessOptions opts;
    opts.includeDirs = { shadersDir, shadersDir / "common" };

    {
        const std::filesystem::path ptPath = shadersDir / "pathtracer" / "pathtrace.comp";
        std::string errLog;
        auto ptShader = ComputeShader::CreateFromFile(ptPath, opts, &errLog);
        if (!ptShader || !ptShader->IsValid()) {
            Logger::Error("GPULayoutVerifier", "Failed to compile pathtrace.comp for UBO check:\n" + errLog);
            ComputeShader::Unbind();
            return false;
        }
        if (!VerifyUBOProgramImpl(ptShader->GetID(), { "CameraUBO", "PathTracerParamsUBO" }, true)) {
            ComputeShader::Unbind();
            return false;
        }
    }

    {
        const std::filesystem::path atrousPath = shadersDir / "pathtracer" / "atrous.comp";
        std::string errLog;
        auto atrousShader = ComputeShader::CreateFromFile(atrousPath, opts, &errLog);
        if (!atrousShader || !atrousShader->IsValid()) {
            Logger::Error("GPULayoutVerifier", "Failed to compile atrous.comp for UBO check:\n" + errLog);
            ComputeShader::Unbind();
            return false;
        }
        if (!VerifyUBOProgramImpl(atrousShader->GetID(), { "DenoiserParamsUBO" }, true)) {
            ComputeShader::Unbind();
            return false;
        }
    }

    {
        auto probe = CompileLayoutProbeShader(shadersDir);
        if (!probe || !probe->IsValid()) {
            ComputeShader::Unbind();
            return false;
        }
        const std::vector<std::string_view> allUBOs = {
            "CameraUBO", "PathTracerParamsUBO", "DenoiserParamsUBO", "RasterObjectUBO"
        };
        if (!VerifyUBOProgramImpl(probe->GetID(), allUBOs, true)) {
            ComputeShader::Unbind();
            return false;
        }
    }

    ComputeShader::Unbind();
    return true;
}

bool GPULayoutVerifier::VerifyAll(const std::filesystem::path& shadersDir) {
    ShaderPreprocessOptions opts;
    opts.includeDirs = { shadersDir, shadersDir / "common" };

    {
        const std::filesystem::path ptPath = shadersDir / "pathtracer" / "pathtrace.comp";
        std::string errLog;
        auto ptShader = ComputeShader::CreateFromFile(ptPath, opts, &errLog);
        if (!ptShader || !ptShader->IsValid()) {
            Logger::Error("GPULayoutVerifier", "Failed to compile pathtrace.comp:\n" + errLog);
            ComputeShader::Unbind();
            return false;
        }
        if (!VerifySSBOProgramImpl(ptShader->GetID(), true, true)) {
            ComputeShader::Unbind();
            return false;
        }
        if (!VerifyUBOProgramImpl(ptShader->GetID(), { "CameraUBO", "PathTracerParamsUBO" }, true)) {
            ComputeShader::Unbind();
            return false;
        }
    }

    {
        const std::filesystem::path atrousPath = shadersDir / "pathtracer" / "atrous.comp";
        std::string errLog;
        auto atrousShader = ComputeShader::CreateFromFile(atrousPath, opts, &errLog);
        if (!atrousShader || !atrousShader->IsValid()) {
            Logger::Error("GPULayoutVerifier", "Failed to compile atrous.comp:\n" + errLog);
            ComputeShader::Unbind();
            return false;
        }
        if (!VerifyUBOProgramImpl(atrousShader->GetID(), { "DenoiserParamsUBO" }, true)) {
            ComputeShader::Unbind();
            return false;
        }
    }

    {
        auto probe = CompileLayoutProbeShader(shadersDir);
        if (!probe || !probe->IsValid()) {
            ComputeShader::Unbind();
            return false;
        }
        if (!VerifySSBOProgramImpl(probe->GetID(), true, true)) {
            ComputeShader::Unbind();
            return false;
        }
        const std::vector<std::string_view> allUBOs = {
            "CameraUBO", "PathTracerParamsUBO", "DenoiserParamsUBO", "RasterObjectUBO"
        };
        if (!VerifyUBOProgramImpl(probe->GetID(), allUBOs, true)) {
            ComputeShader::Unbind();
            return false;
        }
    }

    ComputeShader::Unbind();
    return true;
}

} // namespace RealityTransformer

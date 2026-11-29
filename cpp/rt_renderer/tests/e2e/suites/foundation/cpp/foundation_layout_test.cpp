// Foundation E2E C++ Interface Contract Tests — Feature F11 (std430/std140 GPU Struct Layout)
// Built iff TARGET reality_pathtracer AND TARGET reality_rhi AND TARGET reality_core exist.

#include "e2e_gl_helpers.hpp"

#include "core/Window.h"
#include "pathtracer/GPULayoutVerifier.h"
#include "pathtracer/GPUStructs.h"
#include "rhi/Buffer.h"
#include "rhi/ComputeShader.h"
#include "rhi/GLCheck.h"

#include <glm/vec4.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace RealityTransformer;

static_assert(sizeof(BVHNodeGPU) == 32, "BVHNodeGPU must be 32 bytes");
static_assert(alignof(BVHNodeGPU) == 16, "BVHNodeGPU must be 16-byte aligned");
static_assert(sizeof(TriangleGPU) == 112, "TriangleGPU must be 112 bytes");
static_assert(alignof(TriangleGPU) == 16, "TriangleGPU must be 16-byte aligned");
static_assert(sizeof(MaterialGPU) == 64, "MaterialGPU must be 64 bytes");
static_assert(alignof(MaterialGPU) == 16, "MaterialGPU must be 16-byte aligned");
static_assert(sizeof(LightGPU) == 64, "LightGPU must be 64 bytes");
static_assert(alignof(LightGPU) == 16, "LightGPU must be 16-byte aligned");

static_assert(sizeof(CameraUBO) == 288, "CameraUBO must be 288 bytes");
static_assert(sizeof(PathTracerParamsUBO) == 80, "PathTracerParamsUBO must be 80 bytes");
static_assert(sizeof(DenoiserParamsUBO) == 32, "DenoiserParamsUBO must be 32 bytes");
static_assert(sizeof(RasterObjectUBO) == 144, "RasterObjectUBO must be 144 bytes");

std::string ParseCaseArg(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--case") {
            return argv[i + 1];
        }
    }
    return {};
}

std::optional<Window> CreateHiddenGL46Window() {
    WindowSpec spec{};
    spec.width = 320;
    spec.height = 240;
    spec.title = "E2E_F11_Layout";
    spec.visible = false;
    spec.debugContext = true;
    return Window::Create(spec);
}

GLuint CompileRawCompute(const std::string& source, std::string& outErr) {
    GLuint sh = glCreateShader(GL_COMPUTE_SHADER);
    const char* src = source.c_str();
    glShaderSource(sh, 1, &src, nullptr);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        GLint len = 0;
        glGetShaderiv(sh, GL_INFO_LOG_LENGTH, &len);
        outErr.resize(static_cast<size_t>(len > 0 ? len : 1));
        glGetShaderInfoLog(sh, len, nullptr, outErr.data());
        glDeleteShader(sh);
        return 0;
    }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, sh);
    glLinkProgram(prog);
    glDeleteShader(sh);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        GLint len = 0;
        glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &len);
        outErr.resize(static_cast<size_t>(len > 0 ? len : 1));
        glGetProgramInfoLog(prog, len, nullptr, outErr.data());
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

int Run_F11_T1_01() {
    auto win = CreateHiddenGL46Window();
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }
    if (!GPULayoutVerifier::VerifyAll(REALITY_SHADERS_DIR)) {
        std::cerr << "GPULayoutVerifier::VerifyAll failed\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F11_T1_01") ? 0 : 1;
}

int Run_F11_T1_02() {
    auto win = CreateHiddenGL46Window();
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }
    fs::path compPath = fs::path(REALITY_SHADERS_DIR) / "pathtracer" / "pathtrace.comp";
    auto cs = ComputeShader::CreateFromFile(compPath.string());
    if (!cs || !cs->IsValid()) {
        std::cerr << "Failed to compile pathtrace.comp for layout introspection\n";
        return 1;
    }

    auto bvh = E2E::IntrospectSSBOLayout(cs->GetID(), "BVHBuffer", {"nodes[0].minLeft", "nodes[0].maxCount"});
    if (!bvh.valid || bvh.members.size() != 2 ||
        bvh.members[0].topLevelArrayStride != 32 ||
        bvh.members[0].offset != static_cast<int32_t>(offsetof(BVHNodeGPU, minLeft)) ||
        bvh.members[1].offset != static_cast<int32_t>(offsetof(BVHNodeGPU, maxCount))) {
        std::cerr << "BVHNodeGPU std430 mismatch: " << bvh.error << "\n";
        return 1;
    }

    auto tri = E2E::IntrospectSSBOLayout(
        cs->GetID(),
        "TriangleBuffer",
        {
            "triangles[0].v0_u0",
            "triangles[0].v1_v0",
            "triangles[0].v2_u1",
            "triangles[0].n0_v1",
            "triangles[0].n1_u2",
            "triangles[0].n2_v2",
            "triangles[0].meta",
        }
    );
    if (!tri.valid || tri.members.size() != 7 ||
        tri.members[0].topLevelArrayStride != 112 ||
        tri.members[0].offset != static_cast<int32_t>(offsetof(TriangleGPU, v0_u0)) ||
        tri.members[1].offset != static_cast<int32_t>(offsetof(TriangleGPU, v1_v0)) ||
        tri.members[2].offset != static_cast<int32_t>(offsetof(TriangleGPU, v2_u1)) ||
        tri.members[3].offset != static_cast<int32_t>(offsetof(TriangleGPU, n0_v1)) ||
        tri.members[4].offset != static_cast<int32_t>(offsetof(TriangleGPU, n1_u2)) ||
        tri.members[5].offset != static_cast<int32_t>(offsetof(TriangleGPU, n2_v2)) ||
        tri.members[6].offset != static_cast<int32_t>(offsetof(TriangleGPU, meta))) {
        std::cerr << "TriangleGPU std430 mismatch: " << tri.error << "\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F11_T1_02") ? 0 : 1;
}

int Run_F11_T1_03() {
    auto win = CreateHiddenGL46Window();
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }
    fs::path compPath = fs::path(REALITY_SHADERS_DIR) / "pathtracer" / "pathtrace.comp";
    auto cs = ComputeShader::CreateFromFile(compPath.string());
    if (!cs || !cs->IsValid()) {
        std::cerr << "Failed to compile pathtrace.comp\n";
        return 1;
    }

    auto mat = E2E::IntrospectSSBOLayout(
        cs->GetID(),
        "MaterialBuffer",
        {
            "materials[0].albedo_roughness",
            "materials[0].emission_strength",
            "materials[0].pbrParams",
            "materials[0].texIndices_flags",
        }
    );
    if (!mat.valid || mat.members.size() != 4 ||
        mat.members[0].topLevelArrayStride != 64 ||
        mat.members[0].offset != static_cast<int32_t>(offsetof(MaterialGPU, albedo_roughness)) ||
        mat.members[1].offset != static_cast<int32_t>(offsetof(MaterialGPU, emission_strength)) ||
        mat.members[2].offset != static_cast<int32_t>(offsetof(MaterialGPU, pbrParams)) ||
        mat.members[3].offset != static_cast<int32_t>(offsetof(MaterialGPU, texIndices_flags))) {
        std::cerr << "MaterialGPU std430 mismatch: " << mat.error << "\n";
        return 1;
    }

    auto light = E2E::IntrospectSSBOLayout(
        cs->GetID(),
        "LightBuffer",
        {
            "lights[0].v0_area",
            "lights[0].edge1_type",
            "lights[0].edge2_pad",
            "lights[0].emission_pdf",
        }
    );
    if (!light.valid || light.members.size() != 4 ||
        light.members[0].topLevelArrayStride != 64 ||
        light.members[0].offset != static_cast<int32_t>(offsetof(LightGPU, v0_area)) ||
        light.members[1].offset != static_cast<int32_t>(offsetof(LightGPU, edge1_type)) ||
        light.members[2].offset != static_cast<int32_t>(offsetof(LightGPU, edge2_pad)) ||
        light.members[3].offset != static_cast<int32_t>(offsetof(LightGPU, emission_pdf))) {
        std::cerr << "LightGPU std430 mismatch: " << light.error << "\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F11_T1_03") ? 0 : 1;
}

int Run_F11_T1_04() {
    auto win = CreateHiddenGL46Window();
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }
    if (!GPULayoutVerifier::VerifyUBOs(REALITY_SHADERS_DIR)) {
        std::cerr << "GPULayoutVerifier::VerifyUBOs failed\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F11_T1_04") ? 0 : 1;
}

int Run_F11_T1_05() {
    auto win = CreateHiddenGL46Window();
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }
    const char* echoSrc = R"(#version 460 core
layout(local_size_x = 1) in;
struct BVHNodeGPU { vec4 minLeft; vec4 maxCount; };
layout(std430, binding = 0) readonly buffer InBVH { BVHNodeGPU nodes[]; };
layout(std430, binding = 4) writeonly buffer OutBits { uvec4 outData[]; };
void main() {
    uint idx = gl_GlobalInvocationID.x;
    outData[idx] = uvec4(
        floatBitsToUint(nodes[idx].minLeft.x),
        floatBitsToUint(nodes[idx].minLeft.w),
        floatBitsToUint(nodes[idx].maxCount.x),
        floatBitsToUint(nodes[idx].maxCount.w)
    );
}
)";
    std::string err;
    GLuint prog = CompileRawCompute(echoSrc, err);
    if (!prog) {
        std::cerr << "Echo compute compile failed: " << err << "\n";
        return 1;
    }

    BVHNodeGPU node{};
    node.minLeft = glm::vec4(-1.25f, 2.5f, -3.75f, 0.0f);
    uint32_t sentinelLeft = 0x12345678u;
    uint32_t sentinelCount = 0xDEADBEEFu;
    std::memcpy(&node.minLeft.w, &sentinelLeft, sizeof(uint32_t));
    node.maxCount = glm::vec4(4.5f, 5.5f, 6.5f, 0.0f);
    std::memcpy(&node.maxCount.w, &sentinelCount, sizeof(uint32_t));

    auto inBuf = SSBO::Create(sizeof(BVHNodeGPU), &node);
    uint32_t zeros[4] = {0, 0, 0, 0};
    auto outBuf = SSBO::Create(sizeof(zeros), zeros);
    if (!inBuf || !inBuf->IsValid() || !outBuf || !outBuf->IsValid()) {
        std::cerr << "SSBO::Create failed\n";
        glDeleteProgram(prog);
        return 1;
    }

    glUseProgram(prog);
    inBuf->BindBase(0);
    outBuf->BindBase(4);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);

    uint32_t readback[4] = {0, 0, 0, 0};
    glGetNamedBufferSubData(outBuf->GetID(), 0, sizeof(readback), readback);

    uint32_t expectedX = 0, expectedMaxX = 0;
    std::memcpy(&expectedX, &node.minLeft.x, sizeof(uint32_t));
    std::memcpy(&expectedMaxX, &node.maxCount.x, sizeof(uint32_t));

    glUseProgram(0);
    glDeleteProgram(prog);

    if (readback[0] != expectedX || readback[1] != sentinelLeft ||
        readback[2] != expectedMaxX || readback[3] != sentinelCount) {
        std::cerr << "SSBO bit-exact echo mismatch\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F11_T1_05") ? 0 : 1;
}

int Run_F11_T2_01() {
    auto win = CreateHiddenGL46Window();
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }
    const char* badSrc = R"(#version 460 core
layout(local_size_x = 1) in;
struct BVHNodeGPU {
    vec3 aabbMin;
    uint leftFirst;
    vec3 aabbMax;
    uint primCount;
    float extraPad;
};
layout(std430, binding = 0) readonly buffer BVHBuffer { BVHNodeGPU nodes[]; };
void main() {
    float x = nodes[0].aabbMin.x + float(nodes[0].primCount) + nodes[0].extraPad;
    if (x > 999999.0) memoryBarrier();
}
)";
    std::string err;
    GLuint badProg = CompileRawCompute(badSrc, err);
    if (!badProg) {
        std::cerr << "Failed to compile negative test shader: " << err << "\n";
        return 1;
    }
    bool verified = GPULayoutVerifier::VerifySSBOProgram(badProg);
    glDeleteProgram(badProg);

    if (verified) {
        std::cerr << "GPULayoutVerifier failed to catch misaligned BVHNodeGPU!\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F11_T2_01") ? 0 : 1;
}

int Run_F11_T2_02() {
    auto win = CreateHiddenGL46Window();
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }
    const char* badUboSrc = R"(#version 460 core
layout(local_size_x = 1) in;
layout(std140, binding = 1) uniform PathTracerParamsUBO {
    vec4 badMember;
};
void main() {
    if (badMember.x > 999999.0) memoryBarrier();
}
)";
    std::string err;
    GLuint badProg = CompileRawCompute(badUboSrc, err);
    if (!badProg) {
        std::cerr << "Failed to compile bad UBO shader: " << err << "\n";
        return 1;
    }
    bool verified = GPULayoutVerifier::VerifyUBOProgram(badProg);
    glDeleteProgram(badProg);

    if (verified) {
        std::cerr << "GPULayoutVerifier failed to catch mismatched PathTracerParamsUBO!\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F11_T2_02") ? 0 : 1;
}

int Run_F11_T2_03() {
    auto win = CreateHiddenGL46Window();
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }
    const char* arrSrc = R"(#version 460 core
layout(local_size_x = 1) in;
struct MaterialGPU {
    vec4 albedo_roughness;
    vec4 emission_strength;
    vec4 pbrParams;
    uvec4 texIndices_flags;
};
layout(std430, binding = 2) readonly buffer MaterialBuffer { MaterialGPU materials[]; };
layout(std430, binding = 4) writeonly buffer OutMat { vec4 outVecs[3]; uvec4 outMeta; };
void main() {
    outVecs[0] = materials[3].albedo_roughness;
    outVecs[1] = materials[3].emission_strength;
    outVecs[2] = materials[3].pbrParams;
    outMeta = materials[3].texIndices_flags;
}
)";
    std::string err;
    GLuint prog = CompileRawCompute(arrSrc, err);
    if (!prog) {
        std::cerr << "Array stride shader compile failed: " << err << "\n";
        return 1;
    }

    MaterialGPU mats[4]{};
    mats[3].albedo_roughness = glm::vec4(0.11f, 0.22f, 0.33f, 0.44f);
    mats[3].emission_strength = glm::vec4(1.0f, 2.0f, 3.0f, 4.0f);
    mats[3].pbrParams = glm::vec4(0.8f, 1.5f, 0.9f, 0.05f);
    mats[3].texIndices_flags = glm::uvec4(7u, 8u, 9u, 0xCAFEBABEu);

    auto inBuf = SSBO::Create(sizeof(mats), mats);
    MaterialGPU outMat{};
    auto outBuf = SSBO::Create(sizeof(MaterialGPU), &outMat);
    if (!inBuf || !inBuf->IsValid() || !outBuf || !outBuf->IsValid()) {
        std::cerr << "SSBO::Create failed\n";
        glDeleteProgram(prog);
        return 1;
    }

    glUseProgram(prog);
    inBuf->BindBase(2);
    outBuf->BindBase(4);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);

    MaterialGPU readback{};
    glGetNamedBufferSubData(outBuf->GetID(), 0, sizeof(MaterialGPU), &readback);
    glUseProgram(0);
    glDeleteProgram(prog);

    if (std::memcmp(&readback, &mats[3], sizeof(MaterialGPU)) != 0) {
        std::cerr << "Element [3] MaterialGPU stride readback mismatch\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F11_T2_03") ? 0 : 1;
}

int Run_F11_T2_04() {
    auto win = CreateHiddenGL46Window();
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }
    const char* sparseSrc = R"(#version 460 core
layout(local_size_x = 1) in;
struct BVHNodeGPU { vec4 minLeft; vec4 maxCount; float brokenExtra; };
layout(std430, binding = 0) readonly buffer BVHBuffer { BVHNodeGPU nodes[]; };
void main() {
    if (nodes[0].minLeft.x > 999999.0) memoryBarrier();
}
)";
    std::string err;
    GLuint prog = CompileRawCompute(sparseSrc, err);
    if (!prog) {
        std::cerr << "Sparse shader compile failed: " << err << "\n";
        return 1;
    }
    bool verified = GPULayoutVerifier::VerifySSBOProgram(prog);
    glDeleteProgram(prog);

    if (verified) {
        std::cerr << "Sparse shader with broken BVHNodeGPU stride false-passed!\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F11_T2_04") ? 0 : 1;
}

int Run_F11_T2_05() {
    auto win = CreateHiddenGL46Window();
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }
    if (GPULayoutVerifier::VerifySSBOProgram(0) || GPULayoutVerifier::VerifySSBOProgram(999999u)) {
        std::cerr << "GPULayoutVerifier unexpectedly returned true for invalid program handle\n";
        return 1;
    }
    // Drain any harmless driver errors if verifier probed handle cleanly, then assert clean state
    return GLCheck::VerifyCleanGLState("F11_T2_05") ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string caseId = ParseCaseArg(argc, argv);
    if (caseId == "F11_T1_01") return Run_F11_T1_01();
    if (caseId == "F11_T1_02") return Run_F11_T1_02();
    if (caseId == "F11_T1_03") return Run_F11_T1_03();
    if (caseId == "F11_T1_04") return Run_F11_T1_04();
    if (caseId == "F11_T1_05") return Run_F11_T1_05();
    if (caseId == "F11_T2_01") return Run_F11_T2_01();
    if (caseId == "F11_T2_02") return Run_F11_T2_02();
    if (caseId == "F11_T2_03") return Run_F11_T2_03();
    if (caseId == "F11_T2_04") return Run_F11_T2_04();
    if (caseId == "F11_T2_05") return Run_F11_T2_05();

    std::cerr << "Unknown --case argument: '" << caseId << "'\n";
    return 2;
}

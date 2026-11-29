// Foundation E2E C++ Interface Contract Tests — Feature F5 (RHI Abstractions & Shader Logging)
// Built iff TARGET RealityTransformerRHI AND RealityTransformerCore exist.

#include "e2e_gl_helpers.hpp"

#include "core/Window.h"
#include "rhi/Buffer.h"
#include "rhi/ComputeShader.h"
#include "rhi/Framebuffer.h"
#include "rhi/GLCheck.h"
#include "rhi/Shader.h"
#include "rhi/ShaderPreprocessor.h"
#include "rhi/Texture2D.h"
#include "rhi/VertexArray.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace RealityTransformer;

struct CliArgs {
    std::string caseId;
    std::string shadersDir;
};

CliArgs ParseArgs(int argc, char** argv) {
    CliArgs args;
    for (int i = 1; i + 1 < argc; ++i) {
        std::string key = argv[i];
        if (key == "--case") {
            args.caseId = argv[++i];
        } else if (key == "--shaders-dir") {
            args.shadersDir = argv[++i];
        }
    }
    return args;
}

fs::path MakeTempDir(const std::string& tag) {
    fs::path dir = fs::temp_directory_path() / ("rt_e2e_rhi_" + tag);
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    return dir;
}

void WriteTextFile(const fs::path& p, const std::string& content) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p);
    f << content;
}

std::optional<Window> CreateHiddenGL46Window() {
    WindowSpec spec;
    spec.width = 320;
    spec.height = 240;
    spec.title = "E2E_F5_RHI";
    spec.visible = false;
    spec.debugContext = true;
    return Window::Create(spec);
}

bool ContainsDelimitedLineNumber(const std::string& log, const std::string& fileName, int lineNum) {
    if (log.find(fileName) == std::string::npos) {
        return false;
    }
    const std::string n = std::to_string(lineNum);
    return log.find(":" + n) != std::string::npos ||
           log.find("(" + n + ")") != std::string::npos ||
           log.find("line " + n) != std::string::npos ||
           log.find("Line " + n) != std::string::npos;
}

int Run_F5_T1_01(const std::string& shadersDirArg) {
    auto win = CreateHiddenGL46Window();
    if (!win) return 1;
    fs::path root = shadersDirArg.empty() ? fs::path(REALITY_SHADERS_DIR) : fs::path(shadersDirArg);
    if (!fs::exists(root)) {
        std::cerr << "Shaders directory not found: " << root << "\n";
        return 1;
    }

    std::vector<fs::path> compFiles;
    std::vector<fs::path> vertFiles;
    std::vector<fs::path> fragFiles;
    for (const auto& entry : fs::recursive_directory_iterator(root)) {
        if (!entry.is_regular_file()) continue;
        const auto ext = entry.path().extension().string();
        if (ext == ".comp") {
            compFiles.push_back(entry.path());
        } else if (ext == ".vert") {
            vertFiles.push_back(entry.path());
        } else if (ext == ".frag") {
            fragFiles.push_back(entry.path());
        }
    }
    std::sort(compFiles.begin(), compFiles.end());
    std::sort(vertFiles.begin(), vertFiles.end());
    std::sort(fragFiles.begin(), fragFiles.end());

    int compiledCount = 0;
    for (const auto& comp : compFiles) {
        std::string err;
        auto cs = ComputeShader::CreateFromFile(comp, {}, &err);
        if (!cs || !cs->IsValid()) {
            std::cerr << "Compute shader failed: " << comp << " -> " << err << "\n";
            return 1;
        }
        ++compiledCount;
    }

    std::set<fs::path> fragSet(fragFiles.begin(), fragFiles.end());
    std::set<fs::path> coveredVerts;
    std::set<fs::path> coveredFrags;
    std::map<fs::path, std::vector<fs::path>> vertsByDir;
    for (const auto& vert : vertFiles) {
        vertsByDir[vert.parent_path()].push_back(vert);
    }

    // 1. Pair same-stem .vert + .frag
    for (const auto& vert : vertFiles) {
        fs::path frag = vert;
        frag.replace_extension(".frag");
        if (fragSet.count(frag) > 0) {
            std::string err;
            auto sh = Shader::CreateFromFiles(vert, frag, {}, &err);
            if (!sh || !sh->IsValid()) {
                std::cerr << "Graphics shader pair failed: " << vert << " + " << frag << " -> " << err << "\n";
                return 1;
            }
            coveredVerts.insert(vert);
            coveredFrags.insert(frag);
            ++compiledCount;
        }
    }

    // 2. Pair any remaining .frag with a same-directory .vert (prefer uncovered .vert first)
    for (const auto& frag : fragFiles) {
        if (coveredFrags.count(frag) > 0) continue;
        const auto dirIt = vertsByDir.find(frag.parent_path());
        if (dirIt == vertsByDir.end() || dirIt->second.empty()) {
            std::cerr << "Uncovered fragment shader (no .vert in directory): " << frag << "\n";
            return 1;
        }
        fs::path chosenVert = dirIt->second.front();
        for (const auto& cand : dirIt->second) {
            if (coveredVerts.count(cand) == 0) {
                chosenVert = cand;
                break;
            }
        }
        std::string err;
        auto sh = Shader::CreateFromFiles(chosenVert, frag, {}, &err);
        if (!sh || !sh->IsValid()) {
            std::cerr << "Graphics shader pair failed: " << chosenVert << " + " << frag << " -> " << err << "\n";
            return 1;
        }
        coveredVerts.insert(chosenVert);
        coveredFrags.insert(frag);
        ++compiledCount;
    }

    // 3. Fail if any .vert or .frag was skipped
    for (const auto& vert : vertFiles) {
        if (coveredVerts.count(vert) == 0) {
            std::cerr << "Skipped vertex shader without matching fragment shader: " << vert << "\n";
            return 1;
        }
    }
    for (const auto& frag : fragFiles) {
        if (coveredFrags.count(frag) == 0) {
            std::cerr << "Skipped fragment shader: " << frag << "\n";
            return 1;
        }
    }

    if (compiledCount == 0) {
        std::cerr << "Zero shader programs discovered under " << root << "\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F5_T1_01") ? 0 : 1;
}

int Run_F5_T1_02() {
    auto win = CreateHiddenGL46Window();
    if (!win) return 1;
    fs::path tmp = MakeTempDir("f5_t1_02");
    fs::path inc = tmp / "helper.glsl";
    fs::path vert = tmp / "main.vert";
    fs::path frag = tmp / "main.frag";

    WriteTextFile(inc, "vec3 helperColor() {\n    return vec3(0.25, 0.5, 0.75);\n}\n");
    WriteTextFile(vert, "#version 460 core\nvoid main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n");
    WriteTextFile(frag, "#version 460 core\n#include \"helper.glsl\"\nout vec4 FragColor;\nvoid main() { FragColor = vec4(helperColor(), 1.0); }\n");

    auto pp = ShaderPreprocessor::PreprocessFile(frag);
    if (!pp.success || pp.source.find("helperColor") == std::string::npos) {
        std::cerr << "ShaderPreprocessor failed to expand #include: " << pp.errorMessage << "\n";
        fs::remove_all(tmp);
        return 1;
    }
    if (pp.source.find("#line") == std::string::npos || pp.sourceFiles.size() < 2) {
        std::cerr << "ShaderPreprocessor output missing #line or sourceFiles mapping\n";
        fs::remove_all(tmp);
        return 1;
    }

    std::string err;
    auto shader = Shader::CreateFromFiles(vert, frag, {}, &err);
    fs::remove_all(tmp);
    if (!shader || !shader->IsValid()) {
        std::cerr << "Preprocessed shader failed to compile/link: " << err << "\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F5_T1_02") ? 0 : 1;
}

int Run_F5_T1_03() {
    auto win = CreateHiddenGL46Window();
    if (!win) return 1;
    auto tex8 = Texture2D::Create(64, 64, TextureFormat::RGBA8, TextureFilter::Linear);
    auto tex32 = Texture2D::Create(64, 64, TextureFormat::RGBA32F, TextureFilter::Nearest);
    auto texR32 = Texture2D::Create(64, 64, TextureFormat::R32F, TextureFilter::Nearest);

    if (!tex8 || !tex32 || !texR32) {
        std::cerr << "Texture2D::Create failed\n";
        return 1;
    }

    tex32->Resize(128, 96);
    if (tex32->GetWidth() != 128 || tex32->GetHeight() != 96) {
        std::cerr << "Texture2D::Resize dimension mismatch\n";
        return 1;
    }

    tex8->Bind(0);
    tex32->BindImage(0, GL_READ_WRITE, GL_RGBA32F);
    Texture2D::Unbind(0);
    return GLCheck::VerifyCleanGLState("F5_T1_03") ? 0 : 1;
}

int Run_F5_T1_04() {
    auto win = CreateHiddenGL46Window();
    if (!win) return 1;
    FramebufferSpec spec;
    spec.width = 320;
    spec.height = 240;
    auto fbo = Framebuffer::Create(spec);
    if (!fbo || !fbo->IsComplete()) {
        std::cerr << "Framebuffer not complete at 320x240\n";
        return 1;
    }
    fbo->Bind();
    glClearColor(0.1f, 0.2f, 0.3f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    Framebuffer::Unbind();

    fbo->Resize(640, 480);
    if (!fbo->IsComplete() || fbo->GetWidth() != 640 || fbo->GetHeight() != 480) {
        std::cerr << "Framebuffer resize 640x480 failed completeness\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F5_T1_04") ? 0 : 1;
}

int Run_F5_T1_05() {
    auto win = CreateHiddenGL46Window();
    if (!win) return 1;
    float verts[6] = {0.f, 0.f, 1.f, 0.f, 0.f, 1.f};
    uint32_t indices[3] = {0, 1, 2};
    float uboData[4] = {1.f, 2.f, 3.f, 4.f};

    auto vbo = VertexBuffer::Create(std::span<const float>(verts));
    auto ebo = IndexBuffer::Create(std::span<const uint32_t>(indices));
    auto ubo = UBO::Create(sizeof(uboData), uboData);
    auto ssbo = SSBO::Create(sizeof(uboData), uboData);
    auto vao = VertexArray::Create();

    if (!vbo || !ebo || !ubo || !ssbo || !vao) {
        std::cerr << "Buffer/VertexArray creation failed\n";
        return 1;
    }

    VertexBuffer movedVbo = std::move(*vbo);
    SSBO movedSsbo = std::move(*ssbo);
    if (vbo->GetID() != 0 || ssbo->GetID() != 0 || movedVbo.GetID() == 0 || movedSsbo.GetID() == 0) {
        std::cerr << "Buffer move semantics left invalid handle state\n";
        return 1;
    }

    movedSsbo.BindBase(0);
    ubo->BindBase(0);
    vao->Bind();
    VertexArray::Unbind();

    return GLCheck::VerifyCleanGLState("F5_T1_05") ? 0 : 1;
}

int Run_F5_T2_01() {
    auto win = CreateHiddenGL46Window();
    if (!win) return 1;
    fs::path tmp = MakeTempDir("f5_t2_01");
    fs::path vert = tmp / "ok.vert";
    fs::path frag = tmp / "bad_syntax.frag";

    WriteTextFile(vert, "#version 460 core\nvoid main() { gl_Position = vec4(0.0); }\n");
    WriteTextFile(
        frag,
        "#version 460 core\n"
        "out vec4 FragColor;\n"
        "void main() {\n"
        "    float a = 1.0;\n"
        "    float b = 2.0;\n"
        "    float c = a + b;\n"
        "    broken_token_here;\n"
        "    FragColor = vec4(c);\n"
        "}\n"
    );

    std::string errLog;
    auto sh = Shader::CreateFromFiles(vert, frag, {}, &errLog);
    fs::remove_all(tmp);

    if (sh && sh->IsValid()) {
        std::cerr << "Malformed shader unexpectedly compiled cleanly\n";
        return 1;
    }
    if (!ContainsDelimitedLineNumber(errLog, "bad_syntax.frag", 7)) {
        std::cerr << "Error log missing filename 'bad_syntax.frag' or delimited line 7: " << errLog << "\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F5_T2_01") ? 0 : 1;
}

int Run_F5_T2_02() {
    auto win = CreateHiddenGL46Window();
    if (!win) return 1;
    fs::path tmp = MakeTempDir("f5_t2_02");
    fs::path inc = tmp / "inc_err.glsl";
    fs::path comp = tmp / "entry.comp";

    WriteTextFile(
        inc,
        "float goodHelper() { return 1.0; }\n"
        "float x = 2.0;\n"
        "float y = 3.0;\n"
        "invalid_include_token;\n"
    );
    WriteTextFile(
        comp,
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "#include \"inc_err.glsl\"\n"
        "void main() {}\n"
    );

    std::string errLog;
    auto cs = ComputeShader::CreateFromFile(comp, {}, &errLog);
    fs::remove_all(tmp);

    if (cs && cs->IsValid()) {
        std::cerr << "Malformed #include compute shader unexpectedly succeeded\n";
        return 1;
    }
    if (!ContainsDelimitedLineNumber(errLog, "inc_err.glsl", 4)) {
        std::cerr << "Error log missing included filename 'inc_err.glsl' or delimited line 4: " << errLog << "\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F5_T2_02") ? 0 : 1;
}

int Run_F5_T2_03() {
    auto win = CreateHiddenGL46Window();
    if (!win) return 1;
    fs::path tmp = MakeTempDir("f5_t2_03");
    fs::path missingVert = tmp / "does_not_exist.vert";
    fs::path okFrag = tmp / "ok.frag";
    fs::path missingIncComp = tmp / "missing_inc.comp";

    WriteTextFile(okFrag, "#version 460 core\nout vec4 c; void main() { c = vec4(1.0); }\n");
    WriteTextFile(missingIncComp, "#version 460 core\n#include \"does_not_exist.glsl\"\nvoid main() {}\n");

    std::string err1, err2;
    auto s1 = Shader::CreateFromFiles(missingVert, okFrag, {}, &err1);
    auto s2 = ComputeShader::CreateFromFile(missingIncComp, {}, &err2);
    fs::remove_all(tmp);

    if ((s1 && s1->IsValid()) || (s2 && s2->IsValid())) {
        std::cerr << "Missing shader/include unexpectedly succeeded\n";
        return 1;
    }
    if (err1.empty() || err2.empty()) {
        std::cerr << "Missing shader/include produced empty diagnostics\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F5_T2_03") ? 0 : 1;
}

int Run_F5_T2_04() {
    auto win = CreateHiddenGL46Window();
    if (!win) return 1;
    fs::path tmp = MakeTempDir("f5_t2_04");
    fs::path a = tmp / "a.glsl";
    fs::path b = tmp / "b.glsl";
    fs::path comp = tmp / "cycle.comp";

    WriteTextFile(a, "#include \"b.glsl\"\n");
    WriteTextFile(b, "#include \"a.glsl\"\n");
    WriteTextFile(comp, "#version 460 core\n#include \"a.glsl\"\nvoid main() {}\n");

    std::string errLog;
    auto cs = ComputeShader::CreateFromFile(comp, {}, &errLog);
    fs::remove_all(tmp);

    if (cs && cs->IsValid()) {
        std::cerr << "Circular #include unexpectedly succeeded\n";
        return 1;
    }
    if (errLog.empty()) {
        std::cerr << "Circular #include failed without error message\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F5_T2_04") ? 0 : 1;
}

int Run_F5_T2_05() {
    auto win = CreateHiddenGL46Window();
    if (!win) return 1;
    fs::path tmp = MakeTempDir("f5_t2_05");
    fs::path vert = tmp / "link_v.vert";
    fs::path frag = tmp / "link_no_main.frag";

    WriteTextFile(vert, "#version 460 core\nvoid main() { gl_Position = vec4(0.0); }\n");
    WriteTextFile(frag, "#version 460 core\nout vec4 FragColor;\nfloat helperOnly() { return 1.0; }\n");

    std::string errLog;
    auto sh = Shader::CreateFromFiles(vert, frag, {}, &errLog);
    fs::remove_all(tmp);

    if (sh && sh->IsValid()) {
        std::cerr << "Shader missing main() unexpectedly linked cleanly (check GL_LINK_STATUS)\n";
        return 1;
    }
    if (errLog.empty()) {
        std::cerr << "Link failure produced empty error log\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F5_T2_05") ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    CliArgs args = ParseArgs(argc, argv);
    if (args.caseId == "F5_T1_01") return Run_F5_T1_01(args.shadersDir);
    if (args.caseId == "F5_T1_02") return Run_F5_T1_02();
    if (args.caseId == "F5_T1_03") return Run_F5_T1_03();
    if (args.caseId == "F5_T1_04") return Run_F5_T1_04();
    if (args.caseId == "F5_T1_05") return Run_F5_T1_05();
    if (args.caseId == "F5_T2_01") return Run_F5_T2_01();
    if (args.caseId == "F5_T2_02") return Run_F5_T2_02();
    if (args.caseId == "F5_T2_03") return Run_F5_T2_03();
    if (args.caseId == "F5_T2_04") return Run_F5_T2_04();
    if (args.caseId == "F5_T2_05") return Run_F5_T2_05();

    std::cerr << "Unknown --case argument: '" << args.caseId << "'\n";
    return 2;
}

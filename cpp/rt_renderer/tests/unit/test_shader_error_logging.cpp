#include "TestHarness.h"
#include "core/Window.h"
#include "rhi/ComputeShader.h"
#include "rhi/GLCheck.h"
#include "rhi/Shader.h"

#include <filesystem>
#include <fstream>
#include <string>

using namespace RealityTransformer;

namespace {

struct TempShaderWorkspace {
    std::filesystem::path root;

    explicit TempShaderWorkspace(const std::string& name) {
        root = std::filesystem::temp_directory_path() / ("rt_rhi_shader_test_" + name);
        std::filesystem::remove_all(root);
        std::filesystem::create_directories(root);
    }

    ~TempShaderWorkspace() {
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
    }

    std::filesystem::path Write(const std::string& rel, const std::string& content) const {
        const auto full = root / rel;
        std::filesystem::create_directories(full.parent_path());
        std::ofstream ofs(full, std::ios::out | std::ios::binary);
        ofs << content;
        return full;
    }
};

struct ScopedCurrentPath {
    std::filesystem::path original;

    explicit ScopedCurrentPath(const std::filesystem::path& target)
        : original(std::filesystem::current_path())
    {
        std::filesystem::current_path(target);
    }

    ~ScopedCurrentPath() {
        std::error_code ec;
        std::filesystem::current_path(original, ec);
    }

    ScopedCurrentPath(const ScopedCurrentPath&) = delete;
    ScopedCurrentPath& operator=(const ScopedCurrentPath&) = delete;
};

WindowSpec MakeHiddenSpec() {
    WindowSpec spec;
    spec.title = "M1 Shader Error Logging Test";
    spec.width = 160;
    spec.height = 120;
    spec.visible = false;
    spec.vsync = false;
    spec.debugContext = true;
    return spec;
}

} // namespace

RT_TEST_CASE(ShaderErrorLogging_ValidAndMalformedVertFragCompAndLinkStatus) {
    auto win = Window::Create(MakeHiddenSpec());
    RT_EXPECT_TRUE(win.has_value());
    if (!win) {
        return;
    }

    TempShaderWorkspace ws("gate_b3");
    ws.Write("common/good_helper.glsl",
        "#pragma once\n"
        "vec4 HelperColor(vec3 p) {\n"
        "    return vec4(p * 0.5 + 0.5, 1.0);\n"
        "}\n");

    const auto goodVert = ws.Write("good.vert",
        "#version 460 core\n"
        "#include \"common/good_helper.glsl\"\n"
        "layout(location = 0) in vec3 aPos;\n"
        "out vec4 vCol;\n"
        "void main() {\n"
        "    vCol = HelperColor(aPos);\n"
        "    gl_Position = vec4(aPos, 1.0);\n"
        "}\n");

    const auto goodFrag = ws.Write("good.frag",
        "#version 460 core\n"
        "in vec4 vCol;\n"
        "out vec4 FragColor;\n"
        "void main() {\n"
        "    FragColor = vCol;\n"
        "}\n");

    const auto goodComp = ws.Write("good.comp",
        "#version 460 core\n"
        "#include \"common/good_helper.glsl\"\n"
        "layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\n"
        "layout(std430, binding = 0) buffer Buf { vec4 val; };\n"
        "void main() {\n"
        "    val = HelperColor(vec3(0.0));\n"
        "}\n");

    std::string errLog;
    auto okShader = Shader::CreateFromFiles(goodVert, goodFrag, {}, &errLog);
    RT_EXPECT_TRUE(okShader.has_value());
    RT_EXPECT_TRUE(errLog.empty());

    auto okComp = ComputeShader::CreateFromFile(goodComp, {}, &errLog);
    RT_EXPECT_TRUE(okComp.has_value());
    RT_EXPECT_TRUE(errLog.empty());

    // 1. Malformed vertex shader in root file AFTER an #include (line 6)
    const auto badVert = ws.Write("bad_root.vert",
        "#version 460 core\n"
        "#include \"common/good_helper.glsl\"\n"
        "layout(location = 0) in vec3 aPos;\n"
        "void main() {\n"
        "    vec4 c = HelperColor(aPos);\n"
        "    gl_Position = undeclaredVertSymbol + c;\n"
        "}\n");

    errLog.clear();
    auto failVert = Shader::CreateFromFiles(badVert, goodFrag, {}, &errLog);
    RT_EXPECT_FALSE(failVert.has_value());
    RT_EXPECT_CONTAINS(errLog, "bad_root.vert:6");

    // 2. Malformed fragment shader INSIDE an #included file (line 4 of bad_inc.glsl)
    ws.Write("common/bad_inc.glsl",
        "// line 1\n"
        "// line 2\n"
        "vec4 BadFragHelper() {\n"
        "    return undeclaredIncludeSymbol;\n"
        "}\n");
    const auto badFrag = ws.Write("bad_inc_user.frag",
        "#version 460 core\n"
        "#include \"common/bad_inc.glsl\"\n"
        "out vec4 FragColor;\n"
        "void main() {\n"
        "    FragColor = BadFragHelper();\n"
        "}\n");

    errLog.clear();
    auto failFrag = Shader::CreateFromFiles(goodVert, badFrag, {}, &errLog);
    RT_EXPECT_FALSE(failFrag.has_value());
    RT_EXPECT_CONTAINS(errLog, "bad_inc.glsl:4");

    // 3. Malformed compute shader in root file AFTER an #include (line 6)
    const auto badComp = ws.Write("bad_comp.comp",
        "#version 460 core\n"
        "#include \"common/good_helper.glsl\"\n"
        "layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\n"
        "void main() {\n"
        "    vec4 x = HelperColor(vec3(1.0));\n"
        "    vec3 badAssign = 1.0;\n"
        "}\n");

    errLog.clear();
    auto failComp = ComputeShader::CreateFromFile(badComp, {}, &errLog);
    RT_EXPECT_FALSE(failComp.has_value());
    RT_EXPECT_CONTAINS(errLog, "bad_comp.comp:6");

    // 4. Link failure regression test (GL_LINK_STATUS check):
    // Vertex outputs float vMismatch; Fragment expects mat4 vMismatch (or missing vertex stage output/type mismatch)
    const auto linkVert = ws.Write("link_mismatch.vert",
        "#version 460 core\n"
        "out float vLinkVar;\n"
        "void main() {\n"
        "    vLinkVar = 1.0;\n"
        "    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);\n"
        "}\n");
    const auto linkFrag = ws.Write("link_mismatch.frag",
        "#version 460 core\n"
        "in vec4 vLinkVar;\n"
        "out vec4 FragColor;\n"
        "void main() {\n"
        "    FragColor = vLinkVar;\n"
        "}\n");

    errLog.clear();
    auto failLink = Shader::CreateFromFiles(linkVert, linkFrag, {}, &errLog);
    RT_EXPECT_FALSE(failLink.has_value());
    RT_EXPECT_CONTAINS(errLog, "link failed");

    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("ShaderErrorLogging_End", { 0u, 0u, true, true }));
}

RT_TEST_CASE(ShaderErrorLogging_PreprocessorEdgeCasesCompileAndReportExactLines) {
    auto win = Window::Create(MakeHiddenSpec());
    RT_EXPECT_TRUE(win.has_value());
    if (!win) {
        return;
    }

    TempShaderWorkspace ws("preproc_edges");
    ws.Write("good_helper.glsl",
        "#pragma once\n"
        "vec4 HelperColor(vec3 p) {\n"
        "    return vec4(p * 0.5 + 0.5, 1.0);\n"
        "}\n");

    // 1. Bare relative ComputeShader::CreateFromFile("root.comp")
    ws.Write("root.comp",
        "#version 460 core\n"
        "#include \"good_helper.glsl\"\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer OutBuf { vec4 v; };\n"
        "void main() { v = HelperColor(vec3(0.5)); }\n");
    {
        ScopedCurrentPath cwdGuard(ws.root);
        std::string errLog;
        auto relComp = ComputeShader::CreateFromFile("root.comp", {}, &errLog);
        RT_EXPECT_TRUE(relComp.has_value());
        RT_EXPECT_TRUE(errLog.empty());
    }

    // 2. #version 460 core /* open comment ... */ with options.defines + exact line error on line 5
    const auto verOpenGood = ws.Write("ver_open_good.comp",
        "#version 460 core /* comment start\n"
        "comment end */\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer OutBuf { int val; };\n"
        "void main() { val = MY_DEF; }\n");
    ShaderPreprocessOptions defOpts;
    defOpts.defines.emplace_back("MY_DEF", "77");
    {
        std::string errLog;
        auto cs = ComputeShader::CreateFromFile(verOpenGood, defOpts, &errLog);
        RT_EXPECT_TRUE(cs.has_value());
        RT_EXPECT_TRUE(errLog.empty());
    }

    const auto verOpenBad = ws.Write("ver_open_block.comp",
        "#version 460 core /* comment start\n"
        "comment end */\n"
        "layout(local_size_x = 1) in;\n"
        "void main() {\n"
        "    int x = UNDECLARED_ON_LINE_5 + MY_DEF;\n"
        "}\n");
    {
        std::string errLog;
        auto cs = ComputeShader::CreateFromFile(verOpenBad, defOpts, &errLog);
        RT_EXPECT_FALSE(cs.has_value());
        RT_EXPECT_CONTAINS(errLog, "ver_open_block.comp:5");
    }

    // 3. Trailing /* on #include line + prior open /* closed on #include line + root #pragma once
    const auto incCommentGood = ws.Write("inc_comment_good.comp",
        "#version 460 core\n"
        "#pragma once\n"
        "#include \"good_helper.glsl\" /* open\n"
        "#include \"missing_in_comment.glsl\" */\n"
        "/* prior\n"
        "*/ #include \"good_helper.glsl\"\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer OutBuf { vec4 v; };\n"
        "void main() { v = HelperColor(vec3(1.0)); }\n");
    {
        std::string errLog;
        auto cs = ComputeShader::CreateFromFile(incCommentGood, {}, &errLog);
        RT_EXPECT_TRUE(cs.has_value());
        RT_EXPECT_TRUE(errLog.empty());
    }

    const auto incCommentBad = ws.Write("inc_comment_bad.comp",
        "#version 460 core\n"
        "#include \"good_helper.glsl\" /* open\n"
        "comment line 3 */\n"
        "layout(local_size_x = 1) in;\n"
        "void main() {\n"
        "    vec4 v = UNDECLARED_ON_LINE_6;\n"
        "}\n");
    {
        std::string errLog;
        auto cs = ComputeShader::CreateFromFile(incCommentBad, {}, &errLog);
        RT_EXPECT_FALSE(cs.has_value());
        RT_EXPECT_CONTAINS(errLog, "inc_comment_bad.comp:6");
    }

    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("ShaderErrorLogging_PreprocessorEdges", { 0u, 0u, true, true }));
}

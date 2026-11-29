#include "TestHarness.h"
#include "rhi/ShaderPreprocessor.h"

#include <filesystem>
#include <fstream>
#include <string>

using namespace RealityTransformer;

namespace {

struct TempShaderDir {
    std::filesystem::path root;

    explicit TempShaderDir(const std::string& name) {
        root = std::filesystem::temp_directory_path() / ("rt_preproc_test_" + name);
        std::filesystem::remove_all(root);
        std::filesystem::create_directories(root);
    }

    ~TempShaderDir() {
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

} // namespace

RT_TEST_CASE(ShaderPreprocessor_RecursiveIncludeVersionAndLineDirectives) {
    TempShaderDir dir("recursive");
    dir.Write("common/math.glsl", "#pragma once\nfloat Square(float x) { return x * x; }\n");
    dir.Write("common/helper.glsl", "#include \"math.glsl\"\nfloat Quad(float x) { return Square(x); }\n");
    // CRLF + commented-out include that must NOT be expanded
    const auto rootPath = dir.Write(
        "main.vert",
        "#version 460 core\r\n"
        "// #include \"does_not_exist.glsl\"\r\n"
        "/*\r\n"
        "#include \"also_missing.glsl\"\r\n"
        "*/\r\n"
        "#include \"common/helper.glsl\"\r\n"
        "void main() {\r\n"
        "    float v = Quad(2.0);\r\n"
        "}\r\n");

    ShaderPreprocessOptions opts;
    opts.defines.emplace_back("USE_TEST", "1");

    const auto res = ShaderPreprocessor::PreprocessFile(rootPath, opts);
    RT_EXPECT_TRUE(res.success);
    RT_EXPECT_EQ(res.sourceFiles.size(), size_t{ 3 });

    // #version 460 core must remain line 1 before any #define or #line
    const auto firstNewline = res.source.find('\n');
    RT_EXPECT_TRUE(firstNewline != std::string::npos);
    RT_EXPECT_EQ(res.source.substr(0, firstNewline), std::string("#version 460 core"));

    RT_EXPECT_CONTAINS(res.source, "#define USE_TEST 1");
    RT_EXPECT_CONTAINS(res.source, "#line 2 0");
    RT_EXPECT_CONTAINS(res.source, "#line 1 1");
    RT_EXPECT_CONTAINS(res.source, "#line 1 2");
    RT_EXPECT_CONTAINS(res.source, "#line 7 0");
}

RT_TEST_CASE(ShaderPreprocessor_DiamondIncludeAllowedAndPragmaOnceDeduplicates) {
    TempShaderDir dir("diamond");
    dir.Write("shared.glsl", "#pragma once\nconst float K = 3.14;\n");
    dir.Write("a.glsl", "#include \"shared.glsl\"\nfloat fa() { return K; }\n");
    dir.Write("b.glsl", "#include \"shared.glsl\"\nfloat fb() { return K; }\n");
    const auto root = dir.Write(
        "root.frag",
        "#version 460 core\n#include \"a.glsl\"\n#include \"b.glsl\"\nvoid main() {}\n");

    const auto res = ShaderPreprocessor::PreprocessFile(root);
    RT_EXPECT_TRUE(res.success);
    // "const float K = 3.14;" should appear exactly once because of #pragma once
    const size_t first = res.source.find("const float K = 3.14;");
    const size_t second = res.source.find("const float K = 3.14;", first + 1);
    RT_EXPECT_TRUE(first != std::string::npos);
    RT_EXPECT_TRUE(second == std::string::npos);
}

RT_TEST_CASE(ShaderPreprocessor_CircularIncludeDetected) {
    TempShaderDir dir("cycle");
    dir.Write("b.glsl", "#include \"a.glsl\"\n");
    dir.Write("a.glsl", "#include \"b.glsl\"\n");
    const auto root = dir.Write("root.comp", "#version 460 core\n#include \"a.glsl\"\nvoid main() {}\n");

    const auto res = ShaderPreprocessor::PreprocessFile(root);
    RT_EXPECT_FALSE(res.success);
    RT_EXPECT_CONTAINS(res.errorMessage, "Circular #include detected");
    RT_EXPECT_CONTAINS(res.errorMessage, "a.glsl");
    RT_EXPECT_CONTAINS(res.errorMessage, "b.glsl");
}

RT_TEST_CASE(ShaderPreprocessor_MissingIncludeReportsFileAndLine) {
    TempShaderDir dir("missing");
    const auto root = dir.Write(
        "shader.frag",
        "#version 460 core\n"
        "// line 2\n"
        "#include \"missing_header.glsl\"\n"
        "void main() {}\n");

    const auto res = ShaderPreprocessor::PreprocessFile(root);
    RT_EXPECT_FALSE(res.success);
    RT_EXPECT_CONTAINS(res.errorMessage, "shader.frag:3");
    RT_EXPECT_CONTAINS(res.errorMessage, "missing_header.glsl");
}

RT_TEST_CASE(ShaderPreprocessor_FormatInfoLogMesaNvidiaIntel) {
    const std::vector<std::string> files = {
        "shaders/main.frag",
        "shaders/common/brdf.glsl"
    };

    const std::string rawLog =
        "0:14(5): error: 'badRoot' undeclared\n"
        "1(42) : error C1503: undefined variable \"badInclude\"\n"
        "ERROR: 1:7: 'foo' : syntax error\n"
        "Unmatched driver summary line\n";

    const std::string formatted = ShaderPreprocessor::FormatInfoLog(rawLog, files);
    RT_EXPECT_CONTAINS(formatted, "shaders/main.frag:14(5): error: 'badRoot' undeclared");
    RT_EXPECT_CONTAINS(formatted, "shaders/common/brdf.glsl:42: error C1503: undefined variable \"badInclude\"");
    RT_EXPECT_CONTAINS(formatted, "ERROR: shaders/common/brdf.glsl:7: 'foo' : syntax error");
    RT_EXPECT_CONTAINS(formatted, "Unmatched driver summary line");
}

RT_TEST_CASE(ShaderPreprocessor_BareRelativeFileResolvesSiblingInclude) {
    TempShaderDir dir("bare_relative");
    dir.Write("helper.glsl", "float HelperVal() { return 42.0; }\n");
    dir.Write("root.comp",
        "#version 460 core\n"
        "#include \"helper.glsl\"\n"
        "layout(local_size_x = 1) in;\n"
        "void main() { float v = HelperVal(); }\n");

    ScopedCurrentPath cwdGuard(dir.root);
    const auto res = ShaderPreprocessor::PreprocessFile("root.comp");
    RT_EXPECT_TRUE(res.success);
    RT_EXPECT_EQ(res.sourceFiles.size(), size_t{ 2 });
    RT_EXPECT_CONTAINS(res.source, "HelperVal()");

    const auto srcWithDot = ShaderPreprocessor::PreprocessSource(
        "#version 460 core\n#include \"helper.glsl\"\nvoid main() {}\n",
        "mem.comp",
        ".");
    RT_EXPECT_TRUE(srcWithDot.success);
    RT_EXPECT_CONTAINS(srcWithDot.source, "HelperVal()");

    const auto srcNoBase = ShaderPreprocessor::PreprocessSource(
        "#version 460 core\n#include \"helper.glsl\"\nvoid main() {}\n",
        "mem_empty.comp",
        {});
    RT_EXPECT_FALSE(srcNoBase.success);
    RT_EXPECT_CONTAINS(srcNoBase.errorMessage, "Cannot resolve #include");
}

RT_TEST_CASE(ShaderPreprocessor_BlockCommentsAcrossDirectivesPreserveStateAndLines) {
    TempShaderDir dir("block_comments");
    dir.Write("helper.glsl", "float HelperFn() { return 1.0; }\n");
    dir.Write("once.glsl", "#pragma once\nfloat OnceFn() { return 2.0; }\n");
    dir.Write("once_open.glsl", "#pragma once /* open in header\n*/\nfloat OnceOpenFn() { return 3.0; }\n");

    // 1. Trailing unclosed /* on #include skips commented #include inside block comment & preserves #line
    const auto root1 = dir.Write("inc_open.comp",
        "#version 460 core\n"
        "#include \"helper.glsl\" /* open\n"
        "#include \"missing_in_comment.glsl\" */\n"
        "float after = HelperFn();\n");
    const auto res1 = ShaderPreprocessor::PreprocessFile(root1);
    RT_EXPECT_TRUE(res1.success);
    RT_EXPECT_CONTAINS(res1.source, "HelperFn()");
    RT_EXPECT_CONTAINS(res1.source, "#line 2 0\n/*\n#include \"missing_in_comment.glsl\" */\n");

    // 2. Prior open /* closed on #include line emits */ before #line 1 <incId>
    const auto root2 = dir.Write("inc_close.comp",
        "#version 460 core\n"
        "/* open comment\n"
        "*/ #include \"helper.glsl\"\n"
        "float x = HelperFn();\n");
    const auto res2 = ShaderPreprocessor::PreprocessFile(root2);
    RT_EXPECT_TRUE(res2.success);
    RT_EXPECT_CONTAINS(res2.source, "*/\n#line 1 1\n");

    // 3. #pragma once with trailing open /* and prior closing */
    const auto root3 = dir.Write("pragma_comments.comp",
        "#version 460 core\n"
        "#pragma once /* open root\n"
        "*/\n"
        "#include \"once_open.glsl\"\n"
        "/*\n"
        "*/ #pragma once\n");
    const auto res3 = ShaderPreprocessor::PreprocessFile(root3);
    RT_EXPECT_TRUE(res3.success);
    RT_EXPECT_TRUE(res3.source.find("#pragma") == std::string::npos);
    RT_EXPECT_CONTAINS(res3.source, "OnceOpenFn()");
    RT_EXPECT_CONTAINS(res3.source, "/*\n*/\n");

    // 4. Second (skipped) include of a #pragma once file with trailing open /* still emits /*\n
    const auto root4 = dir.Write("once_skip_open.comp",
        "#version 460 core\n"
        "#include \"once.glsl\"\n"
        "#include \"once.glsl\" /* open after skipped include\n"
        "#include \"missing_in_comment2.glsl\" */\n");
    const auto res4 = ShaderPreprocessor::PreprocessFile(root4);
    RT_EXPECT_TRUE(res4.success);
    RT_EXPECT_CONTAINS(res4.source, "#line 3 0\n/*\n#include \"missing_in_comment2.glsl\" */\n");
}

RT_TEST_CASE(ShaderPreprocessor_VersionWithOpenBlockCommentEmitsDefinesOutsideComment) {
    TempShaderDir dir("ver_comment");
    const auto root = dir.Write("ver_open.comp",
        "#version 460 core /* comment\n"
        "*/\n"
        "int x = MY_DEF;\n");

    ShaderPreprocessOptions opts;
    opts.defines.emplace_back("MY_DEF", "77");
    const auto res = ShaderPreprocessor::PreprocessFile(root, opts);
    RT_EXPECT_TRUE(res.success);

    const size_t defPos = res.source.find("#define MY_DEF 77");
    const size_t lineOpenPos = res.source.find("#line 1 0\n/*\n");
    RT_EXPECT_TRUE(defPos != std::string::npos);
    RT_EXPECT_TRUE(lineOpenPos != std::string::npos);
    RT_EXPECT_TRUE(defPos < lineOpenPos);
}

RT_TEST_CASE(ShaderPreprocessor_RootPragmaOnceStrippedAndMissingVersionEmitsDefines) {
    TempShaderDir dir("root_pragma_no_ver");
    dir.Write("inc.glsl", "int FromInc() { return MY_VAL; }\n");
    const auto root = dir.Write("snippet.glsl",
        "#pragma once\n"
        "#include \"inc.glsl\"\n"
        "int FromRoot() { return FromInc(); }\n");

    ShaderPreprocessOptions opts;
    opts.defines.emplace_back("MY_VAL", "99");
    const auto res = ShaderPreprocessor::PreprocessFile(root, opts);
    RT_EXPECT_TRUE(res.success);
    RT_EXPECT_TRUE(res.source.find("#pragma once") == std::string::npos);

    const size_t defPos = res.source.find("#define MY_VAL 99");
    const size_t rootLine1 = res.source.find("#line 1 0\n");
    const size_t incLine1 = res.source.find("#line 1 1\n");
    RT_EXPECT_TRUE(defPos != std::string::npos);
    RT_EXPECT_TRUE(rootLine1 != std::string::npos);
    RT_EXPECT_TRUE(incLine1 != std::string::npos);
    RT_EXPECT_TRUE(defPos < rootLine1);
    RT_EXPECT_TRUE(rootLine1 < incLine1);
}

RT_TEST_CASE(ShaderPreprocessor_ConditionalIf0SkipsDeadIncludeButKeepsIfDefined) {
    TempShaderDir dir("cond_if0");
    dir.Write("present.glsl", "float PresentVal() { return 1.0; }\n");
    const auto root = dir.Write("cond.comp",
        "#version 460 core\n"
        "#if 0\n"
        "#include \"missing.glsl\"\n"
        "#elif (0)\n"
        "#include \"also_missing.glsl\"\n"
        "#else\n"
        "#include \"present.glsl\"\n"
        "#endif\n"
        "#if defined(FOO)\n"
        "#include \"present.glsl\"\n"
        "#endif\n"
        "#if 0 || FOO\n"
        "#include \"present.glsl\"\n"
        "#endif\n"
        "void main() {}\n");

    const auto res = ShaderPreprocessor::PreprocessFile(root);
    RT_EXPECT_TRUE(res.success);
    RT_EXPECT_CONTAINS(res.source, "PresentVal()");

    // Verify #if defined(...) and #if 0 || FOO still try to resolve (are NOT skipped as dead)
    const auto rootDefinedMissing = dir.Write("cond_def_missing.comp",
        "#version 460 core\n"
        "#if defined(FOO)\n"
        "#include \"not_there.glsl\"\n"
        "#endif\n");
    RT_EXPECT_FALSE(ShaderPreprocessor::PreprocessFile(rootDefinedMissing).success);

    const auto rootCompoundMissing = dir.Write("cond_compound_missing.comp",
        "#version 460 core\n"
        "#if 0 || FOO\n"
        "#include \"not_there.glsl\"\n"
        "#endif\n");
    RT_EXPECT_FALSE(ShaderPreprocessor::PreprocessFile(rootCompoundMissing).success);
}

RT_TEST_CASE(ShaderPreprocessor_FormatInfoLogOverflowSafe) {
    const std::vector<std::string> files = { "shaders/main.comp" };
    const std::string rawLog =
        "999999999999999999999999999:4(2): error: huge mesa id\n"
        "999999999999999999999999999(8) : error C0000: huge nvidia id\n"
        "ERROR: 999999999999999999999999999:12: huge intel id\n";

    const std::string formatted = ShaderPreprocessor::FormatInfoLog(rawLog, files);
    RT_EXPECT_CONTAINS(formatted, "999999999999999999999999999:4(2): error: huge mesa id");
    RT_EXPECT_CONTAINS(formatted, "999999999999999999999999999(8) : error C0000: huge nvidia id");
    RT_EXPECT_CONTAINS(formatted, "ERROR: 999999999999999999999999999:12: huge intel id");
}

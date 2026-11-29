#include "rhi/ShaderPreprocessor.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <fstream>
#include <regex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace RealityTransformer {

namespace {

std::string NormalizeNewlinesAndBOM(std::string_view input) {
    if (input.size() >= 3 &&
        static_cast<unsigned char>(input[0]) == 0xEF &&
        static_cast<unsigned char>(input[1]) == 0xBB &&
        static_cast<unsigned char>(input[2]) == 0xBF) {
        input.remove_prefix(3);
    }

    std::string out;
    out.reserve(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        if (input[i] == '\r') {
            if (i + 1 < input.size() && input[i + 1] == '\n') {
                ++i;
            }
            out.push_back('\n');
        } else {
            out.push_back(input[i]);
        }
    }
    return out;
}

std::vector<std::string> SplitLines(const std::string& text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (start <= text.size()) {
        const size_t pos = text.find('\n', start);
        if (pos == std::string::npos) {
            if (start < text.size()) {
                lines.emplace_back(text.substr(start));
            }
            break;
        }
        lines.emplace_back(text.substr(start, pos - start));
        start = pos + 1;
    }
    return lines;
}

std::string TrimView(std::string_view sv) {
    size_t b = 0;
    while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b]))) {
        ++b;
    }
    size_t e = sv.size();
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) {
        --e;
    }
    return std::string(sv.substr(b, e - b));
}

// Strips // and /* ... */ comments for directive parsing while tracking block comment state across lines.
std::string StripCommentsForDirectiveScan(std::string_view line, bool& inBlockComment) {
    std::string out;
    out.reserve(line.size());
    size_t i = 0;
    while (i < line.size()) {
        if (inBlockComment) {
            if (i + 1 < line.size() && line[i] == '*' && line[i + 1] == '/') {
                inBlockComment = false;
                out.push_back(' ');
                i += 2;
            } else {
                ++i;
            }
        } else {
            if (i + 1 < line.size() && line[i] == '/' && line[i + 1] == '/') {
                break;
            }
            if (i + 1 < line.size() && line[i] == '/' && line[i + 1] == '*') {
                inBlockComment = true;
                out.push_back(' ');
                i += 2;
            } else {
                out.push_back(line[i]);
                ++i;
            }
        }
    }
    return out;
}

bool ParseIncludeDirective(std::string_view strippedLine, std::string& outPath, bool& outSystemInclude) {
    const std::string trimmed = TrimView(strippedLine);
    if (trimmed.empty() || trimmed[0] != '#') {
        return false;
    }

    size_t pos = 1;
    while (pos < trimmed.size() && std::isspace(static_cast<unsigned char>(trimmed[pos]))) {
        ++pos;
    }
    if (trimmed.compare(pos, 7, "include") != 0) {
        return false;
    }
    pos += 7;
    if (pos >= trimmed.size() || !std::isspace(static_cast<unsigned char>(trimmed[pos]))) {
        return false;
    }
    while (pos < trimmed.size() && std::isspace(static_cast<unsigned char>(trimmed[pos]))) {
        ++pos;
    }
    if (pos >= trimmed.size()) {
        return false;
    }

    const char openDelim = trimmed[pos];
    char closeDelim = '\0';
    if (openDelim == '"') {
        closeDelim = '"';
        outSystemInclude = false;
    } else if (openDelim == '<') {
        closeDelim = '>';
        outSystemInclude = true;
    } else {
        return false;
    }

    const size_t endPos = trimmed.find(closeDelim, pos + 1);
    if (endPos == std::string::npos || endPos == pos + 1) {
        return false;
    }
    outPath = trimmed.substr(pos + 1, endPos - (pos + 1));
    return true;
}

bool IsVersionDirective(std::string_view strippedLine) {
    const std::string trimmed = TrimView(strippedLine);
    if (trimmed.empty() || trimmed[0] != '#') {
        return false;
    }
    size_t pos = 1;
    while (pos < trimmed.size() && std::isspace(static_cast<unsigned char>(trimmed[pos]))) {
        ++pos;
    }
    return trimmed.compare(pos, 7, "version") == 0 &&
           (pos + 7 == trimmed.size() || std::isspace(static_cast<unsigned char>(trimmed[pos + 7])));
}

bool IsPragmaOnceDirective(std::string_view strippedLine) {
    const std::string trimmed = TrimView(strippedLine);
    if (trimmed.empty() || trimmed[0] != '#') {
        return false;
    }
    size_t pos = 1;
    while (pos < trimmed.size() && std::isspace(static_cast<unsigned char>(trimmed[pos]))) {
        ++pos;
    }
    if (trimmed.compare(pos, 6, "pragma") != 0) {
        return false;
    }
    pos += 6;
    if (pos >= trimmed.size() || !std::isspace(static_cast<unsigned char>(trimmed[pos]))) {
        return false;
    }
    while (pos < trimmed.size() && std::isspace(static_cast<unsigned char>(trimmed[pos]))) {
        ++pos;
    }
    return trimmed.compare(pos, 4, "once") == 0 &&
           (pos + 4 == trimmed.size() || std::isspace(static_cast<unsigned char>(trimmed[pos + 4])));
}

void EmitDefines(
    std::ostringstream& out,
    const std::vector<std::pair<std::string, std::string>>& defines)
{
    for (const auto& [defName, defVal] : defines) {
        if (defVal.empty()) {
            out << "#define " << defName << '\n';
        } else {
            out << "#define " << defName << ' ' << defVal << '\n';
        }
    }
}

bool ParseSizeT(std::string_view sv, size_t& outValue) noexcept {
    if (sv.empty()) {
        return false;
    }
    const char* begin = sv.data();
    const char* end = sv.data() + sv.size();
    const auto [ptr, ec] = std::from_chars(begin, end, outValue);
    return ec == std::errc{} && ptr == end;
}

enum class CondDirectiveKind {
    If,
    Ifdef,
    Ifndef,
    Elif,
    Else,
    Endif
};

struct CondFrame {
    bool parentActive = true;
    bool currentActive = true;
    bool anyTaken = false;
    bool allPriorDefinitelyFalse = false;
    bool seenElse = false;
};

std::string_view StripOuterParensAndTrim(std::string_view sv) {
    auto trimSv = [](std::string_view s) {
        size_t b = 0;
        while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
            ++b;
        }
        size_t e = s.size();
        while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) {
            --e;
        }
        return s.substr(b, e - b);
    };

    sv = trimSv(sv);
    while (sv.size() >= 2 && sv.front() == '(' && sv.back() == ')') {
        int depth = 0;
        bool wrapsWhole = true;
        for (size_t i = 0; i < sv.size(); ++i) {
            if (sv[i] == '(') {
                ++depth;
            } else if (sv[i] == ')') {
                --depth;
                if (depth == 0 && i + 1 < sv.size()) {
                    wrapsWhole = false;
                    break;
                }
            }
        }
        if (!wrapsWhole || depth != 0) {
            break;
        }
        sv = trimSv(sv.substr(1, sv.size() - 2));
    }
    return sv;
}

bool IsZeroLiteralExpr(std::string_view expr) {
    const std::string_view inner = StripOuterParensAndTrim(expr);
    return inner == "0" || inner == "false";
}

bool IsOneLiteralExpr(std::string_view expr) {
    const std::string_view inner = StripOuterParensAndTrim(expr);
    return inner == "1" || inner == "true";
}

bool ParseConditionalDirective(
    std::string_view strippedLine,
    CondDirectiveKind& outKind,
    std::string& outExpr)
{
    const std::string trimmed = TrimView(strippedLine);
    if (trimmed.empty() || trimmed[0] != '#') {
        return false;
    }
    size_t pos = 1;
    while (pos < trimmed.size() && std::isspace(static_cast<unsigned char>(trimmed[pos]))) {
        ++pos;
    }
    size_t kwEnd = pos;
    while (kwEnd < trimmed.size() && std::isalpha(static_cast<unsigned char>(trimmed[kwEnd]))) {
        ++kwEnd;
    }
    const std::string_view kw(trimmed.data() + pos, kwEnd - pos);
    const std::string_view rest(trimmed.data() + kwEnd, trimmed.size() - kwEnd);

    if (kw == "if") {
        if (rest.empty() || (!std::isspace(static_cast<unsigned char>(rest[0])) && rest[0] != '(')) {
            return false;
        }
        outKind = CondDirectiveKind::If;
        outExpr = TrimView(rest);
        return true;
    }
    if (kw == "elif") {
        if (rest.empty() || (!std::isspace(static_cast<unsigned char>(rest[0])) && rest[0] != '(')) {
            return false;
        }
        outKind = CondDirectiveKind::Elif;
        outExpr = TrimView(rest);
        return true;
    }
    if (kw == "ifdef") {
        if (rest.empty() || !std::isspace(static_cast<unsigned char>(rest[0]))) {
            return false;
        }
        outKind = CondDirectiveKind::Ifdef;
        outExpr.clear();
        return true;
    }
    if (kw == "ifndef") {
        if (rest.empty() || !std::isspace(static_cast<unsigned char>(rest[0]))) {
            return false;
        }
        outKind = CondDirectiveKind::Ifndef;
        outExpr.clear();
        return true;
    }
    if (kw == "else") {
        if (!TrimView(rest).empty()) {
            return false;
        }
        outKind = CondDirectiveKind::Else;
        outExpr.clear();
        return true;
    }
    if (kw == "endif") {
        if (!TrimView(rest).empty()) {
            return false;
        }
        outKind = CondDirectiveKind::Endif;
        outExpr.clear();
        return true;
    }
    return false;
}

void ApplyConditionalDirective(
    std::vector<CondFrame>& stack,
    CondDirectiveKind kind,
    std::string_view expr)
{
    const bool parentActive = stack.empty() || (stack.back().parentActive && stack.back().currentActive);
    switch (kind) {
        case CondDirectiveKind::If: {
            const bool isZero = IsZeroLiteralExpr(expr);
            const bool isOne = IsOneLiteralExpr(expr);
            stack.push_back(CondFrame{
                parentActive,
                !isZero,
                isOne,
                isZero,
                false
            });
            break;
        }
        case CondDirectiveKind::Ifdef:
        case CondDirectiveKind::Ifndef: {
            stack.push_back(CondFrame{ parentActive, true, false, false, false });
            break;
        }
        case CondDirectiveKind::Elif: {
            if (stack.empty() || stack.back().seenElse) {
                break;
            }
            CondFrame& top = stack.back();
            if (top.anyTaken) {
                top.currentActive = false;
            } else if (IsZeroLiteralExpr(expr)) {
                top.currentActive = false;
            } else if (IsOneLiteralExpr(expr) && top.allPriorDefinitelyFalse) {
                top.currentActive = true;
                top.anyTaken = true;
                top.allPriorDefinitelyFalse = false;
            } else {
                top.currentActive = true;
                top.allPriorDefinitelyFalse = false;
            }
            break;
        }
        case CondDirectiveKind::Else: {
            if (stack.empty() || stack.back().seenElse) {
                break;
            }
            CondFrame& top = stack.back();
            top.seenElse = true;
            if (top.anyTaken) {
                top.currentActive = false;
            } else {
                top.currentActive = true;
            }
            break;
        }
        case CondDirectiveKind::Endif: {
            if (!stack.empty()) {
                stack.pop_back();
            }
            break;
        }
    }
}

bool ReadFileToString(const std::filesystem::path& path, std::string& outText, std::string& outError) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) {
        outError = "Cannot open shader file: " + path.string();
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    outText = oss.str();
    return true;
}

std::string CanonicalKey(const std::filesystem::path& path) {
    std::error_code ec;
    const auto canon = std::filesystem::weakly_canonical(path, ec);
    if (!ec) {
        return canon.generic_string();
    }
    return path.lexically_normal().generic_string();
}

struct PreprocessContext {
    ShaderPreprocessOptions options;
    std::vector<std::string> sourceFiles;
    std::unordered_map<std::string, size_t> pathToId;
    std::unordered_set<std::string> pragmaOnceFiles;
    std::vector<std::string> activeKeys;
    std::vector<std::string> activeDisplayNames;
    std::string errorMessage;

    size_t RegisterSourceFile(const std::string& canonicalKey, const std::string& displayName) {
        auto it = pathToId.find(canonicalKey);
        if (it != pathToId.end()) {
            return it->second;
        }
        const size_t id = sourceFiles.size();
        sourceFiles.push_back(displayName);
        pathToId.emplace(canonicalKey, id);
        return id;
    }

    bool ResolveInclude(
        const std::string& incPathStr,
        bool systemInclude,
        const std::filesystem::path& currentDir,
        std::filesystem::path& outResolved) const
    {
        const std::filesystem::path incPath(incPathStr);
        std::error_code ec;

        if (!systemInclude && !currentDir.empty()) {
            const auto candidate = currentDir / incPath;
            if (std::filesystem::is_regular_file(candidate, ec)) {
                outResolved = candidate;
                return true;
            }
        }

        for (const auto& dir : options.includeDirs) {
            const auto candidate = dir / incPath;
            if (std::filesystem::is_regular_file(candidate, ec)) {
                outResolved = candidate;
                return true;
            }
        }

        return false;
    }

    bool ProcessUnit(
        std::string_view rawSource,
        const std::string& canonicalKey,
        const std::string& displayName,
        const std::filesystem::path& currentDir,
        size_t sourceId,
        bool isRoot,
        std::ostringstream& out)
    {
        activeKeys.push_back(canonicalKey);
        activeDisplayNames.push_back(displayName);

        const std::string normalized = NormalizeNewlinesAndBOM(rawSource);
        const std::vector<std::string> lines = SplitLines(normalized);

        bool inBlockComment = false;
        bool versionEmitted = !isRoot;
        std::vector<CondFrame> condStack;

        if (isRoot && !options.defines.empty()) {
            bool scanBlockComment = false;
            std::vector<CondFrame> scanCondStack;
            bool hasVersion = false;
            for (const std::string& scanLine : lines) {
                const std::string scanStripped = StripCommentsForDirectiveScan(scanLine, scanBlockComment);
                CondDirectiveKind condKind{};
                std::string condExpr;
                if (ParseConditionalDirective(scanStripped, condKind, condExpr)) {
                    ApplyConditionalDirective(scanCondStack, condKind, condExpr);
                    continue;
                }
                const bool scanActive = scanCondStack.empty() ||
                    (scanCondStack.back().parentActive && scanCondStack.back().currentActive);
                if (scanActive && IsVersionDirective(scanStripped)) {
                    hasVersion = true;
                    break;
                }
            }
            if (!hasVersion) {
                EmitDefines(out, options.defines);
                out << "#line 1 " << sourceId << '\n';
                versionEmitted = true;
            }
        }

        for (size_t idx = 0; idx < lines.size(); ++idx) {
            const size_t lineNum = idx + 1;
            const std::string& line = lines[idx];
            const bool wasInBlockComment = inBlockComment;
            const std::string stripped = StripCommentsForDirectiveScan(line, inBlockComment);

            CondDirectiveKind condKind{};
            std::string condExpr;
            if (ParseConditionalDirective(stripped, condKind, condExpr)) {
                ApplyConditionalDirective(condStack, condKind, condExpr);
                out << line << '\n';
                continue;
            }

            const bool isActive = condStack.empty() ||
                (condStack.back().parentActive && condStack.back().currentActive);
            if (!isActive) {
                out << line << '\n';
                continue;
            }

            if (isRoot && !versionEmitted && IsVersionDirective(stripped)) {
                if (inBlockComment) {
                    if (wasInBlockComment) {
                        out << "*/ ";
                    }
                    out << stripped << '\n';
                } else {
                    out << line << '\n';
                }
                EmitDefines(out, options.defines);
                if (inBlockComment) {
                    out << "#line " << lineNum << ' ' << sourceId << '\n';
                    out << "/*\n";
                } else {
                    out << "#line " << (lineNum + 1) << ' ' << sourceId << '\n';
                }
                versionEmitted = true;
                continue;
            }

            if (IsPragmaOnceDirective(stripped)) {
                pragmaOnceFiles.insert(canonicalKey);
                if (wasInBlockComment && !inBlockComment) {
                    out << "*/\n";
                } else if (!wasInBlockComment && inBlockComment) {
                    out << "/*\n";
                } else {
                    out << '\n';
                }
                continue;
            }

            std::string incPath;
            bool systemInclude = false;
            if (ParseIncludeDirective(stripped, incPath, systemInclude)) {
                std::filesystem::path resolved;
                if (!ResolveInclude(incPath, systemInclude, currentDir, resolved)) {
                    std::ostringstream err;
                    err << displayName << ':' << lineNum
                        << ": error: Cannot resolve #include \"" << incPath << '"';
                    errorMessage = err.str();
                    activeKeys.pop_back();
                    activeDisplayNames.pop_back();
                    return false;
                }

                const std::string incKey = CanonicalKey(resolved);
                const std::string incDisplay = resolved.lexically_normal().generic_string();

                const auto cycleIt = std::find(activeKeys.begin(), activeKeys.end(), incKey);
                if (cycleIt != activeKeys.end()) {
                    const size_t startIdx = static_cast<size_t>(cycleIt - activeKeys.begin());
                    std::ostringstream err;
                    err << "Circular #include detected at " << displayName << ':' << lineNum << ": ";
                    for (size_t c = startIdx; c < activeDisplayNames.size(); ++c) {
                        err << activeDisplayNames[c] << " -> ";
                    }
                    err << incDisplay;
                    errorMessage = err.str();
                    activeKeys.pop_back();
                    activeDisplayNames.pop_back();
                    return false;
                }

                if (pragmaOnceFiles.find(incKey) != pragmaOnceFiles.end()) {
                    if (wasInBlockComment) {
                        out << "*/\n";
                    }
                    if (inBlockComment) {
                        out << "#line " << lineNum << ' ' << sourceId << '\n';
                        out << "/*\n";
                    } else {
                        out << "#line " << (lineNum + 1) << ' ' << sourceId << '\n';
                    }
                    continue;
                }

                std::string incSource;
                std::string readErr;
                if (!ReadFileToString(resolved, incSource, readErr)) {
                    std::ostringstream err;
                    err << displayName << ':' << lineNum << ": error: " << readErr;
                    errorMessage = err.str();
                    activeKeys.pop_back();
                    activeDisplayNames.pop_back();
                    return false;
                }

                if (wasInBlockComment) {
                    out << "*/\n";
                }
                const size_t incId = RegisterSourceFile(incKey, incDisplay);
                out << "#line 1 " << incId << '\n';
                const std::filesystem::path incDir =
                    resolved.has_parent_path() ? resolved.parent_path() : std::filesystem::path(".");
                if (!ProcessUnit(incSource, incKey, incDisplay, incDir, incId, false, out)) {
                    activeKeys.pop_back();
                    activeDisplayNames.pop_back();
                    return false;
                }
                if (inBlockComment) {
                    out << "#line " << lineNum << ' ' << sourceId << '\n';
                    out << "/*\n";
                } else {
                    out << "#line " << (lineNum + 1) << ' ' << sourceId << '\n';
                }
                continue;
            }

            out << line << '\n';
        }

        activeKeys.pop_back();
        activeDisplayNames.pop_back();
        return true;
    }
};

} // namespace

ShaderPreprocessResult ShaderPreprocessor::PreprocessFile(
    const std::filesystem::path& filePath,
    const ShaderPreprocessOptions& options)
{
    ShaderPreprocessResult result;
    std::string rawSource;
    std::string readErr;
    if (!ReadFileToString(filePath, rawSource, readErr)) {
        result.errorMessage = readErr;
        return result;
    }

    PreprocessContext ctx;
    ctx.options = options;

    const std::string key = CanonicalKey(filePath);
    const std::string displayName = filePath.lexically_normal().generic_string();
    const size_t rootId = ctx.RegisterSourceFile(key, displayName);

    std::ostringstream out;
    const std::filesystem::path rootDir =
        filePath.has_parent_path() ? filePath.parent_path() : std::filesystem::path(".");
    if (!ctx.ProcessUnit(rawSource, key, displayName, rootDir, rootId, true, out)) {
        result.errorMessage = ctx.errorMessage;
        result.sourceFiles = std::move(ctx.sourceFiles);
        return result;
    }

    result.success = true;
    result.source = out.str();
    result.sourceFiles = std::move(ctx.sourceFiles);
    return result;
}

ShaderPreprocessResult ShaderPreprocessor::PreprocessSource(
    std::string_view source,
    const std::string& virtualName,
    const std::filesystem::path& baseDir,
    const ShaderPreprocessOptions& options)
{
    ShaderPreprocessResult result;
    PreprocessContext ctx;
    ctx.options = options;

    const std::string displayName = virtualName.empty() ? "<memory>" : virtualName;
    const std::string key = "__virtual__:" + displayName;
    const size_t rootId = ctx.RegisterSourceFile(key, displayName);

    std::ostringstream out;
    if (!ctx.ProcessUnit(source, key, displayName, baseDir, rootId, true, out)) {
        result.errorMessage = ctx.errorMessage;
        result.sourceFiles = std::move(ctx.sourceFiles);
        return result;
    }

    result.success = true;
    result.source = out.str();
    result.sourceFiles = std::move(ctx.sourceFiles);
    return result;
}

std::string ShaderPreprocessor::FormatInfoLog(
    std::string_view rawLog,
    const std::vector<std::string>& sourceFiles)
{
    static const std::regex kMesaPattern(R"(^(\d+):(\d+)(\(\d+\))?:\s*(.*)$)");
    static const std::regex kNvidiaPattern(R"(^(\d+)\((\d+)\)\s*:\s*(.*)$)");
    static const std::regex kIntelPattern(R"(^(ERROR|WARNING|NOTE):\s*(\d+):(\d+):\s*(.*)$)");

    std::string normalized = NormalizeNewlinesAndBOM(rawLog);
    std::istringstream iss(normalized);
    std::ostringstream out;
    std::string line;
    bool first = true;

    while (std::getline(iss, line)) {
        if (!first) {
            out << '\n';
        }
        first = false;

        std::smatch match;
        if (std::regex_match(line, match, kMesaPattern)) {
            size_t fileId = 0;
            if (ParseSizeT(match[1].str(), fileId) && fileId < sourceFiles.size()) {
                out << sourceFiles[fileId] << ':' << match[2].str();
                if (match[3].matched) {
                    out << match[3].str();
                }
                out << ": " << match[4].str();
                continue;
            }
        } else if (std::regex_match(line, match, kNvidiaPattern)) {
            size_t fileId = 0;
            if (ParseSizeT(match[1].str(), fileId) && fileId < sourceFiles.size()) {
                out << sourceFiles[fileId] << ':' << match[2].str() << ": " << match[3].str();
                continue;
            }
        } else if (std::regex_match(line, match, kIntelPattern)) {
            size_t fileId = 0;
            if (ParseSizeT(match[2].str(), fileId) && fileId < sourceFiles.size()) {
                out << match[1].str() << ": " << sourceFiles[fileId] << ':'
                    << match[3].str() << ": " << match[4].str();
                continue;
            }
        }

        out << line;
    }

    return out.str();
}

} // namespace RealityTransformer

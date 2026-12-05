#include "rt_usd/usda_io.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace rt::usd {

namespace {

std::string Trim(std::string_view sv) {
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

std::string SanitizeUsdIdentifier(std::string_view raw) {
    std::string out;
    out.reserve(raw.size() + 2);
    for (char c : raw) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) {
        return "Prim";
    }
    if (std::isdigit(static_cast<unsigned char>(out[0]))) {
        out.insert(out.begin(), '_');
    }
    return out;
}

UsdPrimType ParsePrimTypeName(std::string_view typeName) {
    if (typeName == "Xform") return UsdPrimType::Xform;
    if (typeName == "Cube") return UsdPrimType::Cube;
    if (typeName == "Sphere") return UsdPrimType::Sphere;
    if (typeName == "Cylinder") return UsdPrimType::Cylinder;
    if (typeName == "Capsule") return UsdPrimType::Capsule;
    if (typeName == "Mesh") return UsdPrimType::Mesh;
    if (typeName == "Material") return UsdPrimType::Material;
    if (typeName == "Shader") return UsdPrimType::Shader;
    if (typeName == "Scope") return UsdPrimType::Scope;
    if (typeName == "PhysicsScene") return UsdPrimType::PhysicsScene;
    return UsdPrimType::Xform;
}

struct XformOpEntry {
    std::string name;
    std::array<double, 16> matrix{};
    bool valid = false;
};

struct ParsedPrimTemp {
    uint32_t primIndex = 0;
    std::vector<std::string> xformOpOrder;
    std::unordered_map<std::string, std::array<double, 16>> xformOpMatrices;
};

class UsdaParser {
public:
    UsdaParser(std::string_view src, UsdStage& stage)
        : m_Src(src), m_Stage(stage)
    {
    }

    UsdaResult Parse() {
        m_Stage.Clear();

        // Guardrail 3: detect binary PXR-USDC cleanly
        if (m_Src.size() >= 8 && m_Src.substr(0, 8) == "PXR-USDC") {
            return { false,
                "Binary USD (.usdc) files are not supported directly by rt_usd. "
                "Flatten to ASCII .usda first using: python scripts/flatten_usd_stage.py <input.usdc> <output.usda>" };
        }

        SkipWhitespaceAndComments();
        if (m_Pos >= m_Src.size()) {
            return { false, "Empty .usda input" };
        }

        // Optional stage header metadata (...)
        if (Peek() == '(') {
            ParseMetadataBlock(nullptr, true);
        }

        while (true) {
            SkipWhitespaceAndComments();
            if (m_Pos >= m_Src.size()) {
                break;
            }
            if (!ParseStatement(-1, "")) {
                if (!m_Error.empty()) {
                    return { false, m_Error };
                }
                break;
            }
        }

        // Compose dynamic xformOpOrder matrices into TRS on all parsed prims
        for (const auto& tmp : m_PrimTemps) {
            ApplyXformOps(tmp);
        }

        // Link Material/Shader prims into UsdStage::materials cleanly
        SyncMaterialPrims();

        return { true, "" };
    }

private:
    char Peek(size_t offset = 0) const {
        return (m_Pos + offset < m_Src.size()) ? m_Src[m_Pos + offset] : '\0';
    }

    bool Eof() const { return m_Pos >= m_Src.size(); }

    void SkipWhitespaceAndComments() {
        while (!Eof()) {
            const char c = Peek();
            if (std::isspace(static_cast<unsigned char>(c))) {
                ++m_Pos;
            } else if (c == '#') {
                while (!Eof() && Peek() != '\n') {
                    ++m_Pos;
                }
            } else if (c == '/' && Peek(1) == '/') {
                while (!Eof() && Peek() != '\n') {
                    ++m_Pos;
                }
            } else if (c == '/' && Peek(1) == '*') {
                m_Pos += 2;
                while (!Eof() && !(Peek() == '*' && Peek(1) == '/')) {
                    ++m_Pos;
                }
                if (!Eof()) {
                    m_Pos += 2;
                }
            } else {
                break;
            }
        }
    }

    std::string ParseIdentifier() {
        SkipWhitespaceAndComments();
        const size_t start = m_Pos;
        while (!Eof()) {
            const char c = Peek();
            if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == ':' || c == '.' || c == '-') {
                ++m_Pos;
            } else {
                break;
            }
        }
        return std::string(m_Src.substr(start, m_Pos - start));
    }

    bool ParseQuotedString(std::string& out) {
        SkipWhitespaceAndComments();
        if (Peek() != '"') {
            return false;
        }
        ++m_Pos;
        out.clear();
        while (!Eof() && Peek() != '"') {
            if (Peek() == '\\' && m_Pos + 1 < m_Src.size()) {
                ++m_Pos;
            }
            out.push_back(m_Src[m_Pos++]);
        }
        if (Peek() == '"') {
            ++m_Pos;
            return true;
        }
        return false;
    }

    bool ParsePathTarget(std::string& out) {
        SkipWhitespaceAndComments();
        if (Peek() != '<') {
            return false;
        }
        ++m_Pos;
        const size_t start = m_Pos;
        while (!Eof() && Peek() != '>') {
            ++m_Pos;
        }
        out = Trim(m_Src.substr(start, m_Pos - start));
        if (Peek() == '>') {
            ++m_Pos;
            return true;
        }
        return false;
    }

    bool ParseDouble(double& out) {
        SkipWhitespaceAndComments();
        const size_t start = m_Pos;
        if (Peek() == '+' || Peek() == '-') {
            ++m_Pos;
        }
        bool hasDigit = false;
        while (!Eof() && (std::isdigit(static_cast<unsigned char>(Peek())) || Peek() == '.')) {
            if (std::isdigit(static_cast<unsigned char>(Peek()))) {
                hasDigit = true;
            }
            ++m_Pos;
        }
        if (hasDigit && (Peek() == 'e' || Peek() == 'E')) {
            ++m_Pos;
            if (Peek() == '+' || Peek() == '-') {
                ++m_Pos;
            }
            while (!Eof() && std::isdigit(static_cast<unsigned char>(Peek()))) {
                ++m_Pos;
            }
        }
        if (!hasDigit) {
            m_Pos = start;
            return false;
        }
        const std::string token(m_Src.substr(start, m_Pos - start));
        char* endPtr = nullptr;
        out = std::strtod(token.c_str(), &endPtr);
        return endPtr != token.c_str();
    }

    void SkipBalanced(char openCh, char closeCh) {
        SkipWhitespaceAndComments();
        if (Peek() != openCh) {
            return;
        }
        int depth = 0;
        bool inStr = false;
        while (!Eof()) {
            const char c = m_Src[m_Pos++];
            if (c == '"' && (m_Pos < 2 || m_Src[m_Pos - 2] != '\\')) {
                inStr = !inStr;
            } else if (!inStr) {
                if (c == openCh) {
                    ++depth;
                } else if (c == closeCh) {
                    --depth;
                    if (depth <= 0) {
                        return;
                    }
                }
            }
        }
    }

    void SkipToEndOfLineOrDelimiter() {
        bool inStr = false;
        int paren = 0;
        int bracket = 0;
        while (!Eof()) {
            const char c = Peek();
            if (c == '"' && (m_Pos == 0 || m_Src[m_Pos - 1] != '\\')) {
                inStr = !inStr;
                ++m_Pos;
            } else if (!inStr) {
                if (c == '(') { ++paren; ++m_Pos; }
                else if (c == ')') {
                    if (paren == 0) return;
                    --paren; ++m_Pos;
                } else if (c == '[') { ++bracket; ++m_Pos; }
                else if (c == ']') {
                    if (bracket == 0) return;
                    --bracket; ++m_Pos;
                } else if (c == '}' && paren == 0 && bracket == 0) {
                    return;
                } else if ((c == '\n' || c == ';') && paren == 0 && bracket == 0) {
                    if (c == ';') ++m_Pos;
                    return;
                } else {
                    ++m_Pos;
                }
            } else {
                ++m_Pos;
            }
        }
    }

    bool ParseTupleDoubles(std::vector<double>& out) {
        SkipWhitespaceAndComments();
        if (Peek() != '(') {
            return false;
        }
        ++m_Pos;
        out.clear();
        while (!Eof()) {
            SkipWhitespaceAndComments();
            if (Peek() == ')') {
                ++m_Pos;
                return true;
            }
            if (Peek() == '(') {
                // Nested tuple (e.g. matrix4d rows)
                std::vector<double> sub;
                if (!ParseTupleDoubles(sub)) {
                    return false;
                }
                out.insert(out.end(), sub.begin(), sub.end());
            } else {
                double v = 0.0;
                if (!ParseDouble(v)) {
                    SkipBalanced('(', ')');
                    return false;
                }
                out.push_back(v);
            }
            SkipWhitespaceAndComments();
            if (Peek() == ',') {
                ++m_Pos;
            }
        }
        return false;
    }

    bool ParseStringArray(std::vector<std::string>& out) {
        SkipWhitespaceAndComments();
        if (Peek() != '[') {
            return false;
        }
        ++m_Pos;
        out.clear();
        while (!Eof()) {
            SkipWhitespaceAndComments();
            if (Peek() == ']') {
                ++m_Pos;
                return true;
            }
            std::string s;
            if (!ParseQuotedString(s)) {
                while (!Eof() && Peek() != ']') ++m_Pos;
                if (Peek() == ']') ++m_Pos;
                return false;
            }
            out.push_back(std::move(s));
            SkipWhitespaceAndComments();
            if (Peek() == ',') {
                ++m_Pos;
            }
        }
        return false;
    }

    bool ParseIntArray(std::vector<int32_t>& out) {
        SkipWhitespaceAndComments();
        if (Peek() != '[') {
            return false;
        }
        ++m_Pos;
        out.clear();
        while (!Eof()) {
            SkipWhitespaceAndComments();
            if (Peek() == ']') {
                ++m_Pos;
                return true;
            }
            double v = 0.0;
            if (!ParseDouble(v)) {
                while (!Eof() && Peek() != ']') ++m_Pos;
                if (Peek() == ']') ++m_Pos;
                return false;
            }
            out.push_back(static_cast<int32_t>(std::llround(v)));
            SkipWhitespaceAndComments();
            if (Peek() == ',') {
                ++m_Pos;
            }
        }
        return false;
    }

    bool ParseVec3Array(std::vector<std::array<float, 3>>& out) {
        SkipWhitespaceAndComments();
        if (Peek() != '[') {
            return false;
        }
        ++m_Pos;
        out.clear();
        while (!Eof()) {
            SkipWhitespaceAndComments();
            if (Peek() == ']') {
                ++m_Pos;
                return true;
            }
            std::vector<double> tup;
            if (!ParseTupleDoubles(tup) || tup.size() < 3) {
                while (!Eof() && Peek() != ']') ++m_Pos;
                if (Peek() == ']') ++m_Pos;
                return false;
            }
            out.push_back({
                static_cast<float>(tup[0]),
                static_cast<float>(tup[1]),
                static_cast<float>(tup[2])
            });
            SkipWhitespaceAndComments();
            if (Peek() == ',') {
                ++m_Pos;
            }
        }
        return false;
    }

    void WarnUnsupportedArc(const std::string& arcName, const std::string& context) {
        m_Stage.warnings.push_back(
            "Unsupported OpenUSD composition arc '" + arcName + "' in " + context +
            " (rt_usd targets flattened .usda stages; flatten with scripts/flatten_usd_stage.py)");
    }

    void ParseMetadataBlock(UsdPrim* prim, bool isStageHeader, std::string* outInterpolation = nullptr) {
        SkipWhitespaceAndComments();
        if (Peek() != '(') {
            return;
        }
        ++m_Pos;
        while (!Eof()) {
            SkipWhitespaceAndComments();
            if (Peek() == ')') {
                ++m_Pos;
                return;
            }
            std::string kw = ParseIdentifier();
            if (kw.empty()) {
                ++m_Pos;
                continue;
            }
            // Handle list-op prefixes: prepend / append / add / delete / explicit
            if (kw == "prepend" || kw == "append" || kw == "add" || kw == "delete" || kw == "explicit") {
                kw = ParseIdentifier();
            }

            SkipWhitespaceAndComments();
            if (Peek() == '=') {
                ++m_Pos;
                SkipWhitespaceAndComments();

                if (kw == "references" || kw == "payload" || kw == "subLayers" || kw == "variantSets" || kw == "variants") {
                    WarnUnsupportedArc(kw, isStageHeader ? "stage header" : (prim ? prim->path : "prim"));
                    if (Peek() == '[') SkipBalanced('[', ']');
                    else if (Peek() == '{') SkipBalanced('{', '}');
                    else SkipToEndOfLineOrDelimiter();
                } else if (isStageHeader && kw == "upAxis") {
                    std::string axis;
                    if (ParseQuotedString(axis)) {
                        m_Stage.up_axis = (axis == "Z" || axis == "z") ? UpAxis::Z : UpAxis::Y;
                    }
                } else if (isStageHeader && kw == "metersPerUnit") {
                    double mpu = 1.0;
                    if (ParseDouble(mpu) && mpu > 0.0) {
                        m_Stage.meters_per_unit = static_cast<float>(mpu);
                    }
                } else if (isStageHeader && kw == "defaultPrim") {
                    ParseQuotedString(m_Stage.default_prim);
                } else if (kw == "apiSchemas" && prim != nullptr) {
                    std::vector<std::string> schemas;
                    if (ParseStringArray(schemas)) {
                        for (const auto& s : schemas) {
                            if (s == "PhysicsRigidBodyAPI") {
                                prim->physics.has_rigid_body = true;
                                prim->physics.is_static = false;
                            } else if (s == "PhysicsCollisionAPI") {
                                prim->physics.has_collider = true;
                            } else if (s == "PhysicsMaterialAPI") {
                                m_PhysicsMatApiPrims[prim->path] = true;
                            }
                        }
                    }
                } else if (kw == "interpolation" && outInterpolation != nullptr) {
                    ParseQuotedString(*outInterpolation);
                } else {
                    if (Peek() == '{') SkipBalanced('{', '}');
                    else if (Peek() == '[') SkipBalanced('[', ']');
                    else if (Peek() == '(') SkipBalanced('(', ')');
                    else SkipToEndOfLineOrDelimiter();
                }
            } else {
                if (Peek() == '{') SkipBalanced('{', '}');
                else if (Peek() == '[') SkipBalanced('[', ']');
                else SkipToEndOfLineOrDelimiter();
            }
        }
    }

    bool ParseStatement(int32_t parentIdx, const std::string& parentPath) {
        SkipWhitespaceAndComments();
        if (Eof() || Peek() == '}') {
            return false;
        }

        const size_t stmtStart = m_Pos;
        std::string tok = ParseIdentifier();
        if (tok.empty()) {
            ++m_Pos;
            return true;
        }

        // Composition arc blocks inside prims
        if (tok == "over" || tok == "class" || tok == "variantSet") {
            WarnUnsupportedArc(tok, parentPath.empty() ? "root" : parentPath);
            // Skip header and optional {...} block
            while (!Eof() && Peek() != '{' && Peek() != '\n') {
                if (Peek() == '(') SkipBalanced('(', ')');
                else ++m_Pos;
            }
            if (Peek() == '{') {
                SkipBalanced('{', '}');
            }
            return true;
        }

        if (tok == "def") {
            return ParseDefPrim(parentIdx, parentPath);
        }

        if (parentIdx < 0) {
            SkipToEndOfLineOrDelimiter();
            return true;
        }

        // Attribute or Relationship inside a prim
        m_Pos = stmtStart;
        ParsePrimMember(static_cast<uint32_t>(parentIdx));
        return true;
    }

    bool ParseDefPrim(int32_t /*parentIdx*/, const std::string& parentPath) {
        SkipWhitespaceAndComments();
        std::string typeName;
        std::string primName;

        if (Peek() == '"') {
            // Untyped `def "Name"`
            if (!ParseQuotedString(primName)) {
                m_Error = "Expected quoted prim name after 'def'";
                return false;
            }
            typeName = "Xform";
        } else {
            typeName = ParseIdentifier();
            if (!ParseQuotedString(primName)) {
                m_Error = "Expected quoted prim name after 'def " + typeName + "'";
                return false;
            }
        }

        UsdPrim prim;
        prim.name = primName;
        prim.parent_path = parentPath;
        prim.path = parentPath.empty() ? ("/" + primName) : (parentPath + "/" + primName);
        prim.type = ParsePrimTypeName(typeName);
        prim.axis = (m_Stage.up_axis == UpAxis::Z) ? 'Z' : 'Y';

        const uint32_t primIdx = m_Stage.AddPrim(std::move(prim));
        m_PrimTemps.push_back(ParsedPrimTemp{ primIdx, {}, {} });
        const size_t tempSlot = m_PrimTemps.size() - 1;
        m_PrimToTemp[primIdx] = tempSlot;

        SkipWhitespaceAndComments();
        if (Peek() == '(') {
            ParseMetadataBlock(&m_Stage.prims[primIdx], false);
        }

        SkipWhitespaceAndComments();
        if (Peek() != '{') {
            m_Error = "Expected '{' opening prim body for " + m_Stage.prims[primIdx].path;
            return false;
        }
        ++m_Pos; // consume '{'

        const std::string myPath = m_Stage.prims[primIdx].path;
        while (!Eof()) {
            SkipWhitespaceAndComments();
            if (Peek() == '}') {
                ++m_Pos;
                break;
            }
            if (!ParseStatement(static_cast<int32_t>(primIdx), myPath)) {
                if (!m_Error.empty()) {
                    return false;
                }
                break;
            }
        }
        return true;
    }

    void ParsePrimMember(uint32_t primIdx) {
        // Parse qualifiers + type + attribute name up to '=' or '(' or newline
        std::vector<std::string> tokens;
        bool isRel = false;

        while (!Eof()) {
            SkipWhitespaceAndComments();
            const char c = Peek();
            if (c == '=' || c == '(' || c == '\n' || c == '}' || c == ';') {
                break;
            }
            if (c == '[') {
                // Array type suffix `[]` on type token
                SkipBalanced('[', ']');
                if (!tokens.empty()) {
                    tokens.back() += "[]";
                }
                continue;
            }
            std::string t = ParseIdentifier();
            if (t.empty()) {
                ++m_Pos;
                continue;
            }
            if (t == "rel") {
                isRel = true;
            }
            tokens.push_back(std::move(t));
        }

        if (tokens.empty()) {
            SkipToEndOfLineOrDelimiter();
            return;
        }

        const std::string attrName = tokens.back();
        const std::string typeToken = (tokens.size() >= 2) ? tokens[tokens.size() - 2] : "";

        SkipWhitespaceAndComments();
        if (Peek() != '=') {
            // Declaration without value (e.g. `token outputs:surface`)
            if (Peek() == '(') {
                SkipBalanced('(', ')');
            }
            SkipToEndOfLineOrDelimiter();
            return;
        }
        ++m_Pos; // consume '='
        SkipWhitespaceAndComments();

        UsdPrim& prim = m_Stage.prims[primIdx];
        auto& tmp = m_PrimTemps[m_PrimToTemp[primIdx]];

        // Relationships
        if (isRel) {
            std::string target;
            if (ParsePathTarget(target)) {
                if (attrName == "material:binding") {
                    prim.material_binding = target;
                } else if (attrName == "material:binding:physics") {
                    prim.physics.physics_material_binding = target;
                }
            }
            SkipToEndOfLineOrDelimiter();
            return;
        }

        // Transform ops
        if (attrName == "xformOpOrder") {
            ParseStringArray(tmp.xformOpOrder);
            SkipToEndOfLineOrDelimiter();
            return;
        }
        if (attrName.rfind("xformOp:translate", 0) == 0) {
            std::vector<double> v;
            if (ParseTupleDoubles(v) && v.size() >= 3) {
                tmp.xformOpMatrices[attrName] = FrameTransform::ComposeUsdRowMajorMatrix4d(
                    { static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2]) },
                    { 0.0f, 0.0f, 0.0f, 1.0f },
                    { 1.0f, 1.0f, 1.0f });
            }
            SkipToEndOfLineOrDelimiter();
            return;
        }
        if (attrName.rfind("xformOp:orient", 0) == 0) {
            std::vector<double> v;
            if (ParseTupleDoubles(v) && v.size() >= 4) {
                // OpenUSD quatf/quatd is (w, x, y, z)!
                const auto qXYZW = FrameTransform::QuatWXYZToXYZW({
                    static_cast<float>(v[0]),
                    static_cast<float>(v[1]),
                    static_cast<float>(v[2]),
                    static_cast<float>(v[3])
                });
                tmp.xformOpMatrices[attrName] = FrameTransform::ComposeUsdRowMajorMatrix4d(
                    { 0.0f, 0.0f, 0.0f }, qXYZW, { 1.0f, 1.0f, 1.0f });
            }
            SkipToEndOfLineOrDelimiter();
            return;
        }
        if (attrName.rfind("xformOp:rotateXYZ", 0) == 0) {
            std::vector<double> v;
            if (ParseTupleDoubles(v) && v.size() >= 3) {
                const auto qXYZW = FrameTransform::EulerXYZDegreesToQuatXYZW({
                    static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2])
                });
                tmp.xformOpMatrices[attrName] = FrameTransform::ComposeUsdRowMajorMatrix4d(
                    { 0.0f, 0.0f, 0.0f }, qXYZW, { 1.0f, 1.0f, 1.0f });
            }
            SkipToEndOfLineOrDelimiter();
            return;
        }
        if (attrName.rfind("xformOp:rotateX", 0) == 0 ||
            attrName.rfind("xformOp:rotateY", 0) == 0 ||
            attrName.rfind("xformOp:rotateZ", 0) == 0) {
            double deg = 0.0;
            if (ParseDouble(deg)) {
                std::array<float, 3> e{ 0.0f, 0.0f, 0.0f };
                if (attrName.rfind("xformOp:rotateX", 0) == 0) e[0] = static_cast<float>(deg);
                else if (attrName.rfind("xformOp:rotateY", 0) == 0) e[1] = static_cast<float>(deg);
                else e[2] = static_cast<float>(deg);
                const auto qXYZW = FrameTransform::EulerXYZDegreesToQuatXYZW(e);
                tmp.xformOpMatrices[attrName] = FrameTransform::ComposeUsdRowMajorMatrix4d(
                    { 0.0f, 0.0f, 0.0f }, qXYZW, { 1.0f, 1.0f, 1.0f });
            }
            SkipToEndOfLineOrDelimiter();
            return;
        }
        if (attrName.rfind("xformOp:scale", 0) == 0) {
            std::vector<double> v;
            if (ParseTupleDoubles(v) && v.size() >= 3) {
                tmp.xformOpMatrices[attrName] = FrameTransform::ComposeUsdRowMajorMatrix4d(
                    { 0.0f, 0.0f, 0.0f },
                    { 0.0f, 0.0f, 0.0f, 1.0f },
                    { static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2]) });
            }
            SkipToEndOfLineOrDelimiter();
            return;
        }
        if (attrName.rfind("xformOp:transform", 0) == 0 || typeToken == "matrix4d") {
            std::vector<double> v;
            if (ParseTupleDoubles(v) && v.size() >= 16) {
                std::array<double, 16> m{};
                for (size_t i = 0; i < 16; ++i) {
                    m[i] = v[i];
                }
                tmp.xformOpMatrices[attrName] = m;
            }
            SkipToEndOfLineOrDelimiter();
            return;
        }

        // Visibility & UsdGeom parameters
        if (attrName == "visibility") {
            std::string vis;
            if (ParseQuotedString(vis)) {
                prim.visible = (vis != "invisible");
            }
            SkipToEndOfLineOrDelimiter();
            return;
        }
        if (attrName == "size") {
            double v = 2.0;
            if (ParseDouble(v) && v > 0.0) prim.size = static_cast<float>(v);
            SkipToEndOfLineOrDelimiter();
            return;
        }
        if (attrName == "radius") {
            double v = 1.0;
            if (ParseDouble(v) && v > 0.0) prim.radius = static_cast<float>(v);
            SkipToEndOfLineOrDelimiter();
            return;
        }
        if (attrName == "height") {
            double v = 2.0;
            if (ParseDouble(v) && v > 0.0) prim.height = static_cast<float>(v);
            SkipToEndOfLineOrDelimiter();
            return;
        }
        if (attrName == "axis") {
            std::string ax;
            if (ParseQuotedString(ax) && !ax.empty()) {
                prim.axis = static_cast<char>(std::toupper(static_cast<unsigned char>(ax[0])));
            }
            SkipToEndOfLineOrDelimiter();
            return;
        }

        // UsdGeomMesh data (points, normals + interpolation metadata, faceVertexCounts/Indices)
        if (attrName == "points") {
            ParseVec3Array(prim.mesh.points);
            SkipToEndOfLineOrDelimiter();
            return;
        }
        if (attrName == "normals") {
            ParseVec3Array(prim.mesh.normals);
            SkipWhitespaceAndComments();
            if (Peek() == '(') {
                std::string interp;
                ParseMetadataBlock(nullptr, false, &interp);
                if (interp == "faceVarying") prim.mesh.normal_interpolation = UsdNormalInterpolation::FaceVarying;
                else if (interp == "uniform") prim.mesh.normal_interpolation = UsdNormalInterpolation::Uniform;
                else if (interp == "constant") prim.mesh.normal_interpolation = UsdNormalInterpolation::Constant;
                else prim.mesh.normal_interpolation = UsdNormalInterpolation::Vertex;
            }
            SkipToEndOfLineOrDelimiter();
            return;
        }
        if (attrName == "faceVertexCounts") {
            ParseIntArray(prim.mesh.face_vertex_counts);
            SkipToEndOfLineOrDelimiter();
            return;
        }
        if (attrName == "faceVertexIndices") {
            ParseIntArray(prim.mesh.face_vertex_indices);
            SkipToEndOfLineOrDelimiter();
            return;
        }

        // UsdPhysics attributes on body/collider prims OR PhysicsMaterialAPI on Material prims
        if (attrName == "physics:rigidBodyEnabled") {
            const std::string val = ParseIdentifier();
            prim.physics.has_rigid_body = (val == "true" || val == "1");
            prim.physics.is_static = !prim.physics.has_rigid_body;
            SkipToEndOfLineOrDelimiter();
            return;
        }
        if (attrName == "physics:kinematicEnabled") {
            const std::string val = ParseIdentifier();
            prim.physics.kinematic = (val == "true" || val == "1");
            if (prim.physics.kinematic) {
                prim.physics.is_static = true;
            }
            SkipToEndOfLineOrDelimiter();
            return;
        }
        if (attrName == "physics:collisionEnabled") {
            const std::string val = ParseIdentifier();
            prim.physics.has_collider = (val == "true" || val == "1");
            SkipToEndOfLineOrDelimiter();
            return;
        }
        if (attrName == "physics:mass") {
            double v = 1.0;
            if (ParseDouble(v) && v >= 0.0) {
                prim.physics.mass = static_cast<float>(v);
            }
            SkipToEndOfLineOrDelimiter();
            return;
        }
        if (attrName == "physics:velocity") {
            std::vector<double> v;
            if (ParseTupleDoubles(v) && v.size() >= 3) {
                prim.physics.linear_velocity = {
                    static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2])
                };
            }
            SkipToEndOfLineOrDelimiter();
            return;
        }
        if (attrName == "physics:angularVelocity") {
            std::vector<double> v;
            if (ParseTupleDoubles(v) && v.size() >= 3) {
                prim.physics.angular_velocity = {
                    static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2])
                };
            }
            SkipToEndOfLineOrDelimiter();
            return;
        }
        if (attrName == "physics:staticFriction" ||
            attrName == "physics:dynamicFriction" ||
            attrName == "physics:restitution") {
            double v = 0.0;
            if (ParseDouble(v)) {
                if (prim.type == UsdPrimType::Material || m_PhysicsMatApiPrims[prim.path]) {
                    auto& pm = m_PendingPhysicsMats[prim.path];
                    pm.has_physics_material = true;
                    if (attrName == "physics:staticFriction") pm.static_friction = static_cast<float>(v);
                    else if (attrName == "physics:dynamicFriction") pm.dynamic_friction = static_cast<float>(v);
                    else pm.restitution = static_cast<float>(v);
                } else {
                    prim.physics.has_inline_friction_fallback = true;
                    if (attrName == "physics:staticFriction") prim.physics.static_friction = static_cast<float>(v);
                    else if (attrName == "physics:dynamicFriction") prim.physics.dynamic_friction = static_cast<float>(v);
                    else prim.physics.restitution = static_cast<float>(v);
                }
            }
            SkipToEndOfLineOrDelimiter();
            return;
        }

        // UsdShade Shader (UsdPreviewSurface) inputs
        if (prim.type == UsdPrimType::Shader) {
            auto& sh = m_PendingShaders[prim.path];
            sh.parent_material_path = prim.parent_path;
            if (attrName == "info:id") {
                ParseQuotedString(sh.info_id);
            } else if (attrName == "inputs:diffuseColor") {
                std::vector<double> v;
                if (ParseTupleDoubles(v) && v.size() >= 3) {
                    sh.diffuse_color = { static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2]) };
                }
            } else if (attrName == "inputs:emissiveColor") {
                std::vector<double> v;
                if (ParseTupleDoubles(v) && v.size() >= 3) {
                    sh.emissive_color = { static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2]) };
                    const float maxC = std::max({ sh.emissive_color[0], sh.emissive_color[1], sh.emissive_color[2] });
                    if (maxC > 1.0f) {
                        sh.emissive_intensity = maxC;
                        sh.emissive_color[0] /= maxC;
                        sh.emissive_color[1] /= maxC;
                        sh.emissive_color[2] /= maxC;
                    } else if (maxC > 0.0f && sh.emissive_intensity <= 0.0f) {
                        sh.emissive_intensity = 1.0f;
                    }
                }
            } else if (attrName == "inputs:roughness") {
                double v = 0.5;
                if (ParseDouble(v)) sh.roughness = static_cast<float>(v);
            } else if (attrName == "inputs:metallic") {
                double v = 0.0;
                if (ParseDouble(v)) sh.metallic = static_cast<float>(v);
            } else if (attrName == "inputs:ior") {
                double v = 1.5;
                if (ParseDouble(v)) sh.ior = static_cast<float>(v);
            } else if (attrName == "inputs:opacity") {
                double v = 1.0;
                if (ParseDouble(v)) sh.opacity = static_cast<float>(v);
            }
            SkipToEndOfLineOrDelimiter();
            return;
        }

        // Material outputs:surface.connect = </World/Materials/Foo/PreviewSurface.outputs:surface>
        if (prim.type == UsdPrimType::Material && attrName == "outputs:surface.connect") {
            std::string target;
            if (ParsePathTarget(target)) {
                const size_t dotPos = target.find('.');
                m_MaterialSurfaceTarget[prim.path] = (dotPos != std::string::npos) ? target.substr(0, dotPos) : target;
            }
            SkipToEndOfLineOrDelimiter();
            return;
        }

        // Skip any remaining attribute value safely
        if (Peek() == '[') SkipBalanced('[', ']');
        else if (Peek() == '(') SkipBalanced('(', ')');
        else if (Peek() == '{') SkipBalanced('{', '}');
        SkipToEndOfLineOrDelimiter();
    }

    void ApplyXformOps(const ParsedPrimTemp& tmp) {
        if (tmp.xformOpMatrices.empty()) {
            return;
        }
        std::vector<std::string> order = tmp.xformOpOrder;
        if (order.empty()) {
            // Canonical fallback order if xformOpOrder was omitted
            for (const char* k : { "xformOp:transform", "xformOp:translate", "xformOp:orient",
                                   "xformOp:rotateXYZ", "xformOp:rotateZ", "xformOp:rotateY",
                                   "xformOp:rotateX", "xformOp:scale" }) {
                if (tmp.xformOpMatrices.count(k)) {
                    order.emplace_back(k);
                }
            }
        }

        // OpenUSD row-vector composition: M_total = M_last * ... * M_first
        std::array<double, 16> composed = {
            1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            0, 0, 0, 1
        };
        bool anyApplied = false;
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            const auto found = tmp.xformOpMatrices.find(*it);
            if (found != tmp.xformOpMatrices.end()) {
                composed = FrameTransform::MultiplyUsdRowMajorMatrix4d(composed, found->second);
                anyApplied = true;
            }
        }
        if (anyApplied) {
            UsdPrim& p = m_Stage.prims[tmp.primIndex];
            FrameTransform::DecomposeUsdRowMajorMatrix4d(composed, p.translate, p.orient_xyzw, p.scale);
        }
    }

    struct PendingShader {
        std::string parent_material_path;
        std::string info_id;
        std::array<float, 3> diffuse_color{ 0.8f, 0.8f, 0.8f };
        float roughness = 0.5f;
        float metallic = 0.0f;
        float ior = 1.5f;
        float opacity = 1.0f;
        std::array<float, 3> emissive_color{ 0.0f, 0.0f, 0.0f };
        float emissive_intensity = 0.0f;
    };

    void SyncMaterialPrims() {
        for (const auto& prim : m_Stage.prims) {
            if (prim.type != UsdPrimType::Material) {
                continue;
            }
            UsdMaterial mat;
            mat.path = prim.path;
            mat.name = prim.name;

            // Find connected PreviewSurface shader (via outputs:surface.connect or direct child)
            const PendingShader* shader = nullptr;
            if (const auto it = m_MaterialSurfaceTarget.find(prim.path); it != m_MaterialSurfaceTarget.end()) {
                if (const auto sit = m_PendingShaders.find(it->second); sit != m_PendingShaders.end()) {
                    shader = &sit->second;
                }
            }
            if (shader == nullptr) {
                for (const auto& [spath, sdata] : m_PendingShaders) {
                    if (sdata.parent_material_path == prim.path) {
                        shader = &sdata;
                        break;
                    }
                }
            }
            if (shader != nullptr) {
                mat.diffuse_color = shader->diffuse_color;
                mat.roughness = shader->roughness;
                mat.metallic = shader->metallic;
                mat.ior = shader->ior;
                mat.opacity = shader->opacity;
                mat.emissive_color = shader->emissive_color;
                mat.emissive_intensity = shader->emissive_intensity;
            }

            if (const auto pit = m_PendingPhysicsMats.find(prim.path); pit != m_PendingPhysicsMats.end()) {
                mat.physics_material = pit->second;
            }

            m_Stage.AddMaterial(std::move(mat));
        }
    }

    std::string_view m_Src;
    UsdStage& m_Stage;
    size_t m_Pos = 0;
    std::string m_Error;

    std::vector<ParsedPrimTemp> m_PrimTemps;
    std::unordered_map<uint32_t, size_t> m_PrimToTemp;
    std::unordered_map<std::string, PendingShader> m_PendingShaders;
    std::unordered_map<std::string, std::string> m_MaterialSurfaceTarget;
    std::unordered_map<std::string, UsdPhysicsMaterial> m_PendingPhysicsMats;
    std::unordered_map<std::string, bool> m_PhysicsMatApiPrims;
};

void Indent(std::ostringstream& oss, int depth) {
    for (int i = 0; i < depth; ++i) {
        oss << "    ";
    }
}

void WritePrimRecursive(std::ostringstream& oss, const UsdStage& stage, uint32_t primIdx, int depth, bool skipMaterialsScope) {
    const UsdPrim& prim = stage.prims[primIdx];
    if (prim.type == UsdPrimType::Material || prim.type == UsdPrimType::Shader) {
        return;
    }
    if (skipMaterialsScope && prim.type == UsdPrimType::Scope && prim.name == "Materials") {
        return;
    }

    // Gather spec-compliant apiSchemas for this prim
    std::vector<std::string> schemas;
    if (!prim.material_binding.empty() || !prim.physics.physics_material_binding.empty()) {
        schemas.emplace_back("MaterialBindingAPI");
    }
    if (prim.physics.has_rigid_body) {
        schemas.emplace_back("PhysicsRigidBodyAPI");
        if (prim.physics.mass > 0.0f) {
            schemas.emplace_back("PhysicsMassAPI");
        }
    }
    if (prim.physics.has_collider) {
        schemas.emplace_back("PhysicsCollisionAPI");
    }

    Indent(oss, depth);
    oss << "def " << UsdPrimTypeToString(prim.type) << " \"" << SanitizeUsdIdentifier(prim.name) << "\"";
    if (!schemas.empty()) {
        oss << " (\n";
        Indent(oss, depth + 1);
        oss << "prepend apiSchemas = [";
        for (size_t i = 0; i < schemas.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << "\"" << schemas[i] << "\"";
        }
        oss << "]\n";
        Indent(oss, depth);
        oss << ")";
    }
    oss << "\n";
    Indent(oss, depth);
    oss << "{\n";

    if (!prim.visible) {
        Indent(oss, depth + 1);
        oss << "token visibility = \"invisible\"\n";
    }

    // Geometry-specific authored attributes
    if (prim.type == UsdPrimType::Cube) {
        Indent(oss, depth + 1);
        oss << "double size = " << prim.size << "\n";
    } else if (prim.type == UsdPrimType::Sphere) {
        Indent(oss, depth + 1);
        oss << "double radius = " << prim.radius << "\n";
    } else if (prim.type == UsdPrimType::Cylinder || prim.type == UsdPrimType::Capsule) {
        Indent(oss, depth + 1);
        oss << "double radius = " << prim.radius << "\n";
        Indent(oss, depth + 1);
        oss << "double height = " << prim.height << "\n";
        Indent(oss, depth + 1);
        oss << "token axis = \"" << prim.axis << "\"\n";
    } else if (prim.type == UsdPrimType::Mesh && !prim.mesh.points.empty()) {
        Indent(oss, depth + 1);
        oss << "int[] faceVertexCounts = [";
        for (size_t i = 0; i < prim.mesh.face_vertex_counts.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << prim.mesh.face_vertex_counts[i];
        }
        oss << "]\n";

        Indent(oss, depth + 1);
        oss << "int[] faceVertexIndices = [";
        for (size_t i = 0; i < prim.mesh.face_vertex_indices.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << prim.mesh.face_vertex_indices[i];
        }
        oss << "]\n";

        Indent(oss, depth + 1);
        oss << "point3f[] points = [";
        for (size_t i = 0; i < prim.mesh.points.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << "(" << prim.mesh.points[i][0] << ", " << prim.mesh.points[i][1] << ", " << prim.mesh.points[i][2] << ")";
        }
        oss << "]\n";

        if (!prim.mesh.normals.empty()) {
            Indent(oss, depth + 1);
            oss << "normal3f[] normals = [";
            for (size_t i = 0; i < prim.mesh.normals.size(); ++i) {
                if (i > 0) oss << ", ";
                oss << "(" << prim.mesh.normals[i][0] << ", " << prim.mesh.normals[i][1] << ", " << prim.mesh.normals[i][2] << ")";
            }
            oss << "] (\n";
            Indent(oss, depth + 2);
            const char* interpStr = "vertex";
            if (prim.mesh.normal_interpolation == UsdNormalInterpolation::FaceVarying) interpStr = "faceVarying";
            else if (prim.mesh.normal_interpolation == UsdNormalInterpolation::Uniform) interpStr = "uniform";
            else if (prim.mesh.normal_interpolation == UsdNormalInterpolation::Constant) interpStr = "constant";
            oss << "interpolation = \"" << interpStr << "\"\n";
            Indent(oss, depth + 1);
            oss << ")\n";
        }
    }

    // Material & Physics Material bindings (spec-compliant MaterialBindingAPI)
    if (!prim.material_binding.empty()) {
        Indent(oss, depth + 1);
        oss << "rel material:binding = <" << prim.material_binding << ">\n";
    }
    if (!prim.physics.physics_material_binding.empty()) {
        Indent(oss, depth + 1);
        oss << "rel material:binding:physics = <" << prim.physics.physics_material_binding << ">\n";
    }

    // UsdPhysics body & collider attributes (friction/restitution strictly live on PhysicsMaterialAPI Material prims!)
    if (prim.physics.has_rigid_body) {
        Indent(oss, depth + 1);
        oss << "bool physics:rigidBodyEnabled = true\n";
        if (prim.physics.kinematic) {
            Indent(oss, depth + 1);
            oss << "bool physics:kinematicEnabled = true\n";
        }
        if (prim.physics.mass > 0.0f) {
            Indent(oss, depth + 1);
            oss << "float physics:mass = " << prim.physics.mass << "\n";
        }
    }
    if (prim.physics.has_collider) {
        Indent(oss, depth + 1);
        oss << "bool physics:collisionEnabled = true\n";
    }

    // Transform ops (for Xformable prims)
    if (prim.type != UsdPrimType::Scope && prim.type != UsdPrimType::PhysicsScene) {
        const auto qWXYZ = FrameTransform::QuatXYZWToWXYZ(prim.orient_xyzw);
        Indent(oss, depth + 1);
        oss << "double3 xformOp:translate = (" << prim.translate[0] << ", " << prim.translate[1] << ", " << prim.translate[2] << ")\n";
        Indent(oss, depth + 1);
        oss << "quatf xformOp:orient = (" << qWXYZ[0] << ", " << qWXYZ[1] << ", " << qWXYZ[2] << ", " << qWXYZ[3] << ")\n";
        Indent(oss, depth + 1);
        oss << "float3 xformOp:scale = (" << prim.scale[0] << ", " << prim.scale[1] << ", " << prim.scale[2] << ")\n";
        Indent(oss, depth + 1);
        oss << "uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:orient\", \"xformOp:scale\"]\n";
    }

    // Emit /World/Materials right inside the root defaultPrim if this is the root prim
    if (depth == 0 && !stage.materials.empty()) {
        oss << "\n";
        Indent(oss, depth + 1);
        oss << "def Scope \"Materials\"\n";
        Indent(oss, depth + 1);
        oss << "{\n";
        for (const auto& mat : stage.materials) {
            const std::string matIdent = SanitizeUsdIdentifier(mat.name);
            const std::string matPath = "/" + SanitizeUsdIdentifier(prim.name) + "/Materials/" + matIdent;
            Indent(oss, depth + 2);
            oss << "def Material \"" << matIdent << "\"";
            if (mat.physics_material.has_physics_material) {
                oss << " (\n";
                Indent(oss, depth + 3);
                oss << "prepend apiSchemas = [\"PhysicsMaterialAPI\"]\n";
                Indent(oss, depth + 2);
                oss << ")";
            }
            oss << "\n";
            Indent(oss, depth + 2);
            oss << "{\n";
            if (mat.physics_material.has_physics_material) {
                Indent(oss, depth + 3);
                oss << "float physics:staticFriction = " << mat.physics_material.static_friction << "\n";
                Indent(oss, depth + 3);
                oss << "float physics:dynamicFriction = " << mat.physics_material.dynamic_friction << "\n";
                Indent(oss, depth + 3);
                oss << "float physics:restitution = " << mat.physics_material.restitution << "\n";
            }
            Indent(oss, depth + 3);
            oss << "token outputs:surface.connect = <" << matPath << "/PreviewSurface.outputs:surface>\n\n";
            Indent(oss, depth + 3);
            oss << "def Shader \"PreviewSurface\"\n";
            Indent(oss, depth + 3);
            oss << "{\n";
            Indent(oss, depth + 4);
            oss << "uniform token info:id = \"UsdPreviewSurface\"\n";
            Indent(oss, depth + 4);
            oss << "color3f inputs:diffuseColor = (" << mat.diffuse_color[0] << ", " << mat.diffuse_color[1] << ", " << mat.diffuse_color[2] << ")\n";
            Indent(oss, depth + 4);
            oss << "float inputs:roughness = " << mat.roughness << "\n";
            Indent(oss, depth + 4);
            oss << "float inputs:metallic = " << mat.metallic << "\n";
            Indent(oss, depth + 4);
            oss << "float inputs:ior = " << mat.ior << "\n";
            Indent(oss, depth + 4);
            oss << "float inputs:opacity = " << mat.opacity << "\n";
            if (mat.emissive_intensity > 0.0f) {
                Indent(oss, depth + 4);
                oss << "color3f inputs:emissiveColor = ("
                    << mat.emissive_color[0] * mat.emissive_intensity << ", "
                    << mat.emissive_color[1] * mat.emissive_intensity << ", "
                    << mat.emissive_color[2] * mat.emissive_intensity << ")\n";
            }
            Indent(oss, depth + 4);
            oss << "token outputs:surface\n";
            Indent(oss, depth + 3);
            oss << "}\n";
            Indent(oss, depth + 2);
            oss << "}\n";
        }
        Indent(oss, depth + 1);
        oss << "}\n";
    }

    for (uint32_t childIdx : prim.children) {
        if (stage.prims[childIdx].type == UsdPrimType::Material || stage.prims[childIdx].type == UsdPrimType::Shader) {
            continue;
        }
        if (skipMaterialsScope && stage.prims[childIdx].type == UsdPrimType::Scope && stage.prims[childIdx].name == "Materials") {
            continue;
        }
        oss << "\n";
        WritePrimRecursive(oss, stage, childIdx, depth + 1, skipMaterialsScope);
    }

    Indent(oss, depth);
    oss << "}\n";
}

} // namespace

UsdaResult ParseUsdaString(std::string_view usdaText, UsdStage& outStage) {
    UsdaParser parser(usdaText, outStage);
    return parser.Parse();
}

UsdaResult LoadUsdaFile(const std::filesystem::path& path, UsdStage& outStage) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return { false, "Unable to open .usda file: " + path.string() };
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string content = ss.str();
    UsdaResult res = ParseUsdaString(content, outStage);
    if (res.success) {
        outStage.source_path = path.string();
    }
    return res;
}

std::string SerializeUsdaString(const UsdStage& stage) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);

    const std::string rootName = stage.default_prim.empty() ? "World" : SanitizeUsdIdentifier(stage.default_prim);
    oss << "#usda 1.0\n"
        << "(\n"
        << "    defaultPrim = \"" << rootName << "\"\n"
        << "    metersPerUnit = " << stage.meters_per_unit << "\n"
        << "    upAxis = \"" << (stage.up_axis == UpAxis::Z ? "Z" : "Y") << "\"\n"
        << ")\n\n";

    bool wroteAnyRoot = false;
    for (uint32_t i = 0; i < static_cast<uint32_t>(stage.prims.size()); ++i) {
        if (stage.prims[i].parent_index < 0 &&
            stage.prims[i].type != UsdPrimType::Material &&
            stage.prims[i].type != UsdPrimType::Shader) {
            if (wroteAnyRoot) {
                oss << "\n";
            }
            WritePrimRecursive(oss, stage, i, 0, true);
            wroteAnyRoot = true;
        }
    }

    if (!wroteAnyRoot) {
        oss << "def Xform \"" << rootName << "\"\n{\n}\n";
    }
    return oss.str();
}

UsdaResult SaveUsdaFile(const UsdStage& stage, const std::filesystem::path& path) {
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return { false, "Failed to open output .usda file for writing: " + path.string() };
    }
    const std::string text = SerializeUsdaString(stage);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!out) {
        return { false, "Failed writing .usda data to: " + path.string() };
    }
    return { true, "" };
}

} // namespace rt::usd

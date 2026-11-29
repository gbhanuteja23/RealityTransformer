#include "scene/ModelLoader.h"

#include "core/Logger.h"
#include "scene/Mesh.h"
#include "scene/Scene.h"

#include <glad/gl.h>
#include <glm/gtc/type_ptr.hpp>
#include <nlohmann/json.hpp>
#include <stb/stb_image.h>
#include <tiny_obj_loader.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace RealityTransformer {

namespace {

std::mutex& GetStbMutex() {
    static std::mutex s_StbMutex;
    return s_StbMutex;
}

std::string ToLowerASCII(std::string_view input) {
    std::string out(input);
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

std::string TrimASCII(std::string_view s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return std::string(s.substr(start, end - start));
}

int HexDigitValue(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

std::string PercentDecode(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        if (input[i] == '%' && i + 2 < input.size()) {
            const int hi = HexDigitValue(input[i + 1]);
            const int lo = HexDigitValue(input[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(input[i]);
    }
    return out;
}

bool DecodeBase64(std::string_view encoded, std::vector<uint8_t>& outBytes) {
    outBytes.clear();
    static constexpr std::array<int, 256> kTable = []() {
        std::array<int, 256> t{};
        t.fill(-1);
        for (int i = 0; i < 26; ++i) {
            t[static_cast<size_t>('A' + i)] = i;
            t[static_cast<size_t>('a' + i)] = i + 26;
        }
        for (int i = 0; i < 10; ++i) {
            t[static_cast<size_t>('0' + i)] = i + 52;
        }
        t[static_cast<size_t>('+')] = 62;
        t[static_cast<size_t>('/')] = 63;
        return t;
    }();

    uint32_t val = 0;
    int valb = -8;
    for (const char ch : encoded) {
        if (std::isspace(static_cast<unsigned char>(ch))) {
            continue;
        }
        if (ch == '=') {
            break;
        }
        const int d = kTable[static_cast<unsigned char>(ch)];
        if (d == -1) {
            return false;
        }
        val = (val << 6) + static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            outBytes.push_back(static_cast<uint8_t>((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return true;
}

bool HasGLTextureUploadContext() noexcept {
    return (glGetIntegerv != nullptr) &&
           (glCreateTextures != nullptr) &&
           (glTextureStorage2D != nullptr) &&
           (glTextureSubImage2D != nullptr) &&
           (glDeleteTextures != nullptr);
}

std::optional<Texture2D> LoadTextureFromMemorySafe(
    const uint8_t* bytes,
    size_t byteSize,
    bool srgb,
    bool flipVertically)
{
    if (!HasGLTextureUploadContext()) {
        Logger::Error("ModelLoader", "Cannot load GPU texture from memory: OpenGL context/functions not initialized");
        return std::nullopt;
    }

    if (!bytes || byteSize == 0 || byteSize > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return std::nullopt;
    }

    int width = 0;
    int height = 0;
    int channels = 0;
    unsigned char* pixels = nullptr;

    {
        std::lock_guard<std::mutex> lock(GetStbMutex());
        stbi_set_flip_vertically_on_load(flipVertically ? 1 : 0);
        pixels = stbi_load_from_memory(bytes, static_cast<int>(byteSize), &width, &height, &channels, 4);
    }

    if (!pixels || width <= 0 || height <= 0) {
        if (pixels) {
            stbi_image_free(pixels);
        }
        return std::nullopt;
    }

    TextureSpec spec;
    spec.width = static_cast<uint32_t>(width);
    spec.height = static_cast<uint32_t>(height);
    spec.format = srgb ? TextureFormat::SRGB8_ALPHA8 : TextureFormat::RGBA8;
    spec.minFilter = TextureFilter::LinearMipmapLinear;
    spec.magFilter = TextureFilter::Linear;
    spec.wrap = TextureWrap::Repeat;
    spec.generateMipmaps = true;

    auto tex = Texture2D::Create(spec, pixels);
    stbi_image_free(pixels);
    return tex;
}

int32_t TryLoadSceneTextureFromFile(
    Scene& scene,
    const std::filesystem::path& path,
    bool srgb,
    std::unordered_map<std::string, int32_t>& cache)
{
    if (path.empty()) {
        return -1;
    }
    const std::string key = path.lexically_normal().string() + (srgb ? "|srgb" : "|lin");
    if (const auto it = cache.find(key); it != cache.end()) {
        return it->second;
    }

    auto tex = ModelLoader::LoadTextureSafe(path, srgb, true, TextureFilter::LinearMipmapLinear);
    if (!tex.has_value()) {
        cache[key] = -1;
        return -1;
    }

    const int32_t texIndex = static_cast<int32_t>(scene.textures.size());
    scene.textures.push_back(std::move(*tex));
    cache[key] = texIndex;
    return texIndex;
}

void GenerateMissingNormals(
    std::vector<Vertex>& vertices,
    const std::vector<uint32_t>& indices,
    bool smooth)
{
    if (vertices.empty() || indices.size() < 3) {
        return;
    }

    if (smooth) {
        std::vector<glm::vec3> accum(vertices.size(), glm::vec3(0.0f));
        for (size_t i = 0; i + 2 < indices.size(); i += 3) {
            const uint32_t i0 = indices[i];
            const uint32_t i1 = indices[i + 1];
            const uint32_t i2 = indices[i + 2];
            if (i0 >= vertices.size() || i1 >= vertices.size() || i2 >= vertices.size()) {
                continue;
            }
            const glm::vec3 e1 = vertices[i1].position - vertices[i0].position;
            const glm::vec3 e2 = vertices[i2].position - vertices[i0].position;
            const glm::vec3 faceCross = glm::cross(e1, e2);
            accum[i0] += faceCross;
            accum[i1] += faceCross;
            accum[i2] += faceCross;
        }
        for (size_t i = 0; i < vertices.size(); ++i) {
            const float lenSq = glm::dot(accum[i], accum[i]);
            vertices[i].normal = (lenSq > 1e-16f)
                ? glm::normalize(accum[i])
                : glm::vec3(0.0f, 1.0f, 0.0f);
        }
    } else {
        std::vector<Vertex> flatVerts;
        flatVerts.reserve(indices.size());
        for (size_t i = 0; i + 2 < indices.size(); i += 3) {
            const uint32_t i0 = indices[i];
            const uint32_t i1 = indices[i + 1];
            const uint32_t i2 = indices[i + 2];
            if (i0 >= vertices.size() || i1 >= vertices.size() || i2 >= vertices.size()) {
                continue;
            }
            const glm::vec3 e1 = vertices[i1].position - vertices[i0].position;
            const glm::vec3 e2 = vertices[i2].position - vertices[i0].position;
            const glm::vec3 faceCross = glm::cross(e1, e2);
            const float lenSq = glm::dot(faceCross, faceCross);
            const glm::vec3 n = (lenSq > 1e-16f)
                ? glm::normalize(faceCross)
                : glm::vec3(0.0f, 1.0f, 0.0f);

            Vertex v0 = vertices[i0];
            Vertex v1 = vertices[i1];
            Vertex v2 = vertices[i2];
            v0.normal = n;
            v1.normal = n;
            v2.normal = n;
            flatVerts.push_back(v0);
            flatVerts.push_back(v1);
            flatVerts.push_back(v2);
        }
        vertices = std::move(flatVerts);
        // Caller updates indices sequentially when flat requested
    }
}

struct ObjVertexKey {
    int v = -1;
    int vn = -1;
    int vt = -1;

    bool operator==(const ObjVertexKey& other) const noexcept {
        return v == other.v && vn == other.vn && vt == other.vt;
    }
};

struct ObjVertexKeyHash {
    size_t operator()(const ObjVertexKey& k) const noexcept {
        const size_t h1 = std::hash<int>{}(k.v);
        const size_t h2 = std::hash<int>{}(k.vn);
        const size_t h3 = std::hash<int>{}(k.vt);
        return h1 ^ (h2 * 2654435761u) ^ (h3 * 2246822519u);
    }
};

// Pre-scan referenced .mtl files to detect which materials explicitly specify `Pr`.
std::unordered_set<std::string> ScanMtlExplicitRoughnessMaterials(const std::filesystem::path& objPath) {
    std::unordered_set<std::string> result;
    std::ifstream objStream(objPath);
    if (!objStream) {
        return result;
    }

    std::vector<std::filesystem::path> mtlPaths;
    std::string line;
    while (std::getline(objStream, line)) {
        const std::string trimmed = TrimASCII(line);
        if (trimmed.rfind("mtllib ", 0) == 0 || trimmed.rfind("mtllib\t", 0) == 0) {
            const std::string libName = TrimASCII(std::string_view(trimmed).substr(6));
            if (!libName.empty()) {
                mtlPaths.push_back(ModelLoader::ResolvePortablePath(objPath.parent_path(), libName));
            }
        }
    }

    for (const auto& mtlPath : mtlPaths) {
        std::ifstream mtlStream(mtlPath);
        if (!mtlStream) {
            continue;
        }
        std::string currentMat;
        while (std::getline(mtlStream, line)) {
            const std::string trimmed = TrimASCII(line);
            if (trimmed.empty() || trimmed[0] == '#') {
                continue;
            }
            if (trimmed.rfind("newmtl", 0) == 0 &&
                trimmed.size() > 6 &&
                std::isspace(static_cast<unsigned char>(trimmed[6]))) {
                currentMat = TrimASCII(std::string_view(trimmed).substr(6));
            } else if (!currentMat.empty() &&
                       trimmed.rfind("Pr", 0) == 0 &&
                       trimmed.size() > 2 &&
                       std::isspace(static_cast<unsigned char>(trimmed[2]))) {
                result.insert(currentMat);
            }
        }
    }
    return result;
}

class PortableMaterialFileReader final : public tinyobj::MaterialReader {
public:
    explicit PortableMaterialFileReader(std::filesystem::path baseDir)
        : m_BaseDir(std::move(baseDir)) {}

    bool operator()(
        const std::string& matId,
        std::vector<tinyobj::material_t>* materials,
        std::map<std::string, int>* matMap,
        std::string* warn,
        std::string* err) override
    {
        const std::filesystem::path resolved = ModelLoader::ResolvePortablePath(m_BaseDir, matId);
        std::ifstream matIStream(resolved);
        if (matIStream) {
            tinyobj::LoadMtl(matMap, materials, &matIStream, warn, err);
            return true;
        }
        if (warn) {
            *warn += "Material file [ " + matId + " ] not found in path : " + m_BaseDir.string() + "\n";
        }
        return false;
    }

private:
    std::filesystem::path m_BaseDir;
};

// -----------------------------------------------------------------------------
// glTF 2.0 Parsing Helpers
// -----------------------------------------------------------------------------

constexpr size_t kMaxGltfAccessorElements = 16u * 1024u * 1024u;

bool ReadJsonNonNegSize(const nlohmann::json& j, size_t& outVal) noexcept {
    if (j.is_number_unsigned()) {
        outVal = static_cast<size_t>(j.get<uint64_t>());
        return true;
    }
    if (j.is_number_integer()) {
        const int64_t s = j.get<int64_t>();
        if (s < 0) {
            return false;
        }
        outVal = static_cast<size_t>(s);
        return true;
    }
    return false;
}

bool ReadJsonOptionalNonNegSize(
    const nlohmann::json& obj,
    const char* key,
    size_t defaultVal,
    size_t& outVal) noexcept
{
    if (!obj.contains(key)) {
        outVal = defaultVal;
        return true;
    }
    return ReadJsonNonNegSize(obj[key], outVal);
}

size_t GltfComponentSize(int componentType) noexcept {
    switch (componentType) {
        case 5120: // BYTE
        case 5121: // UNSIGNED_BYTE
            return 1;
        case 5122: // SHORT
        case 5123: // UNSIGNED_SHORT
            return 2;
        case 5125: // UNSIGNED_INT
        case 5126: // FLOAT
            return 4;
        default:
            return 0;
    }
}

size_t GltfNumComponents(std::string_view typeStr) noexcept {
    if (typeStr == "SCALAR") return 1;
    if (typeStr == "VEC2") return 2;
    if (typeStr == "VEC3") return 3;
    if (typeStr == "VEC4") return 4;
    if (typeStr == "MAT2") return 4;
    if (typeStr == "MAT3") return 9;
    if (typeStr == "MAT4") return 16;
    return 0;
}

float ReadGltfComponentAsFloat(const uint8_t* ptr, int componentType, bool normalized) noexcept {
    switch (componentType) {
        case 5126: { // FLOAT
            float val = 0.0f;
            std::memcpy(&val, ptr, sizeof(float));
            return val;
        }
        case 5120: { // BYTE
            int8_t val = 0;
            std::memcpy(&val, ptr, sizeof(int8_t));
            return normalized ? std::max(static_cast<float>(val) / 127.0f, -1.0f) : static_cast<float>(val);
        }
        case 5121: { // UNSIGNED_BYTE
            uint8_t val = 0;
            std::memcpy(&val, ptr, sizeof(uint8_t));
            return normalized ? (static_cast<float>(val) / 255.0f) : static_cast<float>(val);
        }
        case 5122: { // SHORT
            int16_t val = 0;
            std::memcpy(&val, ptr, sizeof(int16_t));
            return normalized ? std::max(static_cast<float>(val) / 32767.0f, -1.0f) : static_cast<float>(val);
        }
        case 5123: { // UNSIGNED_SHORT
            uint16_t val = 0;
            std::memcpy(&val, ptr, sizeof(uint16_t));
            return normalized ? (static_cast<float>(val) / 65535.0f) : static_cast<float>(val);
        }
        case 5125: { // UNSIGNED_INT
            uint32_t val = 0;
            std::memcpy(&val, ptr, sizeof(uint32_t));
            return static_cast<float>(val);
        }
        default:
            return 0.0f;
    }
}

struct GltfAccessorView {
    const uint8_t* basePtr = nullptr;
    size_t count = 0;
    size_t stride = 0;
    int componentType = 0;
    size_t numComponents = 0;
    bool normalized = false;
    bool isZeroFilled = false;
};

bool ResolveGltfAccessor(
    const nlohmann::json& gltf,
    const std::vector<std::vector<uint8_t>>& buffers,
    size_t accessorIdx,
    GltfAccessorView& outView,
    std::string& outError)
{
    if (!gltf.contains("accessors") || !gltf["accessors"].is_array() ||
        accessorIdx >= gltf["accessors"].size()) {
        outError = "glTF accessor index out of bounds";
        return false;
    }

    const auto& acc = gltf["accessors"][accessorIdx];
    if (!acc.is_object() ||
        !acc.contains("componentType") || !acc["componentType"].is_number_integer() ||
        !acc.contains("count") ||
        !acc.contains("type") || !acc["type"].is_string()) {
        outError = "glTF accessor missing or invalid componentType/count/type";
        return false;
    }

    const int componentType = acc["componentType"].get<int>();
    const size_t compSize = GltfComponentSize(componentType);
    const std::string typeStr = acc["type"].get<std::string>();
    const size_t numComponents = GltfNumComponents(typeStr);

    size_t count = 0;
    if (!ReadJsonNonNegSize(acc["count"], count)) {
        outError = "glTF accessor has invalid or negative count";
        return false;
    }
    if (count > kMaxGltfAccessorElements) {
        outError = "glTF accessor element count exceeds safety limit";
        return false;
    }

    bool normalized = false;
    if (acc.contains("normalized")) {
        if (!acc["normalized"].is_boolean()) {
            outError = "glTF accessor normalized field must be boolean";
            return false;
        }
        normalized = acc["normalized"].get<bool>();
    }

    if (compSize == 0 || numComponents == 0) {
        outError = "Unsupported glTF accessor componentType or type";
        return false;
    }

    outView = GltfAccessorView{};
    outView.count = count;
    outView.componentType = componentType;
    outView.numComponents = numComponents;
    outView.normalized = normalized;

    if (count == 0) {
        outView.isZeroFilled = true;
        return true;
    }

    // glTF 2.0 spec: if bufferView is omitted, accessor is initialized to zeros
    if (!acc.contains("bufferView")) {
        outView.isZeroFilled = true;
        return true;
    }

    size_t bvIdx = 0;
    if (!ReadJsonNonNegSize(acc["bufferView"], bvIdx)) {
        outError = "glTF accessor bufferView index is invalid";
        return false;
    }
    if (!gltf.contains("bufferViews") || !gltf["bufferViews"].is_array() ||
        bvIdx >= gltf["bufferViews"].size()) {
        outError = "glTF bufferView index out of bounds";
        return false;
    }

    const auto& bv = gltf["bufferViews"][bvIdx];
    if (!bv.is_object() || !bv.contains("buffer")) {
        outError = "glTF bufferView missing buffer field";
        return false;
    }
    size_t bufferIdx = 0;
    if (!ReadJsonNonNegSize(bv["buffer"], bufferIdx) || bufferIdx >= buffers.size()) {
        outError = "glTF buffer index out of bounds";
        return false;
    }

    size_t bvOffset = 0;
    size_t accOffset = 0;
    size_t byteStride = 0;
    if (!ReadJsonOptionalNonNegSize(bv, "byteOffset", 0, bvOffset) ||
        !ReadJsonOptionalNonNegSize(acc, "byteOffset", 0, accOffset) ||
        !ReadJsonOptionalNonNegSize(bv, "byteStride", 0, byteStride)) {
        outError = "glTF accessor/bufferView has invalid byteOffset or byteStride";
        return false;
    }

    const size_t elemSize = compSize * numComponents;
    const size_t stride = (byteStride > 0) ? byteStride : elemSize;

    if (stride < elemSize) {
        outError = "glTF bufferView byteStride smaller than element size";
        return false;
    }

    const auto& buf = buffers[bufferIdx];
    if (bvOffset > buf.size() || accOffset > buf.size() - bvOffset) {
        outError = "glTF accessor offset exceeds buffer size";
        return false;
    }
    const size_t totalOffset = bvOffset + accOffset;
    const size_t remaining = buf.size() - totalOffset;
    if (elemSize > remaining) {
        outError = "glTF accessor element exceeds buffer bounds";
        return false;
    }
    if (count > 1 && stride > 0) {
        if (count - 1 > (remaining - elemSize) / stride) {
            outError = "glTF accessor byte span exceeds buffer bounds";
            return false;
        }
    }

    outView.basePtr = buf.data() + totalOffset;
    outView.stride = stride;
    outView.isZeroFilled = false;
    return true;
}

bool ReadGltfVec2(
    const nlohmann::json& gltf,
    const std::vector<std::vector<uint8_t>>& buffers,
    size_t accessorIdx,
    std::vector<glm::vec2>& outVec,
    std::string& outError)
{
    GltfAccessorView view;
    if (!ResolveGltfAccessor(gltf, buffers, accessorIdx, view, outError)) {
        return false;
    }
    if (view.numComponents != 2) {
        outError = "glTF accessor expected VEC2";
        return false;
    }

    outVec.resize(view.count, glm::vec2(0.0f));
    if (view.isZeroFilled) {
        return true;
    }

    const size_t compSize = GltfComponentSize(view.componentType);
    for (size_t i = 0; i < view.count; ++i) {
        const uint8_t* ptr = view.basePtr + i * view.stride;
        outVec[i].x = ReadGltfComponentAsFloat(ptr, view.componentType, view.normalized);
        outVec[i].y = ReadGltfComponentAsFloat(ptr + compSize, view.componentType, view.normalized);
    }
    return true;
}

bool ReadGltfVec3(
    const nlohmann::json& gltf,
    const std::vector<std::vector<uint8_t>>& buffers,
    size_t accessorIdx,
    std::vector<glm::vec3>& outVec,
    std::string& outError)
{
    GltfAccessorView view;
    if (!ResolveGltfAccessor(gltf, buffers, accessorIdx, view, outError)) {
        return false;
    }
    if (view.numComponents != 3) {
        outError = "glTF accessor expected VEC3";
        return false;
    }

    outVec.resize(view.count, glm::vec3(0.0f));
    if (view.isZeroFilled) {
        return true;
    }

    const size_t compSize = GltfComponentSize(view.componentType);
    for (size_t i = 0; i < view.count; ++i) {
        const uint8_t* ptr = view.basePtr + i * view.stride;
        outVec[i].x = ReadGltfComponentAsFloat(ptr, view.componentType, view.normalized);
        outVec[i].y = ReadGltfComponentAsFloat(ptr + compSize, view.componentType, view.normalized);
        outVec[i].z = ReadGltfComponentAsFloat(ptr + 2 * compSize, view.componentType, view.normalized);
    }
    return true;
}

bool ReadGltfIndices(
    const nlohmann::json& gltf,
    const std::vector<std::vector<uint8_t>>& buffers,
    size_t accessorIdx,
    std::vector<uint32_t>& outIndices,
    std::string& outError)
{
    GltfAccessorView view;
    if (!ResolveGltfAccessor(gltf, buffers, accessorIdx, view, outError)) {
        return false;
    }
    if (view.numComponents != 1) {
        outError = "glTF index accessor must be SCALAR";
        return false;
    }

    outIndices.resize(view.count, 0u);
    if (view.isZeroFilled) {
        return true;
    }

    for (size_t i = 0; i < view.count; ++i) {
        const uint8_t* ptr = view.basePtr + i * view.stride;
        switch (view.componentType) {
            case 5120: { // BYTE
                int8_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                if (v < 0) {
                    outError = "glTF index accessor contains negative BYTE index";
                    return false;
                }
                outIndices[i] = static_cast<uint32_t>(v);
                break;
            }
            case 5121: { // UNSIGNED_BYTE
                uint8_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                outIndices[i] = static_cast<uint32_t>(v);
                break;
            }
            case 5122: { // SHORT
                int16_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                if (v < 0) {
                    outError = "glTF index accessor contains negative SHORT index";
                    return false;
                }
                outIndices[i] = static_cast<uint32_t>(v);
                break;
            }
            case 5123: { // UNSIGNED_SHORT
                uint16_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                outIndices[i] = static_cast<uint32_t>(v);
                break;
            }
            case 5125: { // UNSIGNED_INT
                uint32_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                outIndices[i] = v;
                break;
            }
            default:
                outError = "Unsupported glTF index componentType";
                return false;
        }
    }
    return true;
}

bool ConvertModeToTriangles(int mode, std::vector<uint32_t>& indices, std::string& outError) {
    if (mode == 4) { // TRIANGLES
        const size_t rem = indices.size() % 3;
        if (rem != 0) {
            indices.resize(indices.size() - rem);
        }
        return true;
    }
    if (mode == 5) { // TRIANGLE_STRIP
        if (indices.size() < 3) {
            indices.clear();
            return true;
        }
        std::vector<uint32_t> tris;
        tris.reserve((indices.size() - 2) * 3);
        for (size_t i = 0; i + 2 < indices.size(); ++i) {
            if ((i & 1u) == 0u) {
                tris.push_back(indices[i]);
                tris.push_back(indices[i + 1]);
                tris.push_back(indices[i + 2]);
            } else {
                tris.push_back(indices[i + 1]);
                tris.push_back(indices[i]);
                tris.push_back(indices[i + 2]);
            }
        }
        indices = std::move(tris);
        return true;
    }
    if (mode == 6) { // TRIANGLE_FAN
        if (indices.size() < 3) {
            indices.clear();
            return true;
        }
        std::vector<uint32_t> tris;
        tris.reserve((indices.size() - 2) * 3);
        for (size_t i = 1; i + 1 < indices.size(); ++i) {
            tris.push_back(indices[0]);
            tris.push_back(indices[i]);
            tris.push_back(indices[i + 1]);
        }
        indices = std::move(tris);
        return true;
    }
    outError = "Unsupported glTF primitive mode (expected TRIANGLES/STRIP/FAN)";
    return false;
}

} // namespace

std::filesystem::path ModelLoader::ResolvePortablePath(
    const std::filesystem::path& baseDir,
    std::string_view rawUriOrPath)
{
    std::string cleaned = TrimASCII(rawUriOrPath);
    if (cleaned.size() >= 2 &&
        ((cleaned.front() == '"' && cleaned.back() == '"') ||
         (cleaned.front() == '\'' && cleaned.back() == '\''))) {
        cleaned = cleaned.substr(1, cleaned.size() - 2);
    }

    cleaned = PercentDecode(cleaned);
    for (char& c : cleaned) {
        if (c == '\\') {
            c = '/';
        }
    }

    if (cleaned.empty()) {
        return {};
    }

    std::filesystem::path rel(cleaned);
    if (rel.is_absolute() || baseDir.empty()) {
        return rel.lexically_normal();
    }
    return (baseDir / rel).lexically_normal();
}

std::optional<Texture2D> ModelLoader::LoadTextureSafe(
    const std::filesystem::path& path,
    bool srgb,
    bool flipVertically,
    TextureFilter filter)
{
    if (!HasGLTextureUploadContext()) {
        Logger::Error("ModelLoader", "Cannot load GPU texture '" + path.string() + "': OpenGL context/functions not initialized");
        return std::nullopt;
    }

    std::lock_guard<std::mutex> lock(GetStbMutex());
    return Texture2D::LoadFromFile(path, srgb, flipVertically, filter);
}

ModelLoadResult ModelLoader::LoadModel(
    Scene& scene,
    const std::filesystem::path& path,
    const ModelLoadOptions& options)
{
    const std::string ext = ToLowerASCII(path.extension().string());
    if (ext == ".obj") {
        return LoadObj(scene, path, options);
    }
    if (ext == ".gltf") {
        return LoadGltf(scene, path, options);
    }

    ModelLoadResult result;
    result.error = "Unsupported model extension '" + ext + "' for '" + path.string() + "'";
    Logger::Error("ModelLoader", result.error);
    return result;
}

ModelLoadResult ModelLoader::LoadObj(
    Scene& scene,
    const std::filesystem::path& objPath,
    const ModelLoadOptions& options)
{
    ModelLoadResult result;

    std::error_code ec;
    if (!std::filesystem::exists(objPath, ec) || !std::filesystem::is_regular_file(objPath, ec)) {
        result.error = "OBJ file not found: '" + objPath.string() + "'";
        Logger::Error("ModelLoader", result.error);
        return result;
    }

    const std::filesystem::path baseDir = objPath.parent_path();

    std::string objText;
    {
        std::ifstream objFile(objPath, std::ios::binary | std::ios::ate);
        if (!objFile) {
            result.error = "Failed to open OBJ file: '" + objPath.string() + "'";
            Logger::Error("ModelLoader", result.error);
            return result;
        }
        const std::streamsize fileSize = objFile.tellg();
        if (fileSize > 0) {
            objText.resize(static_cast<size_t>(fileSize));
            objFile.seekg(0, std::ios::beg);
            if (!objFile.read(objText.data(), fileSize)) {
                result.error = "Failed to read OBJ file: '" + objPath.string() + "'";
                Logger::Error("ModelLoader", result.error);
                return result;
            }
        }
    }

    // Normalize Windows '\' path separators on `mtllib` lines before tinyobj::SplitString treats '\' as escape
    {
        size_t pos = 0;
        while (pos < objText.size()) {
            size_t lineEnd = objText.find('\n', pos);
            if (lineEnd == std::string::npos) {
                lineEnd = objText.size();
            }
            size_t p = pos;
            while (p < lineEnd && (objText[p] == ' ' || objText[p] == '\t')) {
                ++p;
            }
            if (p + 7 <= lineEnd &&
                objText.compare(p, 6, "mtllib") == 0 &&
                (objText[p + 6] == ' ' || objText[p + 6] == '\t')) {
                for (size_t k = p + 7; k < lineEnd; ++k) {
                    if (objText[k] == '\\' && (k + 1 >= lineEnd || objText[k + 1] != ' ')) {
                        objText[k] = '/';
                    }
                }
            }
            pos = lineEnd + 1;
        }
    }

    std::istringstream objStream(objText);
    PortableMaterialFileReader matReader(baseDir);
    tinyobj::attrib_t attrib;
    std::vector<tinyobj::shape_t> shapes;
    std::vector<tinyobj::material_t> objMaterials;
    std::string warn;
    std::string err;
    if (!tinyobj::LoadObj(&attrib, &shapes, &objMaterials, &warn, &err, &objStream, &matReader, true, false)) {
        result.error = err.empty()
            ? ("Failed to parse OBJ file: '" + objPath.string() + "'")
            : err;
        Logger::Error("ModelLoader", result.error);
        return result;
    }

    if (!warn.empty()) {
        Logger::Warn("ModelLoader", "OBJ warning (" + objPath.filename().string() + "): " + warn);
    }

    const auto explicitPrMaterials = ScanMtlExplicitRoughnessMaterials(objPath);

    std::unordered_map<std::string, int32_t> textureCache;
    std::vector<int32_t> materialIndexMap;
    materialIndexMap.reserve(objMaterials.size());

    for (const auto& tinyMat : objMaterials) {
        Material mat;
        mat.name = tinyMat.name.empty() ? "OBJMaterial" : tinyMat.name;

        const bool hasDiffuseTex = !tinyMat.diffuse_texname.empty();
        const glm::vec3 kd(
            static_cast<float>(tinyMat.diffuse[0]),
            static_cast<float>(tinyMat.diffuse[1]),
            static_cast<float>(tinyMat.diffuse[2]));
        const glm::vec3 ke(
            static_cast<float>(tinyMat.emission[0]),
            static_cast<float>(tinyMat.emission[1]),
            static_cast<float>(tinyMat.emission[2]));
        const glm::vec3 tf(
            static_cast<float>(tinyMat.transmittance[0]),
            static_cast<float>(tinyMat.transmittance[1]),
            static_cast<float>(tinyMat.transmittance[2]));

        mat.albedo = kd;
        if (hasDiffuseTex && mat.albedo == glm::vec3(0.0f)) {
            mat.albedo = glm::vec3(1.0f);
        }

        const bool hasExplicitPr = (explicitPrMaterials.find(tinyMat.name) != explicitPrMaterials.end()) ||
                                   (tinyMat.roughness > 0.0f);
        if (hasExplicitPr) {
            mat.roughness = std::clamp(static_cast<float>(tinyMat.roughness), 0.005f, 1.0f);
        } else if (tinyMat.shininess > 1.0f) {
            const float ggx = std::sqrt(2.0f / (static_cast<float>(tinyMat.shininess) + 2.0f));
            mat.roughness = std::clamp(ggx, 0.02f, 1.0f);
        } else {
            mat.roughness = 0.5f;
        }

        mat.metallic = std::clamp(static_cast<float>(tinyMat.metallic), 0.0f, 1.0f);

        const float dissolveTransmission = std::clamp(1.0f - static_cast<float>(tinyMat.dissolve), 0.0f, 1.0f);
        const float tfAvg = std::clamp((tf.r + tf.g + tf.b) / 3.0f, 0.0f, 1.0f);
        mat.transmission = std::max(dissolveTransmission, tfAvg);

        if (tinyMat.ior > 1.0f || mat.transmission > 0.0f) {
            mat.ior = std::max(1.0f, static_cast<float>(tinyMat.ior));
        } else {
            mat.ior = 1.5f;
        }

        const float maxKe = std::max({ ke.r, ke.g, ke.b });
        if (maxKe > 0.0f) {
            mat.emissionStrength = maxKe;
            mat.emissionColor = ke / maxKe;
        }

        if (!tinyMat.diffuse_texname.empty()) {
            const auto texPath = ResolvePortablePath(baseDir, tinyMat.diffuse_texname);
            mat.albedoTexturePath = texPath.string();
            mat.flags |= MaterialFlags::HasAlbedoTexture;
            if (options.loadGPUTextures) {
                mat.albedoTextureIndex = TryLoadSceneTextureFromFile(scene, texPath, true, textureCache);
            }
        }

        const std::string normalName = !tinyMat.normal_texname.empty()
            ? tinyMat.normal_texname
            : tinyMat.bump_texname;
        if (!normalName.empty()) {
            const auto texPath = ResolvePortablePath(baseDir, normalName);
            mat.normalTexturePath = texPath.string();
            mat.flags |= MaterialFlags::HasNormalTexture;
            if (options.loadGPUTextures) {
                mat.normalTextureIndex = TryLoadSceneTextureFromFile(scene, texPath, false, textureCache);
            }
        }

        const std::string mrName = !tinyMat.roughness_texname.empty()
            ? tinyMat.roughness_texname
            : tinyMat.metallic_texname;
        if (!mrName.empty()) {
            const auto texPath = ResolvePortablePath(baseDir, mrName);
            mat.metallicRoughnessTexturePath = texPath.string();
            mat.flags |= MaterialFlags::HasMetallicRoughnessTex;
            if (options.loadGPUTextures) {
                mat.metallicRoughnessTextureIndex = TryLoadSceneTextureFromFile(scene, texPath, false, textureCache);
            }
        }

        if (!tinyMat.emissive_texname.empty()) {
            const auto texPath = ResolvePortablePath(baseDir, tinyMat.emissive_texname);
            mat.emissiveTexturePath = texPath.string();
            mat.flags |= MaterialFlags::HasEmissiveTexture;
            if (options.loadGPUTextures) {
                mat.emissiveTextureIndex = TryLoadSceneTextureFromFile(scene, texPath, true, textureCache);
            }
        }

        const uint32_t addedMatIdx = scene.AddMaterial(std::move(mat));
        result.createdMaterials.push_back(addedMatIdx);
        materialIndexMap.push_back(static_cast<int32_t>(addedMatIdx));
    }

    int32_t defaultMaterialIdx = -1;
    auto getOrCreateDefaultMaterial = [&]() -> int32_t {
        if (defaultMaterialIdx < 0) {
            Material def;
            def.name = objPath.stem().string() + "_DefaultMaterial";
            const uint32_t idx = scene.AddMaterial(std::move(def));
            result.createdMaterials.push_back(idx);
            defaultMaterialIdx = static_cast<int32_t>(idx);
        }
        return defaultMaterialIdx;
    };

    struct SubmeshBucket {
        std::string name;
        int32_t sceneMaterialIdx = -1;
        std::vector<Vertex> vertices;
        std::vector<uint32_t> indices;
        std::unordered_map<ObjVertexKey, uint32_t, ObjVertexKeyHash> uniqueVertices;
        bool missingAnyNormal = false;
    };

    std::vector<SubmeshBucket> buckets;
    uint32_t submeshCounter = 0;

    for (const auto& shape : shapes) {
        const size_t numFaces = shape.mesh.num_face_vertices.size();
        if (numFaces == 0) {
            continue;
        }

        std::unordered_map<int, size_t> matToBucketIdx;
        size_t indexOffset = 0;

        for (size_t f = 0; f < numFaces; ++f) {
            const unsigned int fv = shape.mesh.num_face_vertices[f];
            if (fv != 3u || indexOffset + 3u > shape.mesh.indices.size()) {
                indexOffset += fv;
                continue;
            }

            // Validate ALL 3 vertex indices of the triangle before creating/appending to any bucket
            bool faceValid = true;
            for (unsigned int v = 0; v < 3u; ++v) {
                const tinyobj::index_t idx = shape.mesh.indices[indexOffset + v];
                if (idx.vertex_index < 0 ||
                    static_cast<size_t>(idx.vertex_index) * 3u + 2u >= attrib.vertices.size()) {
                    faceValid = false;
                    break;
                }
            }
            if (!faceValid) {
                indexOffset += fv;
                continue;
            }

            const int objMatId = (f < shape.mesh.material_ids.size()) ? shape.mesh.material_ids[f] : -1;
            auto bucketIt = matToBucketIdx.find(objMatId);
            if (bucketIt == matToBucketIdx.end()) {
                SubmeshBucket bucket;
                const std::string baseName = shape.name.empty() ? objPath.stem().string() : shape.name;
                if (objMatId >= 0 && static_cast<size_t>(objMatId) < objMaterials.size()) {
                    bucket.name = baseName + "_" + objMaterials[static_cast<size_t>(objMatId)].name;
                    bucket.sceneMaterialIdx = materialIndexMap[static_cast<size_t>(objMatId)];
                } else {
                    bucket.name = baseName;
                    bucket.sceneMaterialIdx = getOrCreateDefaultMaterial();
                }
                const size_t newIdx = buckets.size();
                buckets.push_back(std::move(bucket));
                bucketIt = matToBucketIdx.emplace(objMatId, newIdx).first;
            }

            SubmeshBucket& bucket = buckets[bucketIt->second];

            for (unsigned int v = 0; v < 3u; ++v) {
                const tinyobj::index_t idx = shape.mesh.indices[indexOffset + v];

                ObjVertexKey key{ idx.vertex_index, idx.normal_index, idx.texcoord_index };
                auto found = bucket.uniqueVertices.find(key);
                if (found != bucket.uniqueVertices.end()) {
                    bucket.indices.push_back(found->second);
                    continue;
                }

                Vertex vert{};
                const size_t vBase = static_cast<size_t>(idx.vertex_index) * 3u;
                vert.position = glm::vec3(
                    static_cast<float>(attrib.vertices[vBase + 0u]),
                    static_cast<float>(attrib.vertices[vBase + 1u]),
                    static_cast<float>(attrib.vertices[vBase + 2u]));

                if (idx.normal_index >= 0 &&
                    static_cast<size_t>(idx.normal_index) * 3u + 2u < attrib.normals.size()) {
                    const size_t nBase = static_cast<size_t>(idx.normal_index) * 3u;
                    const glm::vec3 n(
                        static_cast<float>(attrib.normals[nBase + 0u]),
                        static_cast<float>(attrib.normals[nBase + 1u]),
                        static_cast<float>(attrib.normals[nBase + 2u]));
                    const float lenSq = glm::dot(n, n);
                    vert.normal = (lenSq > 1e-12f) ? glm::normalize(n) : glm::vec3(0.0f, 1.0f, 0.0f);
                } else {
                    vert.normal = glm::vec3(0.0f, 1.0f, 0.0f);
                    bucket.missingAnyNormal = true;
                }

                if (idx.texcoord_index >= 0 &&
                    static_cast<size_t>(idx.texcoord_index) * 2u + 1u < attrib.texcoords.size()) {
                    const size_t tBase = static_cast<size_t>(idx.texcoord_index) * 2u;
                    vert.texUV = glm::vec2(
                        static_cast<float>(attrib.texcoords[tBase + 0u]),
                        static_cast<float>(attrib.texcoords[tBase + 1u]));
                } else {
                    vert.texUV = glm::vec2(0.0f);
                }

                const uint32_t newVertIdx = static_cast<uint32_t>(bucket.vertices.size());
                bucket.vertices.push_back(vert);
                bucket.uniqueVertices.emplace(key, newVertIdx);
                bucket.indices.push_back(newVertIdx);
            }

            indexOffset += fv;
        }
    }

    if (buckets.empty()) {
        result.error = "OBJ file contains no triangular geometry: '" + objPath.string() + "'";
        Logger::Error("ModelLoader", result.error);
        return result;
    }

    struct CreatedSubmesh {
        std::string name;
        uint32_t meshIndex;
        int32_t materialIndex;
    };
    std::vector<CreatedSubmesh> createdSubmeshes;
    createdSubmeshes.reserve(buckets.size());

    const std::string normalizedSource = objPath.lexically_normal().string();

    for (auto& bucket : buckets) {
        if (bucket.vertices.empty() || bucket.indices.size() < 3u) {
            continue;
        }

        if (bucket.missingAnyNormal) {
            if (options.generateSmoothNormalsIfMissing) {
                GenerateMissingNormals(bucket.vertices, bucket.indices, true);
            } else {
                GenerateMissingNormals(bucket.vertices, bucket.indices, false);
                // Re-index sequentially after flat expansion
                bucket.indices.resize(bucket.vertices.size());
                for (uint32_t k = 0; k < static_cast<uint32_t>(bucket.indices.size()); ++k) {
                    bucket.indices[k] = k;
                }
            }
        }

        Mesh mesh;
        mesh.name = bucket.name;
        mesh.vertices = std::move(bucket.vertices);
        mesh.indices = std::move(bucket.indices);
        mesh.defaultMaterialIndex = bucket.sceneMaterialIdx;
        mesh.sourceDesc.type = MeshSourceType::ModelFile;
        mesh.sourceDesc.sourcePath = normalizedSource;
        mesh.sourceDesc.submeshIndex = submeshCounter++;
        mesh.ComputeBounds();

        const uint32_t meshIdx = scene.AddMesh(std::move(mesh));
        result.createdMeshes.push_back(meshIdx);
        createdSubmeshes.push_back({ scene.meshes[meshIdx].name, meshIdx, bucket.sceneMaterialIdx });
    }

    if (createdSubmeshes.empty()) {
        result.error = "OBJ file produced no valid submeshes: '" + objPath.string() + "'";
        Logger::Error("ModelLoader", result.error);
        return result;
    }

    if (createdSubmeshes.size() == 1u) {
        const uint32_t entIdx = scene.CreateEntity(
            createdSubmeshes[0].name,
            static_cast<int32_t>(createdSubmeshes[0].meshIndex),
            createdSubmeshes[0].materialIndex);
        scene.entities[entIdx].transform.SetPosition(options.rootTranslation);
        scene.entities[entIdx].transform.SetEulerDegrees(options.rootRotationEulerDeg);
        scene.entities[entIdx].transform.SetScale(options.uniformScale);
        result.createdEntities.push_back(entIdx);
    } else {
        const uint32_t rootIdx = scene.CreateEntity(objPath.stem().string());
        scene.entities[rootIdx].transform.SetPosition(options.rootTranslation);
        scene.entities[rootIdx].transform.SetEulerDegrees(options.rootRotationEulerDeg);
        scene.entities[rootIdx].transform.SetScale(options.uniformScale);
        result.createdEntities.push_back(rootIdx);

        for (const auto& sub : createdSubmeshes) {
            const uint32_t childIdx = scene.CreateEntity(
                sub.name,
                static_cast<int32_t>(sub.meshIndex),
                sub.materialIndex);
            scene.SetEntityParent(childIdx, static_cast<int32_t>(rootIdx));
            result.createdEntities.push_back(childIdx);
        }
    }

    scene.UpdateTransforms();
    result.success = true;
    return result;
}

ModelLoadResult ModelLoader::LoadGltf(
    Scene& scene,
    const std::filesystem::path& gltfPath,
    const ModelLoadOptions& options)
{
    ModelLoadResult result;

    std::error_code ec;
    if (!std::filesystem::exists(gltfPath, ec) || !std::filesystem::is_regular_file(gltfPath, ec)) {
        result.error = "glTF file not found: '" + gltfPath.string() + "'";
        Logger::Error("ModelLoader", result.error);
        return result;
    }

    try {
        nlohmann::json gltf;
        {
            std::ifstream file(gltfPath);
            if (!file) {
                result.error = "Failed to open glTF file: '" + gltfPath.string() + "'";
                Logger::Error("ModelLoader", result.error);
                return result;
            }
            file >> gltf;
        }

        if (!gltf.is_object()) {
            result.error = "glTF root must be a JSON object: '" + gltfPath.string() + "'";
            Logger::Error("ModelLoader", result.error);
            return result;
        }

        const std::filesystem::path baseDir = gltfPath.parent_path();

        // 1. Load binary buffers (external .bin or data: base64 URI)
        std::vector<std::vector<uint8_t>> buffers;
        if (gltf.contains("buffers")) {
            if (!gltf["buffers"].is_array()) {
                result.error = "glTF 'buffers' must be an array";
                Logger::Error("ModelLoader", result.error);
                return result;
            }
            buffers.reserve(gltf["buffers"].size());
            for (const auto& bufJson : gltf["buffers"]) {
                if (!bufJson.is_object()) {
                    result.error = "glTF buffer entry must be an object";
                    Logger::Error("ModelLoader", result.error);
                    return result;
                }
                size_t declaredLen = 0;
                if (!ReadJsonOptionalNonNegSize(bufJson, "byteLength", 0, declaredLen)) {
                    result.error = "glTF buffer has invalid byteLength";
                    Logger::Error("ModelLoader", result.error);
                    return result;
                }
                std::vector<uint8_t> bytes;
                if (bufJson.contains("uri")) {
                    if (!bufJson["uri"].is_string()) {
                        result.error = "glTF buffer uri must be a string";
                        Logger::Error("ModelLoader", result.error);
                        return result;
                    }
                    const std::string uri = bufJson["uri"].get<std::string>();
                    if (uri.rfind("data:", 0) == 0) {
                        const size_t commaPos = uri.find(',');
                        if (commaPos == std::string::npos ||
                            !DecodeBase64(std::string_view(uri).substr(commaPos + 1), bytes)) {
                            result.error = "Invalid base64 data URI in glTF buffer";
                            Logger::Error("ModelLoader", result.error);
                            return result;
                        }
                    } else {
                        const std::filesystem::path binPath = ResolvePortablePath(baseDir, uri);
                        std::ifstream binFile(binPath, std::ios::binary | std::ios::ate);
                        if (!binFile) {
                            result.error = "Missing glTF buffer file: '" + binPath.string() + "'";
                            Logger::Error("ModelLoader", result.error);
                            return result;
                        }
                        const std::streamsize fileSize = binFile.tellg();
                        if (fileSize < 0) {
                            result.error = "Failed to query size of glTF buffer: '" + binPath.string() + "'";
                            Logger::Error("ModelLoader", result.error);
                            return result;
                        }
                        bytes.resize(static_cast<size_t>(fileSize));
                        binFile.seekg(0, std::ios::beg);
                        if (fileSize > 0 && !binFile.read(reinterpret_cast<char*>(bytes.data()), fileSize)) {
                            result.error = "Failed to read glTF buffer file: '" + binPath.string() + "'";
                            Logger::Error("ModelLoader", result.error);
                            return result;
                        }
                    }
                }
                if (bytes.size() < declaredLen) {
                    result.error = "glTF buffer shorter than declared byteLength";
                    Logger::Error("ModelLoader", result.error);
                    return result;
                }
                buffers.push_back(std::move(bytes));
            }
        }

        // Helper to resolve glTF texture index -> image path or embedded bufferView texture
        std::unordered_map<std::string, int32_t> fileTexCache;
        std::unordered_map<size_t, int32_t> bvTexCache;

        auto resolveGltfTexture = [&](int texIndex, bool srgb, std::string& outPath, int32_t& outTexSlot) {
            outPath.clear();
            outTexSlot = -1;
            if (texIndex < 0 || !gltf.contains("textures") || !gltf["textures"].is_array() ||
                static_cast<size_t>(texIndex) >= gltf["textures"].size()) {
                return;
            }
            const auto& texJson = gltf["textures"][static_cast<size_t>(texIndex)];
            if (!texJson.is_object() || !texJson.contains("source") || !texJson["source"].is_number_integer()) {
                return;
            }
            const int imgIndex = texJson["source"].get<int>();
            if (imgIndex < 0 || !gltf.contains("images") || !gltf["images"].is_array() ||
                static_cast<size_t>(imgIndex) >= gltf["images"].size()) {
                return;
            }
            const auto& imgJson = gltf["images"][static_cast<size_t>(imgIndex)];
            if (!imgJson.is_object()) {
                return;
            }
            if (imgJson.contains("uri") && imgJson["uri"].is_string()) {
                const std::string uri = imgJson["uri"].get<std::string>();
                if (uri.rfind("data:", 0) == 0) {
                    outPath = "embedded://image_" + std::to_string(imgIndex);
                    if (options.loadGPUTextures) {
                        const size_t commaPos = uri.find(',');
                        std::vector<uint8_t> decoded;
                        if (commaPos != std::string::npos &&
                            DecodeBase64(std::string_view(uri).substr(commaPos + 1), decoded)) {
                            auto tex = LoadTextureFromMemorySafe(
                                decoded.data(), decoded.size(), srgb, true);
                            if (tex.has_value()) {
                                outTexSlot = static_cast<int32_t>(scene.textures.size());
                                scene.textures.push_back(std::move(*tex));
                            }
                        }
                    }
                } else {
                    const std::filesystem::path resolved = ResolvePortablePath(baseDir, uri);
                    outPath = resolved.string();
                    if (options.loadGPUTextures) {
                        outTexSlot = TryLoadSceneTextureFromFile(scene, resolved, srgb, fileTexCache);
                    }
                }
            } else if (imgJson.contains("bufferView")) {
                size_t bvIdx = 0;
                if (!ReadJsonNonNegSize(imgJson["bufferView"], bvIdx)) {
                    return;
                }
                outPath = "embedded://bufferView_" + std::to_string(bvIdx);
                if (options.loadGPUTextures &&
                    gltf.contains("bufferViews") && gltf["bufferViews"].is_array() &&
                    bvIdx < gltf["bufferViews"].size()) {
                    const size_t cacheKey = (bvIdx << 1u) | (srgb ? 1u : 0u);
                    if (const auto it = bvTexCache.find(cacheKey); it != bvTexCache.end()) {
                        outTexSlot = it->second;
                    } else {
                        const auto& bv = gltf["bufferViews"][bvIdx];
                        size_t bufIdx = 0;
                        size_t offset = 0;
                        size_t len = 0;
                        if (bv.is_object() &&
                            ReadJsonOptionalNonNegSize(bv, "buffer", 0, bufIdx) &&
                            ReadJsonOptionalNonNegSize(bv, "byteOffset", 0, offset) &&
                            ReadJsonOptionalNonNegSize(bv, "byteLength", 0, len) &&
                            bufIdx < buffers.size() &&
                            offset <= buffers[bufIdx].size() &&
                            len <= buffers[bufIdx].size() - offset) {
                            auto tex = LoadTextureFromMemorySafe(
                                buffers[bufIdx].data() + offset, len, srgb, true);
                            if (tex.has_value()) {
                                outTexSlot = static_cast<int32_t>(scene.textures.size());
                                scene.textures.push_back(std::move(*tex));
                            }
                        }
                        bvTexCache[cacheKey] = outTexSlot;
                    }
                }
            }
        };

        // 2. Parse materials[]
        std::vector<int32_t> materialIndexMap;
        if (gltf.contains("materials") && gltf["materials"].is_array()) {
            materialIndexMap.reserve(gltf["materials"].size());
            for (const auto& matJson : gltf["materials"]) {
                if (!matJson.is_object()) {
                    result.error = "glTF material entry must be an object";
                    Logger::Error("ModelLoader", result.error);
                    return result;
                }
                Material mat;
                mat.name = matJson.value("name", "glTFMaterial");
                mat.albedo = glm::vec3(1.0f);
                mat.metallic = 1.0f;
                mat.roughness = 1.0f;
                mat.ior = 1.5f;

                float baseAlpha = 1.0f;
                if (matJson.contains("pbrMetallicRoughness") && matJson["pbrMetallicRoughness"].is_object()) {
                    const auto& pbr = matJson["pbrMetallicRoughness"];
                    if (pbr.contains("baseColorFactor") && pbr["baseColorFactor"].is_array() &&
                        pbr["baseColorFactor"].size() == 4) {
                        mat.albedo = glm::vec3(
                            pbr["baseColorFactor"][0].get<float>(),
                            pbr["baseColorFactor"][1].get<float>(),
                            pbr["baseColorFactor"][2].get<float>());
                        baseAlpha = pbr["baseColorFactor"][3].get<float>();
                    }
                    mat.metallic = std::clamp(pbr.value("metallicFactor", 1.0f), 0.0f, 1.0f);
                    mat.roughness = std::clamp(pbr.value("roughnessFactor", 1.0f), 0.005f, 1.0f);

                    if (pbr.contains("baseColorTexture") && pbr["baseColorTexture"].is_object() &&
                        pbr["baseColorTexture"].contains("index") &&
                        pbr["baseColorTexture"]["index"].is_number_integer()) {
                        resolveGltfTexture(
                            pbr["baseColorTexture"]["index"].get<int>(),
                            true,
                            mat.albedoTexturePath,
                            mat.albedoTextureIndex);
                        if (!mat.albedoTexturePath.empty()) {
                            mat.flags |= MaterialFlags::HasAlbedoTexture;
                        }
                    }
                    if (pbr.contains("metallicRoughnessTexture") && pbr["metallicRoughnessTexture"].is_object() &&
                        pbr["metallicRoughnessTexture"].contains("index") &&
                        pbr["metallicRoughnessTexture"]["index"].is_number_integer()) {
                        resolveGltfTexture(
                            pbr["metallicRoughnessTexture"]["index"].get<int>(),
                            false,
                            mat.metallicRoughnessTexturePath,
                            mat.metallicRoughnessTextureIndex);
                        if (!mat.metallicRoughnessTexturePath.empty()) {
                            mat.flags |= MaterialFlags::HasMetallicRoughnessTex;
                        }
                    }
                }

                if (matJson.contains("normalTexture") && matJson["normalTexture"].is_object() &&
                    matJson["normalTexture"].contains("index") &&
                    matJson["normalTexture"]["index"].is_number_integer()) {
                    resolveGltfTexture(
                        matJson["normalTexture"]["index"].get<int>(),
                        false,
                        mat.normalTexturePath,
                        mat.normalTextureIndex);
                    if (!mat.normalTexturePath.empty()) {
                        mat.flags |= MaterialFlags::HasNormalTexture;
                    }
                }

                if (matJson.contains("emissiveTexture") && matJson["emissiveTexture"].is_object() &&
                    matJson["emissiveTexture"].contains("index") &&
                    matJson["emissiveTexture"]["index"].is_number_integer()) {
                    resolveGltfTexture(
                        matJson["emissiveTexture"]["index"].get<int>(),
                        true,
                        mat.emissiveTexturePath,
                        mat.emissiveTextureIndex);
                    if (!mat.emissiveTexturePath.empty()) {
                        mat.flags |= MaterialFlags::HasEmissiveTexture;
                    }
                }

                glm::vec3 emissiveFactor(0.0f);
                if (matJson.contains("emissiveFactor") && matJson["emissiveFactor"].is_array() &&
                    matJson["emissiveFactor"].size() == 3) {
                    emissiveFactor = glm::vec3(
                        matJson["emissiveFactor"][0].get<float>(),
                        matJson["emissiveFactor"][1].get<float>(),
                        matJson["emissiveFactor"][2].get<float>());
                }
                float emissiveStrengthExt = 1.0f;

                if (matJson.value("doubleSided", false)) {
                    mat.flags |= MaterialFlags::DoubleSided;
                }
                const std::string alphaMode = matJson.value("alphaMode", "OPAQUE");
                if (alphaMode == "MASK") {
                    mat.flags |= MaterialFlags::AlphaCutout;
                }

                bool hasExplicitTransmission = false;
                if (matJson.contains("extensions") && matJson["extensions"].is_object()) {
                    const auto& ext = matJson["extensions"];
                    if (ext.contains("KHR_materials_transmission") && ext["KHR_materials_transmission"].is_object()) {
                        mat.transmission = std::clamp(
                            ext["KHR_materials_transmission"].value("transmissionFactor", 0.0f),
                            0.0f, 1.0f);
                        hasExplicitTransmission = true;
                    }
                    if (ext.contains("KHR_materials_ior") && ext["KHR_materials_ior"].is_object()) {
                        mat.ior = std::max(1.0f, ext["KHR_materials_ior"].value("ior", 1.5f));
                    }
                    if (ext.contains("KHR_materials_emissive_strength") &&
                        ext["KHR_materials_emissive_strength"].is_object()) {
                        emissiveStrengthExt = std::max(
                            0.0f, ext["KHR_materials_emissive_strength"].value("emissiveStrength", 1.0f));
                    }
                    if (ext.contains("KHR_materials_volume") && ext["KHR_materials_volume"].is_object()) {
                        const float attenDist = ext["KHR_materials_volume"].value("attenuationDistance", 0.0f);
                        if (attenDist > 0.0f) {
                            mat.absorptionDensity = 1.0f / attenDist;
                        }
                    }
                }

                if (!hasExplicitTransmission && alphaMode == "BLEND" && baseAlpha < 0.99f) {
                    mat.transmission = std::clamp(1.0f - baseAlpha, 0.0f, 1.0f);
                }

                const glm::vec3 totalEmission = emissiveFactor * emissiveStrengthExt;
                const float maxE = std::max({ totalEmission.r, totalEmission.g, totalEmission.b });
                if (maxE > 0.0f) {
                    mat.emissionStrength = maxE;
                    mat.emissionColor = totalEmission / maxE;
                }

                const uint32_t addedMatIdx = scene.AddMaterial(std::move(mat));
                result.createdMaterials.push_back(addedMatIdx);
                materialIndexMap.push_back(static_cast<int32_t>(addedMatIdx));
            }
        }

        int32_t defaultMaterialIdx = -1;
        auto getOrCreateDefaultMaterial = [&]() -> int32_t {
            if (defaultMaterialIdx < 0) {
                Material def;
                def.name = gltfPath.stem().string() + "_DefaultMaterial";
                def.albedo = glm::vec3(1.0f);
                const uint32_t idx = scene.AddMaterial(std::move(def));
                result.createdMaterials.push_back(idx);
                defaultMaterialIdx = static_cast<int32_t>(idx);
            }
            return defaultMaterialIdx;
        };

        // 3. Parse all meshes[] and all primitives[]
        struct GltfPrimitiveRef {
            uint32_t meshIndex = 0;
            int32_t materialIndex = -1;
            std::string name;
        };
        std::vector<std::vector<GltfPrimitiveRef>> gltfMeshPrimitives;
        uint32_t flatSubmeshCounter = 0;
        const std::string normalizedSource = gltfPath.lexically_normal().string();

        if (!gltf.contains("meshes") || !gltf["meshes"].is_array()) {
            result.error = "glTF contains no meshes array: '" + gltfPath.string() + "'";
            Logger::Error("ModelLoader", result.error);
            return result;
        }

        gltfMeshPrimitives.resize(gltf["meshes"].size());
        for (size_t mIdx = 0; mIdx < gltf["meshes"].size(); ++mIdx) {
            const auto& meshJson = gltf["meshes"][mIdx];
            if (!meshJson.is_object()) {
                result.error = "glTF mesh entry must be an object";
                Logger::Error("ModelLoader", result.error);
                return result;
            }
            const std::string meshBaseName = meshJson.value("name", "glTFMesh_" + std::to_string(mIdx));
            if (!meshJson.contains("primitives") || !meshJson["primitives"].is_array()) {
                continue;
            }

            const auto& prims = meshJson["primitives"];
            for (size_t pIdx = 0; pIdx < prims.size(); ++pIdx) {
                const auto& prim = prims[pIdx];
                if (!prim.is_object() ||
                    !prim.contains("attributes") || !prim["attributes"].is_object() ||
                    !prim["attributes"].contains("POSITION")) {
                    result.error = "glTF primitive missing POSITION attribute";
                    Logger::Error("ModelLoader", result.error);
                    return result;
                }

                size_t posAccIdx = 0;
                if (!ReadJsonNonNegSize(prim["attributes"]["POSITION"], posAccIdx)) {
                    result.error = "glTF primitive POSITION accessor index is invalid";
                    Logger::Error("ModelLoader", result.error);
                    return result;
                }

                std::vector<glm::vec3> positions;
                std::string parseErr;
                if (!ReadGltfVec3(gltf, buffers, posAccIdx, positions, parseErr)) {
                    result.error = parseErr;
                    Logger::Error("ModelLoader", result.error);
                    return result;
                }

                std::vector<glm::vec3> normals;
                bool hasNormals = false;
                if (prim["attributes"].contains("NORMAL")) {
                    size_t normAccIdx = 0;
                    if (!ReadJsonNonNegSize(prim["attributes"]["NORMAL"], normAccIdx)) {
                        result.error = "glTF primitive NORMAL accessor index is invalid";
                        Logger::Error("ModelLoader", result.error);
                        return result;
                    }
                    if (!ReadGltfVec3(gltf, buffers, normAccIdx, normals, parseErr)) {
                        result.error = parseErr;
                        Logger::Error("ModelLoader", result.error);
                        return result;
                    }
                    hasNormals = (normals.size() == positions.size());
                }

                std::vector<glm::vec2> texUVs(positions.size(), glm::vec2(0.0f));
                if (prim["attributes"].contains("TEXCOORD_0")) {
                    size_t uvAccIdx = 0;
                    if (!ReadJsonNonNegSize(prim["attributes"]["TEXCOORD_0"], uvAccIdx)) {
                        result.error = "glTF primitive TEXCOORD_0 accessor index is invalid";
                        Logger::Error("ModelLoader", result.error);
                        return result;
                    }
                    std::vector<glm::vec2> loadedUVs;
                    if (!ReadGltfVec2(gltf, buffers, uvAccIdx, loadedUVs, parseErr)) {
                        result.error = parseErr;
                        Logger::Error("ModelLoader", result.error);
                        return result;
                    }
                    if (loadedUVs.size() == positions.size()) {
                        texUVs = std::move(loadedUVs);
                        if (options.flipGltfUVsToBottomLeft) {
                            for (auto& uv : texUVs) {
                                uv.y = 1.0f - uv.y;
                            }
                        }
                    }
                }

                std::vector<uint32_t> indices;
                if (prim.contains("indices")) {
                    size_t idxAccIdx = 0;
                    if (!ReadJsonNonNegSize(prim["indices"], idxAccIdx)) {
                        result.error = "glTF primitive indices accessor index is invalid";
                        Logger::Error("ModelLoader", result.error);
                        return result;
                    }
                    if (!ReadGltfIndices(gltf, buffers, idxAccIdx, indices, parseErr)) {
                        result.error = parseErr;
                        Logger::Error("ModelLoader", result.error);
                        return result;
                    }
                    for (const uint32_t idx : indices) {
                        if (static_cast<size_t>(idx) >= positions.size()) {
                            result.error = "glTF index out of bounds for primitive vertex count";
                            Logger::Error("ModelLoader", result.error);
                            return result;
                        }
                    }
                } else {
                    indices.resize(positions.size());
                    for (uint32_t k = 0; k < static_cast<uint32_t>(positions.size()); ++k) {
                        indices[k] = k;
                    }
                }

                if (prim.contains("mode") && !prim["mode"].is_number_integer()) {
                    result.error = "glTF primitive mode must be an integer";
                    Logger::Error("ModelLoader", result.error);
                    return result;
                }
                const int mode = prim.value("mode", 4);
                if (!ConvertModeToTriangles(mode, indices, parseErr)) {
                    result.error = parseErr;
                    Logger::Error("ModelLoader", result.error);
                    return result;
                }

                std::vector<Vertex> vertices(positions.size());
                for (size_t i = 0; i < positions.size(); ++i) {
                    vertices[i].position = positions[i];
                    if (hasNormals) {
                        const glm::vec3& n = normals[i];
                        const float lenSq = glm::dot(n, n);
                        vertices[i].normal = (std::isfinite(lenSq) && lenSq > 1e-12f)
                            ? glm::normalize(n)
                            : glm::vec3(0.0f, 1.0f, 0.0f);
                    } else {
                        vertices[i].normal = glm::vec3(0.0f, 1.0f, 0.0f);
                    }
                    vertices[i].texUV = texUVs[i];
                }

                if (!hasNormals) {
                    if (options.generateSmoothNormalsIfMissing) {
                        GenerateMissingNormals(vertices, indices, true);
                    } else {
                        GenerateMissingNormals(vertices, indices, false);
                        indices.resize(vertices.size());
                        for (uint32_t k = 0; k < static_cast<uint32_t>(indices.size()); ++k) {
                            indices[k] = k;
                        }
                    }
                }

                int32_t matIdx = -1;
                if (prim.contains("material")) {
                    size_t rawMatIdx = 0;
                    if (!ReadJsonNonNegSize(prim["material"], rawMatIdx)) {
                        result.error = "glTF primitive material index is invalid";
                        Logger::Error("ModelLoader", result.error);
                        return result;
                    }
                    if (rawMatIdx < materialIndexMap.size()) {
                        matIdx = materialIndexMap[rawMatIdx];
                    }
                }
                if (matIdx < 0) {
                    matIdx = getOrCreateDefaultMaterial();
                }

                Mesh mesh;
                mesh.name = (prims.size() > 1)
                    ? (meshBaseName + "_prim" + std::to_string(pIdx))
                    : meshBaseName;
                mesh.vertices = std::move(vertices);
                mesh.indices = std::move(indices);
                mesh.defaultMaterialIndex = matIdx;
                mesh.sourceDesc.type = MeshSourceType::ModelFile;
                mesh.sourceDesc.sourcePath = normalizedSource;
                mesh.sourceDesc.submeshIndex = flatSubmeshCounter++;
                mesh.ComputeBounds();

                const uint32_t sceneMeshIdx = scene.AddMesh(std::move(mesh));
                result.createdMeshes.push_back(sceneMeshIdx);
                gltfMeshPrimitives[mIdx].push_back({ sceneMeshIdx, matIdx, scene.meshes[sceneMeshIdx].name });
            }
        }

        // 4. Traverse scene root nodes (glTF scenes[scene].nodes)
        std::vector<size_t> rootNodeIndices;
        if (gltf.contains("scenes") && gltf["scenes"].is_array() && !gltf["scenes"].empty()) {
            size_t requestedScene = 0;
            if (!ReadJsonOptionalNonNegSize(gltf, "scene", 0, requestedScene)) {
                result.error = "glTF 'scene' index is invalid";
                Logger::Error("ModelLoader", result.error);
                return result;
            }
            const size_t sceneIdx = std::min(requestedScene, gltf["scenes"].size() - 1);
            const auto& sceneJson = gltf["scenes"][sceneIdx];
            if (!sceneJson.is_object()) {
                result.error = "glTF scene entry must be an object";
                Logger::Error("ModelLoader", result.error);
                return result;
            }
            if (sceneJson.contains("nodes")) {
                if (!sceneJson["nodes"].is_array()) {
                    result.error = "glTF scene.nodes must be an array";
                    Logger::Error("ModelLoader", result.error);
                    return result;
                }
                for (const auto& n : sceneJson["nodes"]) {
                    size_t rootIdxVal = 0;
                    if (!ReadJsonNonNegSize(n, rootIdxVal)) {
                        result.error = "glTF scene.nodes contains invalid node index";
                        Logger::Error("ModelLoader", result.error);
                        return result;
                    }
                    rootNodeIndices.push_back(rootIdxVal);
                }
            }
        } else if (gltf.contains("nodes") && gltf["nodes"].is_array() && !gltf["nodes"].empty()) {
            rootNodeIndices.push_back(0);
        }

        if (rootNodeIndices.empty() || !gltf.contains("nodes") || !gltf["nodes"].is_array()) {
            // Fallback: attach primitives directly if file has meshes without nodes
            for (const auto& primList : gltfMeshPrimitives) {
                for (const auto& p : primList) {
                    const uint32_t entIdx = scene.CreateEntity(p.name, static_cast<int32_t>(p.meshIndex), p.materialIndex);
                    result.createdEntities.push_back(entIdx);
                }
            }
            scene.UpdateTransforms();
            result.success = !result.createdMeshes.empty();
            if (!result.success) {
                result.error = "glTF contains no valid meshes or nodes";
            }
            return result;
        }

        const bool hasRootTransform = (options.rootTranslation != glm::vec3(0.0f)) ||
                                      (options.rootRotationEulerDeg != glm::vec3(0.0f)) ||
                                      (options.uniformScale != 1.0f);

        int32_t wrapperRootIdx = Entity::kInvalidIndex;
        if (hasRootTransform || rootNodeIndices.size() > 1) {
            const uint32_t rootIdx = scene.CreateEntity(gltfPath.stem().string());
            scene.entities[rootIdx].transform.SetPosition(options.rootTranslation);
            scene.entities[rootIdx].transform.SetEulerDegrees(options.rootRotationEulerDeg);
            scene.entities[rootIdx].transform.SetScale(options.uniformScale);
            result.createdEntities.push_back(rootIdx);
            wrapperRootIdx = static_cast<int32_t>(rootIdx);
        }

        const auto& nodesJson = gltf["nodes"];
        std::vector<uint8_t> visitedNodes(nodesJson.size(), 0u);

        auto traverseNode = [&](auto& self, size_t nodeIdx, int32_t parentEntityIdx) -> void {
            if (nodeIdx >= nodesJson.size() || visitedNodes[nodeIdx] != 0u) {
                return;
            }
            visitedNodes[nodeIdx] = 1u;

            const auto& node = nodesJson[nodeIdx];
            if (!node.is_object()) {
                throw std::runtime_error("glTF node entry must be an object");
            }
            const std::string nodeName = node.value("name", "glTFNode_" + std::to_string(nodeIdx));

            int32_t entMeshIdx = Entity::kInvalidIndex;
            int32_t entMatIdx = Entity::kInvalidIndex;
            size_t gltfMeshIdx = SIZE_MAX;
            if (node.contains("mesh")) {
                if (!ReadJsonNonNegSize(node["mesh"], gltfMeshIdx)) {
                    throw std::runtime_error("glTF node has invalid mesh index");
                }
            }
            const bool hasSinglePrim = (gltfMeshIdx < gltfMeshPrimitives.size() &&
                                        gltfMeshPrimitives[gltfMeshIdx].size() == 1);
            if (hasSinglePrim) {
                entMeshIdx = static_cast<int32_t>(gltfMeshPrimitives[gltfMeshIdx][0].meshIndex);
                entMatIdx = gltfMeshPrimitives[gltfMeshIdx][0].materialIndex;
            }

            const uint32_t entIdx = scene.CreateEntity(nodeName, entMeshIdx, entMatIdx);
            result.createdEntities.push_back(entIdx);
            if (parentEntityIdx != Entity::kInvalidIndex) {
                scene.SetEntityParent(entIdx, parentEntityIdx);
            }

            // Per glTF 2.0 spec: `matrix` and `TRS` are mutually exclusive
            Transform& tr = scene.entities[entIdx].transform;
            if (node.contains("matrix") && node["matrix"].is_array() && node["matrix"].size() == 16) {
                std::array<float, 16> m{};
                for (size_t k = 0; k < 16; ++k) {
                    m[k] = node["matrix"][k].get<float>();
                }
                tr.SetFromMatrix(glm::make_mat4(m.data()));
            } else {
                if (node.contains("translation") && node["translation"].is_array() &&
                    node["translation"].size() == 3) {
                    tr.SetPosition(glm::vec3(
                        node["translation"][0].get<float>(),
                        node["translation"][1].get<float>(),
                        node["translation"][2].get<float>()));
                }
                if (node.contains("rotation") && node["rotation"].is_array() &&
                    node["rotation"].size() == 4) {
                    // glTF rotation is [x, y, z, w]; glm::quat constructor is (w, x, y, z)
                    tr.SetRotation(glm::quat(
                        node["rotation"][3].get<float>(),
                        node["rotation"][0].get<float>(),
                        node["rotation"][1].get<float>(),
                        node["rotation"][2].get<float>()));
                }
                if (node.contains("scale") && node["scale"].is_array() &&
                    node["scale"].size() == 3) {
                    tr.SetScale(glm::vec3(
                        node["scale"][0].get<float>(),
                        node["scale"][1].get<float>(),
                        node["scale"][2].get<float>()));
                }
            }

            if (gltfMeshIdx < gltfMeshPrimitives.size() && gltfMeshPrimitives[gltfMeshIdx].size() > 1) {
                for (const auto& primRef : gltfMeshPrimitives[gltfMeshIdx]) {
                    const uint32_t primEntIdx = scene.CreateEntity(
                        primRef.name,
                        static_cast<int32_t>(primRef.meshIndex),
                        primRef.materialIndex);
                    scene.SetEntityParent(primEntIdx, static_cast<int32_t>(entIdx));
                    result.createdEntities.push_back(primEntIdx);
                }
            }

            if (node.contains("children")) {
                if (!node["children"].is_array()) {
                    throw std::runtime_error("glTF node.children must be an array");
                }
                for (const auto& childJson : node["children"]) {
                    size_t childIdx = 0;
                    if (!ReadJsonNonNegSize(childJson, childIdx)) {
                        throw std::runtime_error("glTF node.children contains invalid node index");
                    }
                    self(self, childIdx, static_cast<int32_t>(entIdx));
                }
            }
        };

        for (const size_t rootNode : rootNodeIndices) {
            traverseNode(traverseNode, rootNode, wrapperRootIdx);
        }

        scene.UpdateTransforms();
        result.success = !result.createdMeshes.empty();
        if (!result.success) {
            result.error = "glTF loaded zero valid primitives: '" + gltfPath.string() + "'";
            Logger::Error("ModelLoader", result.error);
        }
        return result;
    } catch (const std::exception& e) {
        result.success = false;
        result.error = std::string("glTF load error in '") + gltfPath.string() + "': " + e.what();
        Logger::Error("ModelLoader", result.error);
        return result;
    }
}

} // namespace RealityTransformer

#pragma once

#include <glad/gl.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>

namespace RealityTransformer {

namespace detail {

template <typename T>
struct IsStdSpan : std::false_type {};

template <typename T, std::size_t Extent>
struct IsStdSpan<std::span<T, Extent>> : std::true_type {};

template <typename T>
inline constexpr bool IsStdSpanV = IsStdSpan<std::remove_cvref_t<T>>::value;

} // namespace detail

enum class BufferUsage {
    Static,
    Dynamic,
    Stream
};

class VertexBuffer {
public:
    VertexBuffer() = default;
    ~VertexBuffer();

    VertexBuffer(const VertexBuffer&) = delete;
    VertexBuffer& operator=(const VertexBuffer&) = delete;
    VertexBuffer(VertexBuffer&& other) noexcept;
    VertexBuffer& operator=(VertexBuffer&& other) noexcept;

    static std::optional<VertexBuffer> Create(
        std::span<const std::byte> data,
        BufferUsage usage = BufferUsage::Static);

    template <typename T>
    static std::optional<VertexBuffer> Create(
        std::span<const T> data,
        BufferUsage usage = BufferUsage::Static)
    {
        return Create(std::as_bytes(data), usage);
    }

    template <typename T, std::size_t Extent>
        requires (!std::is_const_v<T> || Extent != std::dynamic_extent)
    static std::optional<VertexBuffer> Create(
        std::span<T, Extent> data,
        BufferUsage usage = BufferUsage::Static)
    {
        return Create(
            std::span<const std::byte>(
                reinterpret_cast<const std::byte*>(data.data()),
                data.size_bytes()),
            usage);
    }

    static std::optional<VertexBuffer> CreateEmpty(
        size_t sizeBytes,
        BufferUsage usage = BufferUsage::Dynamic);

    void SetData(std::span<const std::byte> data, BufferUsage usage = BufferUsage::Dynamic);
    void UpdateSubData(size_t offset, std::span<const std::byte> data);

    GLuint GetID() const noexcept { return m_ID; }
    size_t GetSizeBytes() const noexcept { return m_SizeBytes; }
    bool IsValid() const noexcept { return m_ID != 0; }
    explicit operator bool() const noexcept { return IsValid(); }

private:
    void Release();

    GLuint m_ID = 0;
    size_t m_SizeBytes = 0;
    BufferUsage m_Usage = BufferUsage::Static;
};

class IndexBuffer {
public:
    IndexBuffer() = default;
    ~IndexBuffer();

    IndexBuffer(const IndexBuffer&) = delete;
    IndexBuffer& operator=(const IndexBuffer&) = delete;
    IndexBuffer(IndexBuffer&& other) noexcept;
    IndexBuffer& operator=(IndexBuffer&& other) noexcept;

    static std::optional<IndexBuffer> Create(
        std::span<const uint32_t> indices,
        BufferUsage usage = BufferUsage::Static);

    GLuint GetID() const noexcept { return m_ID; }
    uint32_t GetCount() const noexcept { return m_Count; }
    size_t GetSizeBytes() const noexcept { return static_cast<size_t>(m_Count) * sizeof(uint32_t); }
    bool IsValid() const noexcept { return m_ID != 0; }
    explicit operator bool() const noexcept { return IsValid(); }

private:
    void Release();

    GLuint m_ID = 0;
    uint32_t m_Count = 0;
};

class ShaderStorageBuffer {
public:
    ShaderStorageBuffer() = default;
    ~ShaderStorageBuffer();

    ShaderStorageBuffer(const ShaderStorageBuffer&) = delete;
    ShaderStorageBuffer& operator=(const ShaderStorageBuffer&) = delete;
    ShaderStorageBuffer(ShaderStorageBuffer&& other) noexcept;
    ShaderStorageBuffer& operator=(ShaderStorageBuffer&& other) noexcept;

    static std::optional<ShaderStorageBuffer> Create(
        size_t sizeBytes,
        const void* data = nullptr,
        BufferUsage usage = BufferUsage::Dynamic);

    void Upload(std::span<const std::byte> data);

    template <typename T>
    void Upload(std::span<const T> items) {
        Upload(std::as_bytes(items));
    }

    template <typename T, std::size_t Extent>
        requires (!std::is_const_v<T> || Extent != std::dynamic_extent)
    void Upload(std::span<T, Extent> items) {
        Upload(std::span<const std::byte>(
            reinterpret_cast<const std::byte*>(items.data()),
            items.size_bytes()));
    }

    void UpdateSubData(size_t offset, std::span<const std::byte> data);
    bool ReadBack(size_t offset, size_t sizeBytes, void* outData) const;

    void BindBase(uint32_t binding) const;
    void BindRange(uint32_t binding, size_t offset, size_t sizeBytes) const;

    GLuint GetID() const noexcept { return m_ID; }
    size_t GetSizeBytes() const noexcept { return m_SizeBytes; }
    bool IsValid() const noexcept { return m_ID != 0; }
    explicit operator bool() const noexcept { return IsValid(); }

private:
    void Release();

    GLuint m_ID = 0;
    size_t m_SizeBytes = 0;
    BufferUsage m_Usage = BufferUsage::Dynamic;
};

using SSBO = ShaderStorageBuffer;

class UniformBuffer {
public:
    UniformBuffer() = default;
    ~UniformBuffer();

    UniformBuffer(const UniformBuffer&) = delete;
    UniformBuffer& operator=(const UniformBuffer&) = delete;
    UniformBuffer(UniformBuffer&& other) noexcept;
    UniformBuffer& operator=(UniformBuffer&& other) noexcept;

    static std::optional<UniformBuffer> Create(
        size_t sizeBytes,
        const void* data = nullptr,
        BufferUsage usage = BufferUsage::Dynamic);

    void Upload(std::span<const std::byte> data);

    template <typename T, std::size_t Extent>
        requires (!(std::is_same_v<T, const std::byte> && Extent == std::dynamic_extent))
    void Upload(std::span<T, Extent> data) {
        Upload(std::span<const std::byte>(
            reinterpret_cast<const std::byte*>(data.data()),
            data.size_bytes()));
    }

    template <typename T>
        requires (!detail::IsStdSpanV<T> &&
                  !std::is_pointer_v<std::remove_cvref_t<T>> &&
                  std::is_trivially_copyable_v<std::remove_cvref_t<T>>)
    void Upload(const T& value) {
        Upload(std::span<const std::byte>(
            reinterpret_cast<const std::byte*>(&value),
            sizeof(std::remove_cvref_t<T>)));
    }

    void UpdateSubData(size_t offset, std::span<const std::byte> data);
    void BindBase(uint32_t binding) const;

    GLuint GetID() const noexcept { return m_ID; }
    size_t GetSizeBytes() const noexcept { return m_SizeBytes; }
    bool IsValid() const noexcept { return m_ID != 0; }
    explicit operator bool() const noexcept { return IsValid(); }

private:
    void Release();

    GLuint m_ID = 0;
    size_t m_SizeBytes = 0;
    BufferUsage m_Usage = BufferUsage::Dynamic;
};

using UBO = UniformBuffer;

} // namespace RealityTransformer

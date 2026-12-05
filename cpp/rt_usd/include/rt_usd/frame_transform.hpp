#pragma once

#include <array>
#include <cstdint>

namespace rt::usd {

enum class UpAxis : uint8_t {
    Y = 0, // RealityTransformer canonical: Right-Handed Y-up
    Z = 1  // MuJoCo / Isaac Sim / OpenUSD Z-up
};

struct FrameTransform {
    // Canonicalize unit quaternion in (x, y, z, w) order with positive w hemisphere (w >= 0)
    static std::array<float, 4> CanonicalizeQuatXYZW(const std::array<float, 4>& q) noexcept;

    // Storage-order conversion: OpenUSD/MuJoCo (w, x, y, z) <-> RealityTransformer (x, y, z, w)
    static std::array<float, 4> QuatWXYZToXYZW(const std::array<float, 4>& wxyz) noexcept;
    static std::array<float, 4> QuatXYZWToWXYZ(const std::array<float, 4>& xyzw) noexcept;

    // Quaternion algebra in (x, y, z, w) order
    static std::array<float, 4> QuatMultiply(
        const std::array<float, 4>& a,
        const std::array<float, 4>& b) noexcept;
    static std::array<float, 4> QuatConjugate(const std::array<float, 4>& q) noexcept;
    static std::array<float, 3> RotateVec3(
        const std::array<float, 4>& qXYZW,
        const std::array<float, 3>& v) noexcept;

    // Euler XYZ intrinsic/extrinsic degrees -> (x, y, z, w) quaternion (OpenUSD xformOp:rotateXYZ)
    static std::array<float, 4> EulerXYZDegreesToQuatXYZW(const std::array<float, 3>& degXYZ) noexcept;
    static std::array<float, 3> QuatXYZWToEulerXYZDegrees(const std::array<float, 4>& qXYZW) noexcept;

    // Right-handed basis conversion between Z-up and Y-up:
    //   R_{Z->Y} = Rx(-90 deg): (x, y, z)_Z -> (x, z, -y)_Y
    //   R_{Y->Z} = Rx(+90 deg): (x, y, z)_Y -> (x, -z, y)_Z
    static std::array<float, 3> PosZToY(const std::array<float, 3>& pZ, float metersPerUnit = 1.0f) noexcept;
    static std::array<float, 3> PosYToZ(const std::array<float, 3>& pY, float metersPerUnit = 1.0f) noexcept;

    // Scale / half-extent conversion: strictly permutes positive magnitudes (sx, sy, sz) -> (sx, sz, sy)
    // so local axis extents match converted local geometry without introducing signed reflection.
    static std::array<float, 3> ScaleZToY(const std::array<float, 3>& sZ, float metersPerUnit = 1.0f) noexcept;
    static std::array<float, 3> ScaleYToZ(const std::array<float, 3>& sY, float metersPerUnit = 1.0f) noexcept;

    // Orientation similarity transform via quaternion conjugation:
    //   q_Y = q_{Z->Y} * q_Z * conj(q_{Z->Y})
    //   q_Z = conj(q_{Z->Y}) * q_Y * q_{Z->Y}
    static std::array<float, 4> QuatZToY(const std::array<float, 4>& qZ_XYZW) noexcept;
    static std::array<float, 4> QuatYToZ(const std::array<float, 4>& qY_XYZW) noexcept;

    // Convenience: convert from arbitrary stage UpAxis + metersPerUnit into canonical Y-up meters
    static std::array<float, 3> ToCanonicalPos(
        const std::array<float, 3>& p, UpAxis srcAxis, float metersPerUnit = 1.0f) noexcept;
    static std::array<float, 3> ToCanonicalScale(
        const std::array<float, 3>& s, UpAxis srcAxis, float metersPerUnit = 1.0f) noexcept;
    static std::array<float, 4> ToCanonicalQuat(
        const std::array<float, 4>& qXYZW, UpAxis srcAxis) noexcept;

    // Decompose a 4x4 row-major OpenUSD matrix (row-vector convention: p' = p * M, translation in row 3)
    // into local (translate, orient_xyzw, scale).
    static void DecomposeUsdRowMajorMatrix4d(
        const std::array<double, 16>& rowMajorM,
        std::array<float, 3>& outTranslate,
        std::array<float, 4>& outOrientXYZW,
        std::array<float, 3>& outScale) noexcept;

    // Compose TRS (translate, orient_xyzw, scale) into a 4x4 row-major OpenUSD matrix (p' = p * M)
    static std::array<double, 16> ComposeUsdRowMajorMatrix4d(
        const std::array<float, 3>& translate,
        const std::array<float, 4>& orientXYZW,
        const std::array<float, 3>& scale) noexcept;

    static std::array<double, 16> MultiplyUsdRowMajorMatrix4d(
        const std::array<double, 16>& a,
        const std::array<double, 16>& b) noexcept;
};

} // namespace rt::usd

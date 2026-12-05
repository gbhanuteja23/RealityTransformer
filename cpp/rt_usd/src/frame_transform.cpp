#include "rt_usd/frame_transform.hpp"

#include <algorithm>
#include <cmath>

namespace rt::usd {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kRadToDeg = 180.0 / kPi;

// Right-handed rotation by -90 deg around +X: maps (0,0,1) -> (0,1,0) and (0,1,0) -> (0,0,-1)
constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr std::array<float, 4> kQuatZToY{ -kInvSqrt2, 0.0f, 0.0f, kInvSqrt2 };

std::array<float, 4> RotMat3ToQuatXYZW(const double m[3][3]) noexcept {
    // m[row][col] is a standard column-vector rotation matrix (v' = m * v)
    const double trace = m[0][0] + m[1][1] + m[2][2];
    double x = 0.0, y = 0.0, z = 0.0, w = 1.0;
    if (trace > 0.0) {
        const double s = std::sqrt(trace + 1.0) * 2.0;
        w = 0.25 * s;
        x = (m[2][1] - m[1][2]) / s;
        y = (m[0][2] - m[2][0]) / s;
        z = (m[1][0] - m[0][1]) / s;
    } else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
        const double s = std::sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0;
        w = (m[2][1] - m[1][2]) / s;
        x = 0.25 * s;
        y = (m[0][1] + m[1][0]) / s;
        z = (m[0][2] + m[2][0]) / s;
    } else if (m[1][1] > m[2][2]) {
        const double s = std::sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0;
        w = (m[0][2] - m[2][0]) / s;
        x = (m[0][1] + m[1][0]) / s;
        y = 0.25 * s;
        z = (m[1][2] + m[2][1]) / s;
    } else {
        const double s = std::sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0;
        w = (m[1][0] - m[0][1]) / s;
        x = (m[0][2] + m[2][0]) / s;
        y = (m[1][2] + m[2][1]) / s;
        z = 0.25 * s;
    }
    return FrameTransform::CanonicalizeQuatXYZW({
        static_cast<float>(x),
        static_cast<float>(y),
        static_cast<float>(z),
        static_cast<float>(w)
    });
}

} // namespace

std::array<float, 4> FrameTransform::CanonicalizeQuatXYZW(const std::array<float, 4>& q) noexcept {
    const double n2 =
        static_cast<double>(q[0]) * q[0] +
        static_cast<double>(q[1]) * q[1] +
        static_cast<double>(q[2]) * q[2] +
        static_cast<double>(q[3]) * q[3];
    if (!std::isfinite(n2) || n2 < 1e-16) {
        return { 0.0f, 0.0f, 0.0f, 1.0f };
    }
    const double inv = 1.0 / std::sqrt(n2);
    const double sign = (q[3] < 0.0f) ? -1.0 : 1.0;
    return {
        static_cast<float>(q[0] * inv * sign),
        static_cast<float>(q[1] * inv * sign),
        static_cast<float>(q[2] * inv * sign),
        static_cast<float>(q[3] * inv * sign)
    };
}

std::array<float, 4> FrameTransform::QuatWXYZToXYZW(const std::array<float, 4>& wxyz) noexcept {
    return CanonicalizeQuatXYZW({ wxyz[1], wxyz[2], wxyz[3], wxyz[0] });
}

std::array<float, 4> FrameTransform::QuatXYZWToWXYZ(const std::array<float, 4>& xyzw) noexcept {
    const auto c = CanonicalizeQuatXYZW(xyzw);
    return { c[3], c[0], c[1], c[2] };
}

std::array<float, 4> FrameTransform::QuatMultiply(
    const std::array<float, 4>& a,
    const std::array<float, 4>& b) noexcept
{
    const float ax = a[0], ay = a[1], az = a[2], aw = a[3];
    const float bx = b[0], by = b[1], bz = b[2], bw = b[3];
    return {
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz
    };
}

std::array<float, 4> FrameTransform::QuatConjugate(const std::array<float, 4>& q) noexcept {
    return { -q[0], -q[1], -q[2], q[3] };
}

std::array<float, 3> FrameTransform::RotateVec3(
    const std::array<float, 4>& qXYZW,
    const std::array<float, 3>& v) noexcept
{
    const auto q = CanonicalizeQuatXYZW(qXYZW);
    const float qx = q[0], qy = q[1], qz = q[2], qw = q[3];
    const float tx = 2.0f * (qy * v[2] - qz * v[1]);
    const float ty = 2.0f * (qz * v[0] - qx * v[2]);
    const float tz = 2.0f * (qx * v[1] - qy * v[0]);
    return {
        v[0] + qw * tx + (qy * tz - qz * ty),
        v[1] + qw * ty + (qz * tx - qx * tz),
        v[2] + qw * tz + (qx * ty - qy * tx)
    };
}

std::array<float, 4> FrameTransform::EulerXYZDegreesToQuatXYZW(const std::array<float, 3>& degXYZ) noexcept {
    // OpenUSD xformOp:rotateXYZ applies Rx first, then Ry, then Rz: q = qz * qy * qx
    const double hx = 0.5 * static_cast<double>(degXYZ[0]) * kDegToRad;
    const double hy = 0.5 * static_cast<double>(degXYZ[1]) * kDegToRad;
    const double hz = 0.5 * static_cast<double>(degXYZ[2]) * kDegToRad;
    const std::array<float, 4> qx{ static_cast<float>(std::sin(hx)), 0.0f, 0.0f, static_cast<float>(std::cos(hx)) };
    const std::array<float, 4> qy{ 0.0f, static_cast<float>(std::sin(hy)), 0.0f, static_cast<float>(std::cos(hy)) };
    const std::array<float, 4> qz{ 0.0f, 0.0f, static_cast<float>(std::sin(hz)), static_cast<float>(std::cos(hz)) };
    return CanonicalizeQuatXYZW(QuatMultiply(qz, QuatMultiply(qy, qx)));
}

std::array<float, 3> FrameTransform::QuatXYZWToEulerXYZDegrees(const std::array<float, 4>& qXYZW) noexcept {
    const auto q = CanonicalizeQuatXYZW(qXYZW);
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    // Extract XYZ intrinsic / ZYX composition angles from column-vector matrix R = Rz * Ry * Rx
    const double sinr = 2.0 * (w * x + y * z);
    const double cosr = 1.0 - 2.0 * (x * x + y * y);
    const double rx = std::atan2(sinr, cosr);

    const double sinp = std::clamp(2.0 * (w * y - z * x), -1.0, 1.0);
    const double ry = std::asin(sinp);

    const double siny = 2.0 * (w * z + x * y);
    const double cosy = 1.0 - 2.0 * (y * y + z * z);
    const double rz = std::atan2(siny, cosy);

    return {
        static_cast<float>(rx * kRadToDeg),
        static_cast<float>(ry * kRadToDeg),
        static_cast<float>(rz * kRadToDeg)
    };
}

std::array<float, 3> FrameTransform::PosZToY(const std::array<float, 3>& pZ, float metersPerUnit) noexcept {
    const float s = (metersPerUnit > 0.0f) ? metersPerUnit : 1.0f;
    return { pZ[0] * s, pZ[2] * s, -pZ[1] * s };
}

std::array<float, 3> FrameTransform::PosYToZ(const std::array<float, 3>& pY, float metersPerUnit) noexcept {
    const float inv = (metersPerUnit > 0.0f) ? (1.0f / metersPerUnit) : 1.0f;
    return { pY[0] * inv, -pY[2] * inv, pY[1] * inv };
}

std::array<float, 3> FrameTransform::ScaleZToY(const std::array<float, 3>& sZ, float metersPerUnit) noexcept {
    const float s = (metersPerUnit > 0.0f) ? metersPerUnit : 1.0f;
    return { std::abs(sZ[0]) * s, std::abs(sZ[2]) * s, std::abs(sZ[1]) * s };
}

std::array<float, 3> FrameTransform::ScaleYToZ(const std::array<float, 3>& sY, float metersPerUnit) noexcept {
    const float inv = (metersPerUnit > 0.0f) ? (1.0f / metersPerUnit) : 1.0f;
    return { std::abs(sY[0]) * inv, std::abs(sY[2]) * inv, std::abs(sY[1]) * inv };
}

std::array<float, 4> FrameTransform::QuatZToY(const std::array<float, 4>& qZ_XYZW) noexcept {
    const auto q = CanonicalizeQuatXYZW(qZ_XYZW);
    const auto qConj = QuatConjugate(kQuatZToY);
    return CanonicalizeQuatXYZW(QuatMultiply(QuatMultiply(kQuatZToY, q), qConj));
}

std::array<float, 4> FrameTransform::QuatYToZ(const std::array<float, 4>& qY_XYZW) noexcept {
    const auto q = CanonicalizeQuatXYZW(qY_XYZW);
    const auto qConj = QuatConjugate(kQuatZToY);
    return CanonicalizeQuatXYZW(QuatMultiply(QuatMultiply(qConj, q), kQuatZToY));
}

std::array<float, 3> FrameTransform::ToCanonicalPos(
    const std::array<float, 3>& p, UpAxis srcAxis, float metersPerUnit) noexcept
{
    if (srcAxis == UpAxis::Z) {
        return PosZToY(p, metersPerUnit);
    }
    const float s = (metersPerUnit > 0.0f) ? metersPerUnit : 1.0f;
    return { p[0] * s, p[1] * s, p[2] * s };
}

std::array<float, 3> FrameTransform::ToCanonicalScale(
    const std::array<float, 3>& s, UpAxis srcAxis, float metersPerUnit) noexcept
{
    if (srcAxis == UpAxis::Z) {
        return ScaleZToY(s, metersPerUnit);
    }
    const float m = (metersPerUnit > 0.0f) ? metersPerUnit : 1.0f;
    return { std::abs(s[0]) * m, std::abs(s[1]) * m, std::abs(s[2]) * m };
}

std::array<float, 4> FrameTransform::ToCanonicalQuat(
    const std::array<float, 4>& qXYZW, UpAxis srcAxis) noexcept
{
    if (srcAxis == UpAxis::Z) {
        return QuatZToY(qXYZW);
    }
    return CanonicalizeQuatXYZW(qXYZW);
}

void FrameTransform::DecomposeUsdRowMajorMatrix4d(
    const std::array<double, 16>& rowMajorM,
    std::array<float, 3>& outTranslate,
    std::array<float, 4>& outOrientXYZW,
    std::array<float, 3>& outScale) noexcept
{
    // OpenUSD uses row-vector convention: p_world = p_local * M_rowMajor.
    // Translation sits in row 3: (M[12], M[13], M[14]).
    // Basis vectors for local X, Y, Z axes sit in rows 0, 1, 2 -> columns 0, 1, 2 of standard M_col = M_rowMajor^T.
    outTranslate = {
        static_cast<float>(rowMajorM[12]),
        static_cast<float>(rowMajorM[13]),
        static_cast<float>(rowMajorM[14])
    };

    double c0[3] = { rowMajorM[0], rowMajorM[1], rowMajorM[2] };
    double c1[3] = { rowMajorM[4], rowMajorM[5], rowMajorM[6] };
    double c2[3] = { rowMajorM[8], rowMajorM[9], rowMajorM[10] };

    double sx = std::sqrt(c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2]);
    double sy = std::sqrt(c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]);
    double sz = std::sqrt(c2[0] * c2[0] + c2[1] * c2[1] + c2[2] * c2[2]);

    const double det =
        c0[0] * (c1[1] * c2[2] - c1[2] * c2[1]) -
        c0[1] * (c1[0] * c2[2] - c1[2] * c2[0]) +
        c0[2] * (c1[0] * c2[1] - c1[1] * c2[0]);
    if (det < 0.0) {
        sx = -sx;
        c0[0] = -c0[0];
        c0[1] = -c0[1];
        c0[2] = -c0[2];
    }

    outScale = {
        static_cast<float>(sx),
        static_cast<float>(sy),
        static_cast<float>(sz)
    };

    constexpr double kEps = 1e-9;
    if (std::abs(sx) > kEps && std::abs(sy) > kEps && std::abs(sz) > kEps) {
        const double invX = 1.0 / std::abs(sx);
        const double invY = 1.0 / sy;
        const double invZ = 1.0 / sz;
        // Column-vector rotation matrix: columns are normalized c0, c1, c2
        double rot[3][3] = {
            { c0[0] * invX, c1[0] * invY, c2[0] * invZ },
            { c0[1] * invX, c1[1] * invY, c2[1] * invZ },
            { c0[2] * invX, c1[2] * invY, c2[2] * invZ }
        };
        outOrientXYZW = RotMat3ToQuatXYZW(rot);
    } else {
        outOrientXYZW = { 0.0f, 0.0f, 0.0f, 1.0f };
    }
}

std::array<double, 16> FrameTransform::ComposeUsdRowMajorMatrix4d(
    const std::array<float, 3>& translate,
    const std::array<float, 4>& orientXYZW,
    const std::array<float, 3>& scale) noexcept
{
    const auto q = CanonicalizeQuatXYZW(orientXYZW);
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    const double xx = x * x, yy = y * y, zz = z * z;
    const double xy = x * y, xz = x * z, yz = y * z;
    const double wx = w * x, wy = w * y, wz = w * z;

    // Column-vector R columns:
    const double r00 = 1.0 - 2.0 * (yy + zz);
    const double r10 = 2.0 * (xy + wz);
    const double r20 = 2.0 * (xz - wy);

    const double r01 = 2.0 * (xy - wz);
    const double r11 = 1.0 - 2.0 * (xx + zz);
    const double r21 = 2.0 * (yz + wx);

    const double r02 = 2.0 * (xz + wy);
    const double r12 = 2.0 * (yz - wx);
    const double r22 = 1.0 - 2.0 * (xx + yy);

    // Row-vector USD matrix M = S * R^T * T_row:
    // Row 0 = sx * col0(R), Row 1 = sy * col1(R), Row 2 = sz * col2(R), Row 3 = (tx, ty, tz, 1)
    const double sx = scale[0], sy = scale[1], sz = scale[2];
    return {
        sx * r00, sx * r10, sx * r20, 0.0,
        sy * r01, sy * r11, sy * r21, 0.0,
        sz * r02, sz * r12, sz * r22, 0.0,
        static_cast<double>(translate[0]),
        static_cast<double>(translate[1]),
        static_cast<double>(translate[2]),
        1.0
    };
}

std::array<double, 16> FrameTransform::MultiplyUsdRowMajorMatrix4d(
    const std::array<double, 16>& a,
    const std::array<double, 16>& b) noexcept
{
    std::array<double, 16> out{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            double sum = 0.0;
            for (int k = 0; k < 4; ++k) {
                sum += a[r * 4 + k] * b[k * 4 + c];
            }
            out[r * 4 + c] = sum;
        }
    }
    return out;
}

} // namespace rt::usd

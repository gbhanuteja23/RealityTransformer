#include "rt_usd/state_bridge.hpp"

#include <algorithm>
#include <cstring>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace rt::usd {

namespace {

#ifdef _WIN32
void EnsureWinsock() {
    static bool s_Init = []() {
        WSADATA wsa{};
        return WSAStartup(MAKEWORD(2, 2), &wsa) == 0;
    }();
    (void)s_Init;
}
void CloseSock(intptr_t s) {
    if (s != -1) {
        closesocket(static_cast<SOCKET>(s));
    }
}
#else
void EnsureWinsock() {}
void CloseSock(intptr_t s) {
    if (s >= 0) {
        close(static_cast<int>(s));
    }
}
#endif

template <typename T>
void AppendPOD(std::vector<uint8_t>& buf, const T& val) {
    const size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &val, sizeof(T));
}

template <typename T>
bool ReadPOD(const uint8_t* data, size_t size, size_t& cursor, T& out) {
    if (cursor + sizeof(T) > size) {
        return false;
    }
    std::memcpy(&out, data + cursor, sizeof(T));
    cursor += sizeof(T);
    return true;
}

#pragma pack(push, 1)
struct WireHeader {
    uint32_t magic;
    uint16_t version;
    uint16_t flags;
    uint64_t step_index;
    double sim_time_sec;
    uint32_t prim_count;
    uint32_t ghost_count;
    char source_name[32];
};
#pragma pack(pop)

static_assert(sizeof(WireHeader) == 64, "WireHeader must be 64 bytes packed");

} // namespace

WireEncodeResult EncodeStateBridgeFrame(const StateBridgeFrame& frame) {
    WireEncodeResult res;
    res.bytes.reserve(512);

    WireHeader hdr{};
    hdr.magic = kStateBridgeMagic;
    hdr.version = kStateBridgeVersion;
    hdr.flags = 0u;
    if (frame.source_up_axis == UpAxis::Z) {
        hdr.flags |= kStateBridgeFlagSourceZUp;
    }
    if (frame.source_quat_wxyz) {
        hdr.flags |= kStateBridgeFlagQuatWXYZ;
    }
    hdr.step_index = frame.step_index;
    hdr.sim_time_sec = frame.sim_time_sec;
    hdr.prim_count = static_cast<uint32_t>(frame.prims.size());
    hdr.ghost_count = static_cast<uint32_t>(frame.ghosts.size());
    std::memset(hdr.source_name, 0, sizeof(hdr.source_name));
    const size_t nameLen = std::min(frame.source_name.size(), sizeof(hdr.source_name) - 1);
    std::memcpy(hdr.source_name, frame.source_name.data(), nameLen);

    AppendPOD(res.bytes, hdr);

    for (const auto& p : frame.prims) {
        if (p.prim_path.size() > 65535u) {
            res.error = "Prim path exceeds 65535 bytes";
            res.bytes.clear();
            return res;
        }
        const uint16_t plen = static_cast<uint16_t>(p.prim_path.size());
        AppendPOD(res.bytes, plen);
        res.bytes.insert(res.bytes.end(), p.prim_path.begin(), p.prim_path.end());
        AppendPOD(res.bytes, p.pos);
        AppendPOD(res.bytes, p.quat);
        AppendPOD(res.bytes, p.scale);
        const uint8_t vis = p.visible ? 1u : 0u;
        AppendPOD(res.bytes, vis);

        if (res.bytes.size() > kMaxUdpDatagramBytes) {
            res.error = "StateBridge UDP datagram exceeds 65,000-byte limit (" +
                std::to_string(res.bytes.size()) + " bytes). Split prim updates or reduce prim count.";
            res.bytes.clear();
            return res;
        }
    }

    for (const auto& g : frame.ghosts) {
        if (g.prim_path.size() > 65535u) {
            res.error = "Ghost prim path exceeds 65535 bytes";
            res.bytes.clear();
            return res;
        }
        const uint16_t plen = static_cast<uint16_t>(g.prim_path.size());
        AppendPOD(res.bytes, plen);
        res.bytes.insert(res.bytes.end(), g.prim_path.begin(), g.prim_path.end());
        AppendPOD(res.bytes, g.pred_pos);
        AppendPOD(res.bytes, g.pred_quat);
        AppendPOD(res.bytes, g.epistemic_std);

        if (res.bytes.size() > kMaxUdpDatagramBytes) {
            res.error = "StateBridge UDP datagram exceeds 65,000-byte limit (" +
                std::to_string(res.bytes.size()) + " bytes). Split prim updates or reduce ghost count.";
            res.bytes.clear();
            return res;
        }
    }

    res.success = true;
    return res;
}

bool DecodeStateBridgeFrame(const uint8_t* data, size_t size, StateBridgeFrame& outFrame, std::string* outError) {
    if (data == nullptr || size < sizeof(WireHeader)) {
        if (outError) *outError = "Datagram smaller than StateBridge header";
        return false;
    }

    size_t cursor = 0;
    WireHeader hdr{};
    if (!ReadPOD(data, size, cursor, hdr)) {
        if (outError) *outError = "Failed reading StateBridge header";
        return false;
    }
    if (hdr.magic != kStateBridgeMagic || hdr.version != kStateBridgeVersion) {
        if (outError) *outError = "Invalid StateBridge magic or version";
        return false;
    }

    const bool srcZUp = (hdr.flags & kStateBridgeFlagSourceZUp) != 0u;
    const bool srcWXYZ = (hdr.flags & kStateBridgeFlagQuatWXYZ) != 0u;

    outFrame.step_index = hdr.step_index;
    outFrame.sim_time_sec = hdr.sim_time_sec;
    outFrame.source_up_axis = srcZUp ? UpAxis::Z : UpAxis::Y;
    outFrame.source_quat_wxyz = srcWXYZ;
    hdr.source_name[sizeof(hdr.source_name) - 1] = '\0';
    outFrame.source_name = hdr.source_name;
    outFrame.prims.clear();
    outFrame.ghosts.clear();
    outFrame.prims.reserve(std::min<uint32_t>(hdr.prim_count, 2048u));
    outFrame.ghosts.reserve(std::min<uint32_t>(hdr.ghost_count, 2048u));

    for (uint32_t i = 0; i < hdr.prim_count; ++i) {
        uint16_t plen = 0;
        if (!ReadPOD(data, size, cursor, plen) || cursor + plen > size) {
            if (outError) *outError = "Truncated prim path in StateBridge datagram";
            return false;
        }
        BridgePrimPose pose;
        pose.prim_path.assign(reinterpret_cast<const char*>(data + cursor), plen);
        cursor += plen;

        std::array<float, 3> rawPos{};
        std::array<float, 4> rawQuat{};
        std::array<float, 3> rawScale{};
        uint8_t vis = 1u;
        if (!ReadPOD(data, size, cursor, rawPos) ||
            !ReadPOD(data, size, cursor, rawQuat) ||
            !ReadPOD(data, size, cursor, rawScale) ||
            !ReadPOD(data, size, cursor, vis)) {
            if (outError) *outError = "Truncated prim pose payload in StateBridge datagram";
            return false;
        }

        const auto qXYZW = srcWXYZ
            ? FrameTransform::QuatWXYZToXYZW(rawQuat)
            : FrameTransform::CanonicalizeQuatXYZW(rawQuat);

        if (srcZUp) {
            pose.pos = FrameTransform::PosZToY(rawPos, 1.0f);
            pose.quat = FrameTransform::QuatZToY(qXYZW);
            pose.scale = FrameTransform::ScaleZToY(rawScale, 1.0f);
        } else {
            pose.pos = rawPos;
            pose.quat = qXYZW;
            pose.scale = { std::abs(rawScale[0]), std::abs(rawScale[1]), std::abs(rawScale[2]) };
        }
        pose.visible = (vis != 0u);
        outFrame.prims.push_back(std::move(pose));
    }

    for (uint32_t i = 0; i < hdr.ghost_count; ++i) {
        uint16_t plen = 0;
        if (!ReadPOD(data, size, cursor, plen) || cursor + plen > size) {
            if (outError) *outError = "Truncated ghost prim path in StateBridge datagram";
            return false;
        }
        BridgeGhostPose ghost;
        ghost.prim_path.assign(reinterpret_cast<const char*>(data + cursor), plen);
        cursor += plen;

        std::array<float, 3> rawPos{};
        std::array<float, 4> rawQuat{};
        float epistemic = 0.0f;
        if (!ReadPOD(data, size, cursor, rawPos) ||
            !ReadPOD(data, size, cursor, rawQuat) ||
            !ReadPOD(data, size, cursor, epistemic)) {
            if (outError) *outError = "Truncated ghost pose payload in StateBridge datagram";
            return false;
        }

        const auto qXYZW = srcWXYZ
            ? FrameTransform::QuatWXYZToXYZW(rawQuat)
            : FrameTransform::CanonicalizeQuatXYZW(rawQuat);

        if (srcZUp) {
            ghost.pred_pos = FrameTransform::PosZToY(rawPos, 1.0f);
            ghost.pred_quat = FrameTransform::QuatZToY(qXYZW);
        } else {
            ghost.pred_pos = rawPos;
            ghost.pred_quat = qXYZW;
        }
        ghost.epistemic_std = epistemic;
        outFrame.ghosts.push_back(std::move(ghost));
    }

    return true;
}

StateBridgeServer::~StateBridgeServer() {
    Stop();
}

bool StateBridgeServer::Start(const std::string& bindHost, uint16_t port, std::string* outError) {
    Stop();
    EnsureWinsock();

#ifdef _WIN32
    SOCKET sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (sock == INVALID_SOCKET) {
        if (outError) *outError = "Failed creating UDP socket";
        return false;
    }
    u_long nonBlocking = 1;
    ioctlsocket(sock, FIONBIO, &nonBlocking);
    const char reuse = 1;
    setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
#else
    int sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (sock < 0) {
        if (outError) *outError = "Failed creating UDP socket";
        return false;
    }
    const int flags = fcntl(sock, F_GETFL, 0);
    if (flags >= 0) {
        fcntl(sock, F_SETFL, flags | O_NONBLOCK);
    }
    const int reuse = 1;
    setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (bindHost.empty() || bindHost == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (inet_pton(AF_INET, bindHost.c_str(), &addr.sin_addr) != 1) {
        CloseSock(static_cast<intptr_t>(sock));
        if (outError) *outError = "Invalid IPv4 bind host: " + bindHost;
        return false;
    }

    if (bind(sock, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        CloseSock(static_cast<intptr_t>(sock));
        if (outError) *outError = "Failed binding UDP " + bindHost + ":" + std::to_string(port);
        return false;
    }

    m_Socket = static_cast<intptr_t>(sock);
    m_BindHost = bindHost.empty() ? "0.0.0.0" : bindHost;
    m_Port = port;
    m_Running = true;
    m_PacketsReceived = 0;
    m_RecvBuf.resize(65536u);
    return true;
}

void StateBridgeServer::Stop() {
    if (m_Socket != -1) {
        CloseSock(m_Socket);
        m_Socket = -1;
    }
    m_Running = false;
}

bool StateBridgeServer::PollLatest(StateBridgeFrame& outFrame) {
    if (!m_Running || m_Socket == -1) {
        return false;
    }

    bool gotAny = false;
    StateBridgeFrame candidate;
    for (int iter = 0; iter < 64; ++iter) {
#ifdef _WIN32
        const int n = recvfrom(
            static_cast<SOCKET>(m_Socket),
            reinterpret_cast<char*>(m_RecvBuf.data()),
            static_cast<int>(m_RecvBuf.size()),
            0, nullptr, nullptr);
#else
        const ssize_t n = recvfrom(
            static_cast<int>(m_Socket),
            m_RecvBuf.data(),
            m_RecvBuf.size(),
            0, nullptr, nullptr);
#endif
        if (n <= 0) {
            break;
        }
        if (DecodeStateBridgeFrame(m_RecvBuf.data(), static_cast<size_t>(n), candidate, nullptr)) {
            outFrame = std::move(candidate);
            gotAny = true;
            ++m_PacketsReceived;
        }
    }
    return gotAny;
}

StateBridgeClient::~StateBridgeClient() {
    Close();
}

bool StateBridgeClient::Connect(const std::string& host, uint16_t port, std::string* outError) {
    Close();
    EnsureWinsock();

#ifdef _WIN32
    SOCKET sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (sock == INVALID_SOCKET) {
        if (outError) *outError = "Failed creating UDP client socket";
        return false;
    }
#else
    int sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (sock < 0) {
        if (outError) *outError = "Failed creating UDP client socket";
        return false;
    }
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        CloseSock(static_cast<intptr_t>(sock));
        if (outError) *outError = "Invalid IPv4 host: " + host;
        return false;
    }

    if (connect(sock, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        CloseSock(static_cast<intptr_t>(sock));
        if (outError) *outError = "Failed connecting UDP client socket";
        return false;
    }

    m_Socket = static_cast<intptr_t>(sock);
    m_Host = host;
    m_Port = port;
    return true;
}

void StateBridgeClient::Close() {
    if (m_Socket != -1) {
        CloseSock(m_Socket);
        m_Socket = -1;
    }
}

bool StateBridgeClient::SendFrame(const StateBridgeFrame& frame, std::string* outError) {
    if (m_Socket == -1) {
        if (outError) *outError = "StateBridgeClient is not connected";
        return false;
    }
    const WireEncodeResult encoded = EncodeStateBridgeFrame(frame);
    if (!encoded.success) {
        if (outError) *outError = encoded.error;
        return false;
    }
#ifdef _WIN32
    const int sent = send(
        static_cast<SOCKET>(m_Socket),
        reinterpret_cast<const char*>(encoded.bytes.data()),
        static_cast<int>(encoded.bytes.size()),
        0);
#else
    const ssize_t sent = send(
        static_cast<int>(m_Socket),
        encoded.bytes.data(),
        encoded.bytes.size(),
        0);
#endif
    if (sent < 0 || static_cast<size_t>(sent) != encoded.bytes.size()) {
        if (outError) *outError = "UDP send failed or truncated";
        return false;
    }
    return true;
}

} // namespace rt::usd

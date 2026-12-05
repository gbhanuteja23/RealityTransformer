#pragma once

#include "rt_usd/frame_transform.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rt::usd {

inline constexpr uint32_t kStateBridgeMagic = 0x52545342u; // "RTSB"
inline constexpr uint16_t kStateBridgeVersion = 1u;
inline constexpr uint16_t kStateBridgeFlagSourceZUp = 1u << 0;
inline constexpr uint16_t kStateBridgeFlagQuatWXYZ = 1u << 1;
inline constexpr uint16_t kDefaultBridgePort = 5555u;
inline constexpr size_t kMaxUdpDatagramBytes = 65000u;

struct BridgePrimPose {
    std::string prim_path;
    std::array<float, 3> pos{ 0.0f, 0.0f, 0.0f };
    std::array<float, 4> quat{ 0.0f, 0.0f, 0.0f, 1.0f }; // Canonical (x,y,z,w) after decode
    std::array<float, 3> scale{ 1.0f, 1.0f, 1.0f };
    bool visible = true;
};

struct BridgeGhostPose {
    std::string prim_path;
    std::array<float, 3> pred_pos{ 0.0f, 0.0f, 0.0f };
    std::array<float, 4> pred_quat{ 0.0f, 0.0f, 0.0f, 1.0f }; // Canonical (x,y,z,w) after decode
    float epistemic_std = 0.0f;
};

struct StateBridgeFrame {
    uint64_t step_index = 0;
    double sim_time_sec = 0.0;
    UpAxis source_up_axis = UpAxis::Y;
    bool source_quat_wxyz = false;
    std::string source_name = "ExternalPython";
    std::vector<BridgePrimPose> prims;
    std::vector<BridgeGhostPose> ghosts;
};

struct WireEncodeResult {
    bool success = false;
    std::string error;
    std::vector<uint8_t> bytes;
};

// Encode a StateBridgeFrame into a single binary UDP datagram.
// Fails loudly if the payload exceeds kMaxUdpDatagramBytes (65,000 bytes).
WireEncodeResult EncodeStateBridgeFrame(const StateBridgeFrame& frame);

// Decode a binary UDP datagram and convert all prim/ghost poses into canonical
// RealityTransformer Y-up, (x,y,z,w) w>=0 coordinates using FrameTransform.
bool DecodeStateBridgeFrame(const uint8_t* data, size_t size, StateBridgeFrame& outFrame, std::string* outError = nullptr);

class StateBridgeServer {
public:
    StateBridgeServer() = default;
    ~StateBridgeServer();

    StateBridgeServer(const StateBridgeServer&) = delete;
    StateBridgeServer& operator=(const StateBridgeServer&) = delete;

    // Bind non-blocking UDP socket (host defaults to "127.0.0.1"; pass "0.0.0.0" for WSL2 <-> Windows).
    bool Start(const std::string& bindHost = "127.0.0.1", uint16_t port = kDefaultBridgePort, std::string* outError = nullptr);
    void Stop();

    bool IsRunning() const noexcept { return m_Running; }
    const std::string& GetBindHost() const noexcept { return m_BindHost; }
    uint16_t GetPort() const noexcept { return m_Port; }

    // Drains queued UDP datagrams and outputs the newest valid frame. Returns true if a frame arrived.
    bool PollLatest(StateBridgeFrame& outFrame);

    uint64_t GetPacketsReceived() const noexcept { return m_PacketsReceived; }

private:
    intptr_t m_Socket = -1;
    bool m_Running = false;
    std::string m_BindHost = "127.0.0.1";
    uint16_t m_Port = kDefaultBridgePort;
    uint64_t m_PacketsReceived = 0;
    std::vector<uint8_t> m_RecvBuf;
};

class StateBridgeClient {
public:
    StateBridgeClient() = default;
    ~StateBridgeClient();

    StateBridgeClient(const StateBridgeClient&) = delete;
    StateBridgeClient& operator=(const StateBridgeClient&) = delete;

    bool Connect(const std::string& host = "127.0.0.1", uint16_t port = kDefaultBridgePort, std::string* outError = nullptr);
    void Close();

    bool SendFrame(const StateBridgeFrame& frame, std::string* outError = nullptr);

private:
    intptr_t m_Socket = -1;
    std::string m_Host = "127.0.0.1";
    uint16_t m_Port = kDefaultBridgePort;
};

} // namespace rt::usd

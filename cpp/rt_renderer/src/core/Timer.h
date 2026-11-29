#pragma once

#include <chrono>
#include <cstdint>

namespace RealityTransformer {

class Timer {
public:
    Timer();

    void Reset();
    // Advances frame clock, clamps returned dt to maxDeltaSeconds (pass <= 0 to disable clamping)
    float Tick(float maxDeltaSeconds = 0.25f);

    float GetDeltaSeconds() const noexcept { return m_DeltaSeconds; }
    float GetRawDeltaSeconds() const noexcept { return m_RawDeltaSeconds; }
    double GetElapsedSeconds() const noexcept;
    double GetElapsedMilliseconds() const noexcept;
    uint64_t GetFrameCount() const noexcept { return m_FrameCount; }

private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point m_StartTime;
    Clock::time_point m_LastTickTime;
    float m_DeltaSeconds = 0.0f;
    float m_RawDeltaSeconds = 0.0f;
    uint64_t m_FrameCount = 0;
};

} // namespace RealityTransformer

#include "core/Timer.h"

#include <algorithm>

namespace RealityTransformer {

Timer::Timer() {
    Reset();
}

void Timer::Reset() {
    const auto now = Clock::now();
    m_StartTime = now;
    m_LastTickTime = now;
    m_DeltaSeconds = 0.0f;
    m_RawDeltaSeconds = 0.0f;
    m_FrameCount = 0;
}

float Timer::Tick(float maxDeltaSeconds) {
    const auto now = Clock::now();
    const std::chrono::duration<float> delta = now - m_LastTickTime;
    m_LastTickTime = now;

    m_RawDeltaSeconds = std::max(0.0f, delta.count());
    m_DeltaSeconds = (maxDeltaSeconds > 0.0f)
        ? std::min(m_RawDeltaSeconds, maxDeltaSeconds)
        : m_RawDeltaSeconds;
    ++m_FrameCount;
    return m_DeltaSeconds;
}

double Timer::GetElapsedSeconds() const noexcept {
    const auto now = Clock::now();
    return std::chrono::duration<double>(now - m_StartTime).count();
}

double Timer::GetElapsedMilliseconds() const noexcept {
    const auto now = Clock::now();
    return std::chrono::duration<double, std::milli>(now - m_StartTime).count();
}

} // namespace RealityTransformer

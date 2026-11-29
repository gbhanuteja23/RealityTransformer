#include "core/Logger.h"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <utility>
#include <vector>

namespace RealityTransformer {

namespace {

struct SinkEntry {
    uint64_t id = 0;
    Logger::SinkFn fn;
};

struct LoggerState {
    std::mutex stateMutex;
    std::mutex consoleMutex;
    LogLevel minLevel = LogLevel::Trace;
    bool consoleEnabled = true;
    uint64_t nextSinkId = 1;
    std::vector<SinkEntry> sinks;
};

LoggerState& GetLoggerState() {
    static LoggerState state;
    return state;
}

const char* LevelToString(LogLevel level) noexcept {
    switch (level) {
        case LogLevel::Trace: return "TRACE";
        case LogLevel::Info:  return "INFO";
        case LogLevel::Warn:  return "WARN";
        case LogLevel::Error: return "ERROR";
        case LogLevel::Fatal: return "FATAL";
    }
    return "UNKNOWN";
}

std::string FormatTimestamp() {
    const auto now = std::chrono::system_clock::now();
    const auto secs = std::chrono::time_point_cast<std::chrono::seconds>(now);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - secs).count();
    const std::time_t rawTime = std::chrono::system_clock::to_time_t(secs);

    std::tm localTm{};
#if defined(_WIN32)
    localtime_s(&localTm, &rawTime);
#else
    localtime_r(&rawTime, &localTm);
#endif

    std::ostringstream oss;
    oss << std::put_time(&localTm, "%Y-%m-%d %H:%M:%S")
        << '.' << std::setw(3) << std::setfill('0') << ms;
    return oss.str();
}

} // namespace

void Logger::SetMinLevel(LogLevel level) {
    auto& state = GetLoggerState();
    std::lock_guard<std::mutex> lock(state.stateMutex);
    state.minLevel = level;
}

LogLevel Logger::GetMinLevel() {
    auto& state = GetLoggerState();
    std::lock_guard<std::mutex> lock(state.stateMutex);
    return state.minLevel;
}

void Logger::SetConsoleEnabled(bool enabled) {
    auto& state = GetLoggerState();
    std::lock_guard<std::mutex> lock(state.stateMutex);
    state.consoleEnabled = enabled;
}

uint64_t Logger::AddSink(SinkFn sink) {
    auto& state = GetLoggerState();
    std::lock_guard<std::mutex> lock(state.stateMutex);
    const uint64_t id = state.nextSinkId++;
    state.sinks.push_back({ id, std::move(sink) });
    return id;
}

void Logger::RemoveSink(uint64_t sinkId) {
    auto& state = GetLoggerState();
    std::lock_guard<std::mutex> lock(state.stateMutex);
    auto& sinks = state.sinks;
    sinks.erase(
        std::remove_if(sinks.begin(), sinks.end(),
            [sinkId](const SinkEntry& entry) { return entry.id == sinkId; }),
        sinks.end());
}

void Logger::ClearSinks() {
    auto& state = GetLoggerState();
    std::lock_guard<std::mutex> lock(state.stateMutex);
    state.sinks.clear();
}

void Logger::Log(LogLevel level, std::string_view category, std::string_view message) {
    auto& state = GetLoggerState();

    bool consoleEnabled = false;
    std::vector<SinkEntry> sinksCopy;
    {
        std::lock_guard<std::mutex> lock(state.stateMutex);
        if (static_cast<uint8_t>(level) < static_cast<uint8_t>(state.minLevel)) {
            return;
        }
        consoleEnabled = state.consoleEnabled;
        sinksCopy = state.sinks;
    }

    std::ostringstream oss;
    oss << '[' << FormatTimestamp() << "] [" << LevelToString(level) << "] ["
        << category << "] " << message;
    const std::string formatted = oss.str();

    if (consoleEnabled) {
        std::lock_guard<std::mutex> consoleLock(state.consoleMutex);
        if (level >= LogLevel::Error) {
            std::cerr << formatted << '\n';
        } else {
            std::cout << formatted << '\n';
        }
    }

    for (const auto& sink : sinksCopy) {
        if (sink.fn) {
            sink.fn(level, formatted);
        }
    }
}

void Logger::Trace(std::string_view category, std::string_view message) {
    Log(LogLevel::Trace, category, message);
}

void Logger::Info(std::string_view category, std::string_view message) {
    Log(LogLevel::Info, category, message);
}

void Logger::Warn(std::string_view category, std::string_view message) {
    Log(LogLevel::Warn, category, message);
}

void Logger::Error(std::string_view category, std::string_view message) {
    Log(LogLevel::Error, category, message);
}

void Logger::Fatal(std::string_view category, std::string_view message) {
    Log(LogLevel::Fatal, category, message);
}

} // namespace RealityTransformer

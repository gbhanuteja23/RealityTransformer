#pragma once

#include <cstdint>
#include <functional>
#include <string_view>

namespace RealityTransformer {

enum class LogLevel : uint8_t {
    Trace = 0,
    Info,
    Warn,
    Error,
    Fatal
};

class Logger {
public:
    using SinkFn = std::function<void(LogLevel level, std::string_view formattedLine)>;

    static void SetMinLevel(LogLevel level);
    static LogLevel GetMinLevel();
    static void SetConsoleEnabled(bool enabled);

    static uint64_t AddSink(SinkFn sink);
    static void RemoveSink(uint64_t sinkId);
    static void ClearSinks();

    static void Log(LogLevel level, std::string_view category, std::string_view message);
    static void Trace(std::string_view category, std::string_view message);
    static void Info(std::string_view category, std::string_view message);
    static void Warn(std::string_view category, std::string_view message);
    static void Error(std::string_view category, std::string_view message);
    static void Fatal(std::string_view category, std::string_view message);
};

} // namespace RealityTransformer

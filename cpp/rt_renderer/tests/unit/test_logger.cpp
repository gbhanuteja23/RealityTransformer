#include "TestHarness.h"
#include "core/Logger.h"

#include <mutex>
#include <regex>
#include <string>
#include <thread>
#include <vector>

using namespace RealityTransformer;

RT_TEST_CASE(Logger_MinLevelFilteringAndSinkLifecycle) {
    Logger::ClearSinks();
    Logger::SetConsoleEnabled(false);
    Logger::SetMinLevel(LogLevel::Warn);

    std::vector<std::string> captured;
    const uint64_t sinkId = Logger::AddSink([&](LogLevel, std::string_view line) {
        captured.emplace_back(line);
    });

    Logger::Trace("UnitTest", "trace msg");
    Logger::Info("UnitTest", "info msg");
    Logger::Warn("UnitTest", "warn msg");
    Logger::Error("UnitTest", "error msg");

    RT_EXPECT_EQ(captured.size(), size_t{ 2 });
    if (captured.size() == 2) {
        RT_EXPECT_CONTAINS(captured[0], "[WARN]");
        RT_EXPECT_CONTAINS(captured[0], "[UnitTest]");
        RT_EXPECT_CONTAINS(captured[0], "warn msg");
        RT_EXPECT_CONTAINS(captured[1], "[ERROR]");
        RT_EXPECT_CONTAINS(captured[1], "error msg");

        // Verify timestamp format [YYYY-MM-DD HH:MM:SS.mmm]
        const std::regex tsPattern(R"(^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}\] .*)");
        RT_EXPECT_TRUE(std::regex_match(captured[0], tsPattern));
    }

    Logger::RemoveSink(sinkId);
    Logger::Fatal("UnitTest", "after remove");
    RT_EXPECT_EQ(captured.size(), size_t{ 2 });

    Logger::SetMinLevel(LogLevel::Trace);
    Logger::SetConsoleEnabled(true);
    Logger::ClearSinks();
}

RT_TEST_CASE(Logger_MultiThreadedSafety) {
    Logger::ClearSinks();
    Logger::SetConsoleEnabled(false);
    Logger::SetMinLevel(LogLevel::Trace);

    std::mutex vecMutex;
    std::vector<std::string> lines;
    Logger::AddSink([&](LogLevel, std::string_view line) {
        std::lock_guard<std::mutex> lock(vecMutex);
        lines.emplace_back(line);
    });

    constexpr int kThreads = 4;
    constexpr int kMsgsPerThread = 50;
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([t]() {
            for (int i = 0; i < kMsgsPerThread; ++i) {
                Logger::Info("MT", "thread=" + std::to_string(t) + " i=" + std::to_string(i));
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }

    RT_EXPECT_EQ(lines.size(), static_cast<size_t>(kThreads * kMsgsPerThread));

    Logger::ClearSinks();
    Logger::SetConsoleEnabled(true);
}

RT_TEST_CASE(Logger_EightThreadStressAndSinkSafety) {
    Logger::ClearSinks();
    Logger::SetConsoleEnabled(false);
    Logger::SetMinLevel(LogLevel::Trace);

    std::mutex vecMutex;
    std::vector<std::string> lines;
    const uint64_t sinkId = Logger::AddSink([&](LogLevel, std::string_view line) {
        std::lock_guard<std::mutex> lock(vecMutex);
        lines.emplace_back(line);
    });

    constexpr int kThreads = 8;
    constexpr int kMsgsPerThread = 250;
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([t]() {
            for (int i = 0; i < kMsgsPerThread; ++i) {
                Logger::Info("Stress8", "t=" + std::to_string(t) + " i=" + std::to_string(i));
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }

    RT_EXPECT_EQ(lines.size(), static_cast<size_t>(kThreads * kMsgsPerThread));
    for (const auto& line : lines) {
        RT_EXPECT_CONTAINS(line, "[INFO] [Stress8]");
    }

    Logger::RemoveSink(sinkId);
    Logger::ClearSinks();
    Logger::SetConsoleEnabled(true);
}

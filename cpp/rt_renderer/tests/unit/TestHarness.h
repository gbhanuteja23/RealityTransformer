#pragma once

#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace RealityTransformer::Test {

struct TestContext {
    int failureCount = 0;
    std::vector<std::string> failures;

    void AddFailure(const char* file, int line, const std::string& msg) {
        ++failureCount;
        std::ostringstream oss;
        oss << file << ':' << line << ": " << msg;
        failures.push_back(oss.str());
    }
};

using TestFn = void (*)(TestContext& ctx);

struct TestEntry {
    const char* name;
    TestFn fn;
};

inline std::vector<TestEntry>& GetRegistry() {
    static std::vector<TestEntry> registry;
    return registry;
}

struct AutoRegistrar {
    AutoRegistrar(const char* name, TestFn fn) {
        GetRegistry().push_back({ name, fn });
    }
};

inline int RunAllTests() {
    int passed = 0;
    int failed = 0;
    const auto& registry = GetRegistry();

    for (const auto& entry : registry) {
        TestContext ctx;
        entry.fn(ctx);
        if (ctx.failureCount == 0) {
            ++passed;
            std::cout << "[PASS] " << entry.name << '\n';
        } else {
            ++failed;
            std::cerr << "[FAIL] " << entry.name << " (" << ctx.failureCount << " failure(s)):\n";
            for (const auto& msg : ctx.failures) {
                std::cerr << "  " << msg << '\n';
            }
        }
    }

    std::cout << "Summary: " << passed << " passed, " << failed << " failed (total "
              << registry.size() << ")\n";
    return failed == 0 ? 0 : 1;
}

} // namespace RealityTransformer::Test

#define RT_CONCAT_IMPL(a, b) a##b
#define RT_CONCAT(a, b) RT_CONCAT_IMPL(a, b)

#define RT_TEST_CASE(TestName)                                                      \
    static void TestName(RealityTransformer::Test::TestContext& rt_ctx);            \
    static const RealityTransformer::Test::AutoRegistrar RT_CONCAT(rt_reg_, TestName)( \
        #TestName, &TestName);                                                      \
    static void TestName(RealityTransformer::Test::TestContext& rt_ctx)

#define RT_EXPECT_TRUE(cond)                                                        \
    do {                                                                            \
        if (!(cond)) {                                                              \
            rt_ctx.AddFailure(__FILE__, __LINE__, "Expected true: " #cond);         \
        }                                                                           \
    } while (false)

#define RT_EXPECT_FALSE(cond)                                                       \
    do {                                                                            \
        if ((cond)) {                                                               \
            rt_ctx.AddFailure(__FILE__, __LINE__, "Expected false: " #cond);        \
        }                                                                           \
    } while (false)

#define RT_EXPECT_EQ(a, b)                                                          \
    do {                                                                            \
        const auto& rt_a = (a);                                                     \
        const auto& rt_b = (b);                                                     \
        if (!(rt_a == rt_b)) {                                                      \
            std::ostringstream rt_oss;                                              \
            rt_oss << "Expected (" #a ") == (" #b "), got [" << rt_a << "] vs ["    \
                   << rt_b << "]";                                                  \
            rt_ctx.AddFailure(__FILE__, __LINE__, rt_oss.str());                    \
        }                                                                           \
    } while (false)

#define RT_EXPECT_NE(a, b)                                                          \
    do {                                                                            \
        const auto& rt_a = (a);                                                     \
        const auto& rt_b = (b);                                                     \
        if (rt_a == rt_b) {                                                         \
            std::ostringstream rt_oss;                                              \
            rt_oss << "Expected (" #a ") != (" #b "), both equal [" << rt_a << "]"; \
            rt_ctx.AddFailure(__FILE__, __LINE__, rt_oss.str());                    \
        }                                                                           \
    } while (false)

#define RT_EXPECT_CONTAINS(haystack, needle)                                        \
    do {                                                                            \
        const std::string_view rt_h(haystack);                                      \
        const std::string_view rt_n(needle);                                        \
        if (rt_h.find(rt_n) == std::string_view::npos) {                            \
            std::ostringstream rt_oss;                                              \
            rt_oss << "Expected substring \"" << rt_n << "\" in:\n" << rt_h;        \
            rt_ctx.AddFailure(__FILE__, __LINE__, rt_oss.str());                    \
        }                                                                           \
    } while (false)

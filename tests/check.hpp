// Minimal test harness: named cases, tolerance checks, a summary and a non-zero exit code on failure.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <string>
#include <vector>

namespace check {
struct Case {
  const char* name;
  std::function<void()> f;
};
inline std::vector<Case>& cases() {
  static std::vector<Case> c;
  return c;
}
inline int passed = 0, failed = 0;
struct Reg {
  Reg(const char* n, std::function<void()> f) { cases().push_back({n, std::move(f)}); }
};
inline void truth(bool ok, const char* what, const char* file, int line) {
  if (ok) ++passed;
  else {
    ++failed;
    std::printf("  FAIL %s:%d %s\n", file, line, what);
  }
}
inline void near(double got, double want, double tol, const char* what, const char* file, int line) {
  if (std::fabs(got - want) <= tol) ++passed;
  else {
    ++failed;
    std::printf("  FAIL %s:%d %s = %.12g, expected %.12g (tol %.1e, off by %.2e)\n", file, line, what, got, want, tol, got - want);
  }
}
inline int run(int argc, char** argv) {
  for (auto& c : cases()) {
    if (argc > 1 && !std::strstr(c.name, argv[1])) continue;
    int f0 = failed, p0 = passed;
    auto t0 = std::chrono::steady_clock::now();
    try {
      c.f();
    } catch (const std::exception& e) {
      ++failed;
      std::printf("  FAIL unexpected exception: %s\n", e.what());
    }
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%s %-46s %4d checks %7.2f s\n", failed == f0 ? "ok  " : "FAIL", c.name, passed - p0 + failed - f0, s);
    std::fflush(stdout);
  }
  std::printf("%d passed, %d failed\n", passed, failed);
  return failed ? 1 : 0;
}
}  // namespace check

#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
#define TEST(name)                                                   \
  static void CAT(test_fn_, __LINE__)();                             \
  static check::Reg CAT(reg_, __LINE__)(name, CAT(test_fn_, __LINE__)); \
  static void CAT(test_fn_, __LINE__)()
#define CHECK(x) check::truth((x), #x, __FILE__, __LINE__)
#define NEAR(a, b, tol) check::near((a), (b), (tol), #a, __FILE__, __LINE__)
#define THROWS(x)                                             \
  do {                                                        \
    bool thrown = false;                                      \
    try {                                                     \
      x;                                                      \
    } catch (const orb::Error&) {                             \
      thrown = true;                                          \
    }                                                         \
    check::truth(thrown, "throws: " #x, __FILE__, __LINE__);  \
  } while (0)
#define MAIN int main(int argc, char** argv) { return check::run(argc, argv); }

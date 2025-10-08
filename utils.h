#pragma once
#include <functional>
#include <chrono>
#include<string>
#include<string.h>
inline int ParseArg(int argc, char **argv, const char *target) {
  for (int i = 1; i < argc; ++i) {
    std::string src(argv[i]);
    size_t idx = src.find(target);
    if (idx != std::string::npos) {
      bool found = src.size() - idx == strlen(target);
      return found ? i : -1;
    }
  }
  return -1;
}

inline double bench_func(const std::function<void()> &func, size_t warm, size_t round) {
  for (size_t i = 0; i < warm; ++i) {
    func();
  }
  auto start = std::chrono::high_resolution_clock::now();
  for (size_t i = 0; i < round; ++i) {
    func();
  }
  auto end = std::chrono::high_resolution_clock::now();
  double ms = std::chrono::duration<double, std::milli>(end - start).count();
  double avg = ms / round;
  return avg;
}


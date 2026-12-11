// PC 上测试 infer() 生成，定位「介绍一下你自己」是否卡死。
// 编译（WSL/Linux）：
//   g++ -O2 -DHELIX_HOST_TEST -I. test_infer_host.cpp -o test_infer_host
#define HELIX_HOST_TEST
#include <stdio.h>
#include <string.h>
#include <time.h>
#include "helix_inference.h"

static double now_s() {
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static void run(const char* text) {
  HelixInference inf;
  if (!inf.begin()) { printf("begin fail\n"); return; }
  char out[128];
  double t0 = now_s();
  uint16_t n = inf.infer(text, out, sizeof(out));
  double dt = now_s() - t0;
  printf("IN  [%s]\nOUT [%s]\n     (%u bytes, %.3fs)\n\n", text, out, (unsigned)n, dt);
}

int main() {
  run("你好");
  run("你是谁");
  run("介绍一下你自己");
  run("介绍一下你自己");
  return 0;
}

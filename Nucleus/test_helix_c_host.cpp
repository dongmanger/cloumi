// Helix C 推理宿主测试程序（PC 上编译运行，用于 golden 验证）。
// 读 token 序列文件（空格分隔整数），逐 token 前向，输出每步 logits（二进制 float）。
//
// 编译（WSL/Linux）：
//   g++ -O2 -DHELIX_HOST_TEST -I. test_helix_c_host.cpp -o test_helix_host
// 运行：
//   ./test_helix_host <tokens.txt> <logits.bin>
#define HELIX_HOST_TEST
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include "helix_inference.h"

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s <tokens.txt> <logits.bin>\n", argv[0]);
    return 1;
  }

  // 读 token 序列
  FILE* f = fopen(argv[1], "r");
  if (!f) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }
  std::vector<uint32_t> tokens;
  int t;
  while (fscanf(f, "%d", &t) == 1) tokens.push_back((uint32_t)t);
  fclose(f);
  if (tokens.empty()) { fprintf(stderr, "empty token file\n"); return 1; }

  HelixInference inf;
  if (!inf.begin()) { fprintf(stderr, "begin() failed (out of memory)\n"); return 2; }

  FILE* out = fopen(argv[2], "wb");
  if (!out) { fprintf(stderr, "cannot open %s\n", argv[2]); return 1; }

  for (size_t i = 0; i < tokens.size(); i++) {
    inf.forwardToken(tokens[i]);
    const float* lg = inf.logits();
    fwrite(lg, sizeof(float), HELIX_VOCAB, out);
  }
  fclose(out);

  fprintf(stderr, "done: %zu tokens, memory=%u bytes\n", tokens.size(), inf.memoryUsed());
  return 0;
}

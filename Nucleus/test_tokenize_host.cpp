// 打印 tokenize 结果，检查字符是否在词表中。
#define HELIX_HOST_TEST
#include <stdio.h>
#include <string.h>
#include "helix_inference.h"

static void dump(const char* text) {
  uint32_t toks[64];
  uint16_t n = helix_tokenize_utf8(text, toks, 64);
  printf("[%s] -> %u tokens:", text, (unsigned)n);
  for (uint16_t i = 0; i < n; i++) printf(" %u", (unsigned)toks[i]);
  printf("\n");
}

int main() {
  dump("你好");
  dump("你是谁");
  dump("介绍一下你自己");
  dump("今天天气怎么样");
  dump("天空是什么颜色的");
  return 0;
}

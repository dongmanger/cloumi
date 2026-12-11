// Helix 端到端生成测试（PC）：读 prompt token 序列，自回归生成文本并解码输出。
//
// 编译（WSL/Linux，在 Nucleus 目录下）：
//   g++ -O2 -DHELIX_HOST_TEST -Inucleus test_helix_gen.cpp -o test_helix_gen
// 运行：
//   ./test_helix_gen <prompt_tokens.txt> [max_gen]
#define HELIX_HOST_TEST
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <string>
#include "helix_inference.h"

// 解码一个 token：输出 helix_vocab_bytes[off[i] .. off[i+1]-1] 的 UTF-8 字节
static std::string decodeToken(uint32_t tok) {
    uint32_t s = pgm_read_word(&helix_vocab_off[tok]);
    uint32_t e = pgm_read_word(&helix_vocab_off[tok + 1]);
    std::string out;
    for (uint32_t i = s; i < e; i++) {
        out.push_back((char)pgm_read_byte(&helix_vocab_bytes[i]));
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <prompt_tokens.txt> [max_gen]\n", argv[0]);
        return 1;
    }
    int max_gen = (argc >= 3) ? atoi(argv[2]) : 40;

    FILE* f = fopen(argv[1], "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }
    std::vector<uint32_t> prompt;
    int t;
    while (fscanf(f, "%d", &t) == 1) prompt.push_back((uint32_t)t);
    fclose(f);
    if (prompt.empty()) { fprintf(stderr, "empty prompt\n"); return 1; }

    HelixInference inf;
    if (!inf.begin()) { fprintf(stderr, "begin() failed (out of memory)\n"); return 2; }
    inf.setTopK(1);  // 贪心 argmax：只保留最高概率 token

    // 1) 编码 prompt（逐 token 前向，累计状态）
    for (size_t i = 0; i < prompt.size(); i++) {
        inf.forwardToken(prompt[i]);
    }

    // 2) 自回归生成（贪心 argmax，sampleToken 已屏蔽 PAD/UNK/SOS/EOS）
    std::string out;
    int n_gen = 0;
    for (int step = 0; step < max_gen; step++) {
        uint32_t tok = inf.sampleToken(0.6f);
        if (tok < 4) break;  // 保险：正常不会发生（<4 已被屏蔽）
        out += decodeToken(tok);
        n_gen++;
        inf.forwardToken(tok);
    }

    printf("%s\n", out.c_str());
    fprintf(stderr, "[生成] %d tokens, memory=%u bytes\n", n_gen, inf.memoryUsed());
    return 0;
}

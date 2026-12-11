#define HELIX_HOST_TEST
#include "helix_inference.h"
#include <stdio.h>

int main() {
    HelixInference hx;
    if (!hx.begin()) {
        printf("begin FAIL\n");
        return 1;
    }
    printf("memory used: %u bytes\n", (unsigned)hx.memoryUsed());

    // 词表双向验证
    {
        uint32_t tokens[8];
        uint16_t n = helix_tokenize_utf8("你好", tokens, 8);
        printf("tokenize \"你好\" -> %u tokens:", (unsigned)n);
        for (uint16_t i = 0; i < n; i++) printf(" %u", (unsigned)tokens[i]);
        printf("\n");
        char buf[16];
        for (uint16_t i = 0; i < n; i++) {
            uint8_t l;
            helix_token_to_utf8(tokens[i], buf, l);
            buf[l] = 0;
            printf("  tok %u -> \"%s\"\n", (unsigned)tokens[i], buf);
        }
    }

    const char *qs[] = {"你好", "你是谁", "再见"};
    for (int i = 0; i < 3; i++) {
        char out[256];
        uint16_t n = hx.infer(qs[i], out, sizeof(out));
        printf("Q: %s -> [%u] %s\n", qs[i], (unsigned)n, out);
    }
    return 0;
}

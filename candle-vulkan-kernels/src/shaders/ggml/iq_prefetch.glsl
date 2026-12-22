// Two eight-sample groups share scale and header reads. Fetch packed
// operands for the next cooperative K step before multiplying this one.
#include "iq_sign.glsl"
const uint WIDTH = BK / 16;
const uint CHUNKS = BM * WIDTH / BLOCK_SIZE;
uint codes[CHUNKS];
uint aux[CHUNKS];
float factor[CHUNKS];

void fetch_weights(uint ir, uint block) {
    [[unroll]] for (uint i = 0; i < CHUNKS; ++i) {
        uint e = i * BLOCK_SIZE + gl_LocalInvocationIndex;
        uint row = ir * BM + e / WIDTH;
        uint ib = row * (p.K / 256) + block / 256;
        uint u = (block / 16) % 16 + e % WIDTH;
        uint group = u / 2;
        uint side = u & 1;
        float d = float(data_a[ib].d);
#if defined(DATA_A_IQ3_S) || defined(DATA_A_IQ3_XXS) || defined(DATA_A_IQ2_XS)
        codes[i] = pack32(u16vec2(data_a_packed16[ib].qs[2*u], data_a_packed16[ib].qs[2*u+1]));
#elif defined(DATA_A_IQ2_XXS)
        codes[i] = data_a_packed16[ib].qs[4*group+side];
#else
        codes[i] = data_a_packed16[ib].qs[u];
#endif
#if defined(DATA_A_IQ3_S) || defined(DATA_A_IQ2_S)
        uint high = (data_a[ib].qh[group] >> (4 * side)) & 15;
#ifdef DATA_A_IQ3_S
        uint signs = data_a_packed16[ib].signs[u];
#else
        uint signs = data_a_packed16[ib].qs[16+u];
#endif
        aux[i] = signs | (high << 16);
#elif defined(DATA_A_IQ3_XXS) || defined(DATA_A_IQ2_XXS)
#ifdef DATA_A_IQ3_XXS
        uint pos = 32 + 2 * group;
#else
        uint pos = 4 * group + 2;
#endif
        uint word = pack32(u16vec2(data_a_packed16[ib].qs[pos], data_a_packed16[ib].qs[pos+1]));
        aux[i] = word >> (14 * side);
#endif
#ifdef DATA_A_IQ3_XXS
        factor[i] = d * 0.5 * (0.5 + (word >> 28));
#elif defined(DATA_A_IQ2_XXS)
        factor[i] = d * 0.25 * (0.5 + (word >> 28));
#elif defined(DATA_A_IQ3_S)
        uint scale = (data_a[ib].scales[group / 2] >> (4 * (group & 1))) & 15;
        factor[i] = d * (1 + 2 * scale);
#else
        uint scale = (data_a[ib].scales[group] >> (4 * side)) & 15;
        factor[i] = d * 0.25 * (0.5 + scale);
#endif
    }
}

void stage_weights(uint ir, uint block) {
    [[unroll]] for (uint i = 0; i < CHUNKS; ++i) {
        uint e = i * BLOCK_SIZE + gl_LocalInvocationIndex;
        uint r = e / WIDTH;
        [[unroll]] for (uint j = 0; j < 2; ++j) {
#if defined(DATA_A_IQ3_S) || defined(DATA_A_IQ2_S)
            uint signs = aux[i] >> (8*j);
            uint high = (aux[i] >> (16 + 2*j)) & 3;
#else
#ifdef DATA_A_IQ2_XS
            uint s = (codes[i] >> (9 + 16*j)) & 127;
#else
            uint s = (aux[i] >> (7*j)) & 127;
#endif
            uint signs = s | (uint(bitCount(s)) << 7);
#endif
#if defined(DATA_A_IQ3_S)
            uint qs = codes[i] >> (16*j);
            uvec2 grid = uvec2(iq3s_grid[(qs & 255) | ((high & 1) << 8)],
                               iq3s_grid[((qs >> 8) & 255) | ((high & 2) << 7)]);
#elif defined(DATA_A_IQ3_XXS)
            uint qs = codes[i] >> (16*j);
            uvec2 grid = uvec2(iq3xxs_grid[qs & 255], iq3xxs_grid[(qs >> 8) & 255]);
#elif defined(DATA_A_IQ2_S)
            uvec2 grid = iq2s_grid[((codes[i] >> (8*j)) & 255) | (high << 8)];
#elif defined(DATA_A_IQ2_XS)
            uvec2 grid = iq2xs_grid[(codes[i] >> (16*j)) & 511];
#else
            uvec2 grid = iq2xxs_grid[(codes[i] >> (8*j)) & 255];
#endif
            vec4 lo = signed_grid(grid.x, signs) * factor[i];
            vec4 hi = signed_grid(grid.y, signs >> 4) * factor[i];
            uint kp = (e % WIDTH) * 8 + j * 4;
            store_a(r, kp, lo.xy);
            store_a(r, kp+1, lo.zw);
            store_a(r, kp+2, hi.xy);
            store_a(r, kp+3, hi.zw);
        }
    }
}

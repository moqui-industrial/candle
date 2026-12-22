// Full cooperative Q4_K and Q5_K tiles. One header per row covers four 64-column
// steps. Keep the eight scale/min pairs in shared memory and prefetch the
// next step's packed bytes while the subgroup multiplies the current tile.
shared vec2 factors[8][BM];
const uint WORDS = BM * 8 / BLOCK_SIZE;
uint packed[WORDS];
#ifdef DATA_A_Q5_K
// The same lane consumes a word of high bits over all four K steps.
uint high[WORDS];
const uint BLOCK_WORDS = 11;
#else
const uint BLOCK_WORDS = 9;
#endif

void fetch_weights(uint ir, uint block) {
    for (uint i = 0; i < WORDS; ++i) {
        uint e = i * BLOCK_SIZE + gl_LocalInvocationIndex;
        uint row = ir * BM + e / 8;
        uint ib = (row * p.K + block) / 256;
#ifdef DATA_A_Q5_K
        if (block % 256 == 0) high[i] = data_a_packed32[ib].qh[e % 8];
#endif
        packed[i] = data_a_packed32[ib].qs[(block % 256) / 8 + e % 8];
    }
}

void stage_weights(uint ir, uint block) {
    if (block % 256 == 0) {
        for (uint r = gl_LocalInvocationIndex; r < BM; r += BLOCK_SIZE) {
            uint ib = ((ir * BM + r) * p.K + block) / 256;
            uvec4 words = header[ib * BLOCK_WORDS];
            vec2 dm = unpackHalf2x16(words.x) * vec2(1, -1);
            // In each byte the low six bits describe groups 0..3. Its top
            // two bits complete the corresponding nibble for groups 4..7.
            [[unroll]] for (uint i = 0; i < 4; ++i) {
                uvec2 sm = words.yz >> (8 * i);
                uint extra = words.w >> (8 * i);
                factors[i][r] = dm * vec2(sm & 63);
                factors[i + 4][r] = dm * vec2((uvec2(extra, extra >> 4) & 15) | ((sm >> 2) & 48));
            }
        }
        barrier();
    }
    for (uint i = 0; i < WORDS; ++i) {
        uint e = i * BLOCK_SIZE + gl_LocalInvocationIndex;
        uint r = e / 8;
        uint c = e % 8;
        [[unroll]] for (uint j = 0; j < 2; ++j) {
            vec2 fac = factors[(block % 256) / 32 + j][r];
            uint bits = (packed[i] >> (4 * j)) & 0x0f0f0f0f;
#ifdef DATA_A_Q5_K
            bits |= ((high[i] >> ((block % 256) / 32 + j)) & 0x01010101) << 4;
#endif
            vec4 codes = vec4(unpack8(bits));
            vec4 values = fma(vec4(fac.x), codes, vec4(fac.y));
            store_a(r, j * 16 + c * 2, values.xy);
            store_a(r, j * 16 + c * 2 + 1, values.zw);
        }
    }
}

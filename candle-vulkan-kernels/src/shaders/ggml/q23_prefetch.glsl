// Decode two packed words at once. Each lane stages eight consecutive
// samples. The complete tile lies within one 256-weight superblock per row.
const uint WIDTH = BK / 8;
const uint CHUNKS = BM * WIDTH / BLOCK_SIZE;
uvec2 codes[CHUNKS];
#ifdef DATA_A_Q3_K
float factor[CHUNKS];
#else
vec2 factor[CHUNKS];
#endif

void fetch_weights(uint ir, uint block) {
    [[unroll]] for (uint i = 0; i < CHUNKS; ++i) {
        uint e = i * BLOCK_SIZE + gl_LocalInvocationIndex;
        uint row = ir * BM + e / WIDTH;
        uint ib = row * (p.K / 256) + block / 256;
        uint u = (block / 8) % 32 + e % WIDTH;
        uint sc = u / 2;
        uint group = u / 4;
        uint pos = (u & 3) * 2;
        uint base = (group / 4) * 8 + pos;
        uint shift = (group & 3) * 2;
#ifdef DATA_A_Q3_K
        uint low = (data_a[ib].scales[sc % 8] >> (4 * (sc / 8))) & 15;
        uint high = (data_a[ib].scales[8 + sc % 4] >> (2 * (sc / 4))) & 3;
        factor[i] = float(data_a[ib].d) * float(int(low | (high << 4)) - 32);
        [[unroll]] for (uint j = 0; j < 2; ++j) {
            uint q = 2 * (base + j);
            uint h = 2 * (pos + j);
            uint qs = pack32(u16vec2(data_a_packed16[ib].qs[q], data_a_packed16[ib].qs[q+1]));
            uint hm = pack32(u16vec2(data_a_packed16[ib].hmask[h], data_a_packed16[ib].hmask[h+1]));
            // A clear hmask bit means subtract four in this byte.
            uint neg = (~hm >> group) & 0x01010101u;
            codes[i][j] = ((qs >> shift) & 0x03030303u) | (neg * 252u);
        }
#else
        uint scale = data_a[ib].scales[sc];
        factor[i] = vec2(data_a[ib].dm) * vec2(scale & 15, scale >> 4);
        uvec2 qs = uvec2(data_a_packed32[ib].qs[base], data_a_packed32[ib].qs[base+1]);
        codes[i] = (qs >> shift) & uvec2(0x03030303u);
#endif
    }
}

void stage_weights(uint ir, uint block) {
    [[unroll]] for (uint i = 0; i < CHUNKS; ++i) {
        uint e = i * BLOCK_SIZE + gl_LocalInvocationIndex;
        [[unroll]] for (uint j = 0; j < 2; ++j) {
#ifdef DATA_A_Q3_K
            vec4 v = factor[i] * vec4(unpack8(int32_t(codes[i][j])));
#else
            vec4 v = factor[i].x * vec4(unpack8(codes[i][j])) - factor[i].y;
#endif
            uint kp = (e % WIDTH) * 4 + j * 2;
            store_a(e / WIDTH, kp, v.xy);
            store_a(e / WIDTH, kp+1, v.zw);
        }
    }
}

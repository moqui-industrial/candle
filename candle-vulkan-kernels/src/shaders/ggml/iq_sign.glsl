// All four magnitudes are 1..127. Spread the low four signs into byte
// positions, then apply two's complement in each byte. No carry can escape.
vec4 signed_grid(uint grid, uint signs) {
    uint bits = ((signs & 15u) * 0x204081u) & 0x01010101u;
    return vec4(unpack8(int32_t((grid ^ (bits * 255u)) + bits)));
}

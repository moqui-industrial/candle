//! GGUF MXFP4, as in ggml's dequantize_row_mxfp4 and ggml_vec_dot_mxfp4_q8_0.
//! Each block has one E8M0 exponent and 32 E2M1 values. Decode the 16 low
//! nibbles before the 16 high ones. The dot product uses integer levels twice
//! their value and halves the scale, keeping the mapped weights packed.
//! GGUF writers must supply valid E8M0 codes (0xff is reserved). Like the
//! other mapped codecs this reads blocks lazily, without a validation pass.
use super::k_quants::{BlockQ8_0, GgmlType, QK8_0};
use super::GgmlDType;

#[cfg(target_arch = "x86_64")]
pub(super) mod expert;

pub const QK_MXFP4: usize = 32;
const _: () = assert!(QK_MXFP4 == QK8_0);

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockMXFP4 {
    pub(crate) e: u8,
    pub(crate) qs: [u8; QK_MXFP4 / 2],
}
const _: () = assert!(std::mem::size_of::<BlockMXFP4>() == 17);

const LEVELS: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

// ggml_e8m0_to_fp32_half: 2^(e-128), including the two subnormal scales.
const SCALES: [f32; 256] = {
    let mut table = [0.; 256];
    table[0] = f32::from_bits(0x0020_0000);
    table[1] = f32::from_bits(0x0040_0000);
    let mut e = 2;
    while e < table.len() {
        table[e] = f32::from_bits(((e - 1) as u32) << 23);
        e += 1;
    }
    table
};

impl GgmlType for BlockMXFP4 {
    const DTYPE: GgmlDType = GgmlDType::MXFP4;
    const BLCK_SIZE: usize = QK_MXFP4;
    type VecDotType = BlockQ8_0;

    fn to_float(xs: &[Self], ys: &mut [f32]) {
        debug_assert_eq!(ys.len(), xs.len() * QK_MXFP4);
        for (x, y) in xs.iter().zip(ys.as_chunks_mut::<QK_MXFP4>().0) {
            let scale = SCALES[x.e as usize];
            for (i, &q) in x.qs.iter().enumerate() {
                y[i] = scale * LEVELS[(q & 15) as usize] as f32;
                y[i + 16] = scale * LEVELS[(q >> 4) as usize] as f32;
            }
        }
    }

    fn from_float(_: &[f32], _: &mut [Self]) {
        panic!("MXFP4 has no quantizer: its blocks come from a file")
    }

    fn vec_dot(n: usize, xs: &[Self], ys: &[BlockQ8_0]) -> f32 {
        debug_assert!(n.is_multiple_of(QK_MXFP4));
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            // SAFETY: all target features of dot_avx2 are available on this CPU.
            return unsafe { dot_avx2(&xs[..n / QK_MXFP4], &ys[..n / QK_MXFP4]) };
        }
        Self::vec_dot_unopt(n, xs, ys)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[BlockQ8_0]) -> f32 {
        debug_assert!(n.is_multiple_of(QK_MXFP4));
        let mut sum = 0.;
        for (x, y) in xs.iter().zip(ys).take(n / QK_MXFP4) {
            let mut dot = 0i32;
            for (i, &q) in x.qs.iter().enumerate() {
                dot += LEVELS[(q & 15) as usize] as i32 * y.qs[i] as i32;
                dot += LEVELS[(q >> 4) as usize] as i32 * y.qs[i + 16] as i32;
            }
            sum += SCALES[x.e as usize] * y.d.to_f32() * dot as f32;
        }
        sum
    }
}

// Two independent accumulators, following ggml-cpu's AVX2 reduction order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
fn dot_avx2(xs: &[BlockMXFP4], ys: &[BlockQ8_0]) -> f32 {
    use super::avx::{bytes_from_nibbles_32, hsum_float_8, mul_sum_i8_pairs_float};
    use std::arch::x86_64::*;

    // SAFETY: LEVELS contains exactly 16 bytes. No alignment is required.
    let levels = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(LEVELS.as_ptr().cast()) });
    let (pairs, tail) = xs.as_chunks::<2>();
    let (inputs, rest) = ys.as_chunks::<2>();
    let mut acc = [_mm256_setzero_ps(); 2];
    for (weights, activations) in pairs.iter().zip(inputs) {
        for i in 0..2 {
            let x = &weights[i];
            let y = &activations[i];
            // SAFETY: x.qs has 16 bytes and y.qs has 32. Both loads are unaligned.
            let (codes, q8) = unsafe {
                (
                    bytes_from_nibbles_32(x.qs.as_ptr()),
                    _mm256_loadu_si256(y.qs.as_ptr().cast()),
                )
            };
            let q4 = _mm256_shuffle_epi8(levels, codes);
            // Put the activation's sign on the small level, even for an input of -128.
            let dots = mul_sum_i8_pairs_float(q8, q4);
            let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(y.d.to_bits() as i32)));
            let scale = _mm256_set1_ps(SCALES[x.e as usize] * d);
            acc[i] = _mm256_fmadd_ps(scale, dots, acc[i]);
        }
    }
    let sum = hsum_float_8(_mm256_add_ps(acc[0], acc[1]));
    if tail.is_empty() {
        sum
    } else {
        sum + BlockMXFP4::vec_dot_unopt(QK_MXFP4, tail, rest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    #[test]
    fn mxfp4_nibble_order_and_scale() {
        let x = BlockMXFP4 {
            e: 127,
            qs: std::array::from_fn(|i| (i | ((15 - i) << 4)) as u8),
        };
        let mut decoded = [0.; 32];
        BlockMXFP4::to_float(&[x], &mut decoded);
        let levels = [
            0., 0.5, 1., 1.5, 2., 3., 4., 6., 0., -0.5, -1., -1.5, -2., -3., -4., -6.,
        ];
        assert_eq!(decoded[..16], levels);
        for (i, &v) in levels.iter().enumerate() {
            assert_eq!(decoded[31 - i], v);
        }
        assert_eq!(SCALES[0].to_bits(), 0x0020_0000);
        assert_eq!(SCALES[1].to_bits(), 0x0040_0000);
        assert_eq!(SCALES[2], f32::MIN_POSITIVE);
        assert_eq!(SCALES[254], 2f32.powi(126));
    }

    #[test]
    fn mxfp4_dot_matches_decoded_weights() {
        // Odd and even block counts, including both NemoChonk expert widths.
        // The integer sums and powers of two here are exact in f32.
        for count in [1, 2, 3, 24, 128] {
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            for i in 0..count {
                xs.push(BlockMXFP4 {
                    e: 124 + (i % 4) as u8,
                    qs: std::array::from_fn(|j| (i * 31 + j * 17 + 193) as u8),
                });
                ys.push(BlockQ8_0 {
                    d: f16::from_f32(if i % 3 == 0 { 0.25 } else { 0.5 }),
                    qs: std::array::from_fn(|j| ((i * 7 + j * 29) % 63) as i8 - 31),
                });
            }
            ys[0].qs[16] = -128;
            let n = count * 32;
            let mut w = vec![0.; n];
            let mut a = vec![0.; n];
            BlockMXFP4::to_float(&xs, &mut w);
            BlockQ8_0::to_float(&ys, &mut a);
            let dot: f32 = w.iter().zip(a).map(|(x, y)| x * y).sum();
            assert_eq!(BlockMXFP4::vec_dot_unopt(n, &xs, &ys), dot);
            assert_eq!(BlockMXFP4::vec_dot(n, &xs, &ys), dot);
        }
    }

    /// Each expert gets a different group size. Exercise all six tile widths,
    /// a second tile, the partial last row slice, and both activation layouts.
    #[test]
    fn mxfp4_grouped_rows_match_pairwise_dots_bit_for_bit() -> crate::Result<()> {
        use crate::quantized::{Blocks, QuantizedType};
        let (experts, n, topk) = (7usize, 33usize, 2usize);
        let mut ids = [0u32; 28];
        // Expert frequencies 7, 6, 5, 4, 3, 2, 1, spread across different slots.
        let mut next = 0;
        for e in 0..experts {
            for _ in e..experts {
                ids[next] = e as u32;
                next = (next + 5) % ids.len();
            }
        }
        let mut seed = 17u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for kb in [3, 24, 128] {
            let k = kb * 32;
            let w = Blocks::Owned(
                (0..experts * n * kb)
                    .map(|_| BlockMXFP4 {
                        e: 106 + (random() % 21) as u8,
                        qs: std::array::from_fn(|_| random() as u8),
                    })
                    .collect(),
            );
            for slots in [1, topk] {
                let x: Vec<_> = (0..ids.len() / topk * slots * k)
                    .map(|_| random() as i32 as f32 / 2147483648.)
                    .collect();
                let mut dst = vec![0.; ids.len() * n];
                w.indexed_matmul_t((experts, n, k), &x, slots, &ids, topk, &mut dst)?;
                let mut q = vec![BlockQ8_0::zeros(); kb];
                for (pair, &e) in ids.iter().enumerate() {
                    let start = (pair / (topk / slots)) * k;
                    BlockQ8_0::from_float(&x[start..start + k], &mut q);
                    for row in 0..n {
                        let start = (e as usize * n + row) * kb;
                        let dot = BlockMXFP4::vec_dot(k, &w.as_slice()[start..start + kb], &q);
                        assert_eq!(dot.to_bits(), dst[pair * n + row].to_bits());
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn mxfp4_routed_rows_from_gguf_blocks() -> crate::Result<()> {
        use crate::{quantized::ggml_file::qtensor_from_ggml, Device, Tensor};
        let dtype = GgmlDType::from_u32(39)?;
        assert_eq!(dtype, GgmlDType::MXFP4);
        assert!(dtype.is_read_only());
        let mut bytes = Vec::new();
        for code in [0x22, 0xcc, 0x55, 0xee] {
            bytes.push(127);
            bytes.extend([code; 16]);
        }
        let cpu = &Device::Cpu;
        let weight = qtensor_from_ggml(dtype, &bytes, vec![2, 2, 32], cpu)?;
        let ids = Tensor::new(&[[1u32, 0]], cpu)?;
        let shared = Tensor::new(&[[[127f32; 32]]], cpu)?;
        let separate = Tensor::new(&[[[127f32; 32], [-127f32; 32]]], cpu)?;
        let run = |x| {
            weight
                .indexed_moe_forward(x, &ids)?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        let scale = 32. * 127.;
        assert_eq!(run(&shared)?, [3. * scale, -4. * scale, scale, -2. * scale]);
        assert_eq!(
            run(&separate)?,
            [3. * scale, -4. * scale, -scale, 2. * scale]
        );
        Ok(())
    }
}

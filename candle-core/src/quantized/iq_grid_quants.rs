//! ggml's grid quantizations below 4 bits: `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S` and `IQ1_M`, read from GGUF
//! files (no quantizer: one searches the grids with an importance matrix, which is llama.cpp's work).
//!
//! A super-block is 256 values. Each 4 or 8 of them are a row of a codebook (`iq_grid_tables`), with a sign each, and
//! each 16 or 32 have an odd multiple of the super-block's scale. So one form serves them all: [`Grid::rows`] gives a
//! block's values as integers, their signs, a multiplier for each 16, and the scale they all take. The products and the order
//! of ggml's reference C (`dequantize_row_iq*`, `ggml_vec_dot_iq*_q8_K_generic`) differ from it only by exact steps.
use super::iq_grid_tables::*;
use super::k_quants::{BlockQ8K, GgmlType, QK_K};
use super::GgmlDType;
use half::f16;

/// Values that share a multiplier.
const GROUP: usize = 16;

/// A codebook unpacked to bytes: `W` values a row, `BITS` a code into `levels`.
const fn unpack<const N: usize, const W: usize, const BITS: usize, const L: usize>(
    packed: &[u16; N],
    levels: &[i8; L],
) -> [[i8; W]; N] {
    let mut out = [[0i8; W]; N];
    let mut row = 0;
    while row < N {
        let mut j = 0;
        while j < W {
            out[row][j] = levels[((packed[row] >> (BITS * j)) as usize) & ((1 << BITS) - 1)];
            j += 1;
        }
        row += 1;
    }
    out
}

const LEVELS_2: [i8; 3] = [8, 25, 43];
static GRID_2XXS: [[i8; 8]; 256] = unpack::<256, 8, 2, 3>(&IQ2XXS_GRID, &LEVELS_2);
static GRID_2XS: [[i8; 8]; 512] = unpack::<512, 8, 2, 3>(&IQ2XS_GRID, &LEVELS_2);
static GRID_2S: [[i8; 8]; 1024] = unpack::<1024, 8, 2, 3>(&IQ2S_GRID, &LEVELS_2);
static GRID_3XXS: [[i8; 4]; 256] =
    unpack::<256, 4, 3, 8>(&IQ3XXS_GRID, &[4, 12, 20, 28, 36, 44, 52, 62]);
static GRID_3S: [[i8; 4]; 512] = unpack::<512, 4, 3, 8>(&IQ3S_GRID, &[1, 3, 5, 7, 9, 11, 13, 15]);
/// In eighths, as the type's shift is an eighth.
static GRID_1: [[i8; 8]; 2048] = unpack::<2048, 8, 2, 3>(&IQ1S_GRID, &[-8, 0, 8]);

/// For each byte of sign bits (the first value's the lowest), -1 or 1 a value.
static SIGNS: [[i8; 8]; 256] = {
    let mut out = [[1i8; 8]; 256];
    let mut bits = 0;
    while bits < 256 {
        let mut j = 0;
        while j < 8 {
            if bits >> j & 1 == 1 {
                out[bits][j] = -1;
            }
            j += 1;
        }
        bits += 1;
    }
    out
};

/// The 8 signs of 7 stored bits: the eighth makes the number of negatives even (ggml's `ksigns_iq2xs`).
#[inline(always)]
fn even_signs(bits: usize) -> usize {
    let bits = bits & 127;
    bits | ((bits.count_ones() as usize & 1) << 7)
}

/// A block's values, their signs and their multipliers.
pub(super) struct GridRows {
    pub(super) values: [i8; QK_K],
    /// A bit a value, set where it is to be negated.
    pub(super) signs: [u8; QK_K / 8],
    /// Odd, 1 to 31, one for each [`GROUP`] values.
    pub(super) scales: [u8; QK_K / GROUP],
}

impl GridRows {
    pub(super) const ZERO: Self = Self {
        values: [0; QK_K],
        signs: [0; QK_K / 8],
        scales: [0; QK_K / GROUP],
    };

    /// Writes 8 values at `8 * i`: a row of 8 and its signs.
    #[inline(always)]
    fn put8(&mut self, i: usize, row: &[i8; 8], signs: usize) {
        self.values[8 * i..8 * i + 8].copy_from_slice(row);
        self.signs[i] = signs as u8;
    }

    /// Writes 8 values at `8 * i`: two rows of 4 and their signs.
    #[inline(always)]
    fn put4x2(&mut self, i: usize, a: &[i8; 4], b: &[i8; 4], signs: usize) {
        self.values[8 * i..8 * i + 4].copy_from_slice(a);
        self.values[8 * i + 4..8 * i + 8].copy_from_slice(b);
        self.signs[i] = signs as u8;
    }
}

/// A grid quantization's super-block.
trait Grid: Sized + Clone + Send + Sync {
    const KIND: GgmlDType;
    /// Reads the block into `out` and returns its scale: value `i` is `scale * out.scales[i / 16] * out.values[i]`,
    /// negated where its sign bit is set.
    fn rows(&self, out: &mut GridRows) -> f32;

    /// [`Self::rows`] with the signs in the values.
    #[inline(always)]
    fn expand(&self, out: &mut GridRows) -> f32 {
        let d = self.rows(out);
        for (values, &signs) in out.values.as_chunks_mut::<8>().0.iter_mut().zip(&out.signs) {
            for (v, s) in values.iter_mut().zip(&SIGNS[signs as usize]) {
                *v *= s;
            }
        }
        d
    }

    /// The dot product of whole blocks by the CPU's vector instructions, where this CPU has them for the type.
    fn vec_dot_simd(xs: &[Self], ys: &[BlockQ8K]) -> Option<f32> {
        #[cfg(target_arch = "aarch64")]
        {
            let ys = &ys[..xs.len()];
            // SAFETY: a grid type, and a block of it for each of the activations'.
            Some(unsafe { super::moe_rows::vec_dot(Self::KIND, xs.as_ptr() as *const u8, ys) })
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = (xs, ys);
            None
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[path = "iq_grid_avx2.rs"]
mod avx2;

/// [`Grid::vec_dot_simd`] by an AVX2 kernel of [`avx2`], on an x86-64 CPU that has AVX2 and FMA.
macro_rules! avx2_dot {
    ($kernel:ident) => {
        #[cfg(target_arch = "x86_64")]
        fn vec_dot_simd(xs: &[Self], ys: &[BlockQ8K]) -> Option<f32> {
            // SAFETY: the CPU has the instructions the kernel is compiled for.
            avx2::available().then(|| unsafe { avx2::$kernel(xs, ys) })
        }
    };
}

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIQ3s {
    d: f16,
    qs: [u8; QK_K / 4],
    qh: [u8; QK_K / 32],
    signs: [u8; QK_K / 8],
    scales: [u8; QK_K / 64],
}
const _: () = assert!(std::mem::size_of::<BlockIQ3s>() == 110);

impl Grid for BlockIQ3s {
    avx2_dot!(iq3s);

    const KIND: GgmlDType = GgmlDType::IQ3S;

    fn rows(&self, out: &mut GridRows) -> f32 {
        for i in 0..QK_K / 8 {
            let ib = i / 4;
            let high = (self.qh[ib] as usize) >> (2 * (i % 4));
            let a = self.qs[2 * i] as usize | (high & 1) << 8;
            let b = self.qs[2 * i + 1] as usize | (high >> 1 & 1) << 8;
            out.put4x2(i, &GRID_3S[a], &GRID_3S[b], self.signs[i] as usize);
        }
        for (g, scale) in out.scales.iter_mut().enumerate() {
            *scale = 2 * (self.scales[g / 4] >> (4 * (g / 2 % 2)) & 0xf) + 1;
        }
        self.d.to_f32()
    }
}

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIQ3xxs {
    d: f16,
    qs: [u8; QK_K / 4],
    /// For each 32 values, a little-endian u32: four times 7 bits of signs, then 4 of scale.
    scales_signs: [u8; QK_K / 8],
}
const _: () = assert!(std::mem::size_of::<BlockIQ3xxs>() == 98);

impl Grid for BlockIQ3xxs {
    avx2_dot!(iq3xxs);

    const KIND: GgmlDType = GgmlDType::IQ3XXS;

    fn rows(&self, out: &mut GridRows) -> f32 {
        for (ib, aux) in self.scales_signs.as_chunks::<4>().0.iter().enumerate() {
            let aux = u32::from_le_bytes(*aux);
            for l in 0..4 {
                let q = 8 * ib + 2 * l;
                out.put4x2(
                    4 * ib + l,
                    &GRID_3XXS[self.qs[q] as usize],
                    &GRID_3XXS[self.qs[q + 1] as usize],
                    even_signs((aux >> (7 * l)) as usize),
                );
            }
            let scale = 2 * (aux >> 28) as u8 + 1;
            out.scales[2 * ib] = scale;
            out.scales[2 * ib + 1] = scale;
        }
        self.d.to_f32() * 0.25
    }
}

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIQ2s {
    d: f16,
    qs: [u8; QK_K / 8],
    signs: [u8; QK_K / 8],
    qh: [u8; QK_K / 32],
    scales: [u8; QK_K / 32],
}
const _: () = assert!(std::mem::size_of::<BlockIQ2s>() == 82);

impl Grid for BlockIQ2s {
    avx2_dot!(iq2s);

    const KIND: GgmlDType = GgmlDType::IQ2S;

    fn rows(&self, out: &mut GridRows) -> f32 {
        for i in 0..QK_K / 8 {
            let high = (self.qh[i / 4] as usize) >> (2 * (i % 4)) & 3;
            let row = &GRID_2S[self.qs[i] as usize | high << 8];
            out.put8(i, row, self.signs[i] as usize);
        }
        for (g, scale) in out.scales.iter_mut().enumerate() {
            *scale = 2 * (self.scales[g / 2] >> (4 * (g % 2)) & 0xf) + 1;
        }
        self.d.to_f32() * 0.125
    }
}

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIQ2xs {
    d: f16,
    /// For each 8 values: 9 bits of grid row, then 7 of signs.
    qs: [u16; QK_K / 8],
    scales: [u8; QK_K / 32],
}
const _: () = assert!(std::mem::size_of::<BlockIQ2xs>() == 74);

impl Grid for BlockIQ2xs {
    avx2_dot!(iq2xs);

    const KIND: GgmlDType = GgmlDType::IQ2XS;

    fn rows(&self, out: &mut GridRows) -> f32 {
        for (i, &q) in self.qs.iter().enumerate() {
            let q = u16::from_le(q) as usize;
            out.put8(i, &GRID_2XS[q & 511], even_signs(q >> 9));
        }
        for (g, scale) in out.scales.iter_mut().enumerate() {
            *scale = 2 * (self.scales[g / 2] >> (4 * (g % 2)) & 0xf) + 1;
        }
        self.d.to_f32() * 0.125
    }
}

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIQ2xxs {
    d: f16,
    /// For each 32 values: four grid rows of a byte, then a little-endian u32 of four times 7 bits of signs and 4 of
    /// scale.
    qs: [[u8; 8]; QK_K / 32],
}
const _: () = assert!(std::mem::size_of::<BlockIQ2xxs>() == 66);

impl Grid for BlockIQ2xxs {
    avx2_dot!(iq2xxs);

    const KIND: GgmlDType = GgmlDType::IQ2XXS;

    fn rows(&self, out: &mut GridRows) -> f32 {
        for (ib, q) in self.qs.iter().enumerate() {
            let aux = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
            for l in 0..4 {
                let signs = even_signs((aux >> (7 * l)) as usize);
                out.put8(4 * ib + l, &GRID_2XXS[q[l] as usize], signs);
            }
            let scale = 2 * (aux >> 28) as u8 + 1;
            out.scales[2 * ib] = scale;
            out.scales[2 * ib + 1] = scale;
        }
        self.d.to_f32() * 0.125
    }
}

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIQ1m {
    qs: [u8; QK_K / 8],
    /// For each 8 values: 3 high bits of the grid row, then whether they shift down rather than up.
    qh: [u8; QK_K / 16],
    /// For each 64 values, four multipliers of 3 bits and 4 bits of the block's scale.
    scales: [u16; QK_K / 64],
}
const _: () = assert!(std::mem::size_of::<BlockIQ1m>() == 56);

impl Grid for BlockIQ1m {
    const KIND: GgmlDType = GgmlDType::IQ1M;

    fn rows(&self, out: &mut GridRows) -> f32 {
        out.signs.fill(0);
        let mut d = 0u16;
        for (i, &s) in self.scales.iter().enumerate() {
            let s = u16::from_le(s);
            d |= (s >> 12) << (4 * i);
            for k in 0..4 {
                out.scales[4 * i + k] = 2 * (s >> (3 * k) & 7) as u8 + 1;
            }
        }
        for (i, &q) in self.qs.iter().enumerate() {
            let high = (self.qh[i / 2] as usize) >> (4 * (i % 2));
            let shift = if high & 8 == 0 { 1 } else { -1 };
            let row = &GRID_1[q as usize | (high & 7) << 8];
            for (y, v) in out.values[8 * i..8 * i + 8].iter_mut().zip(row) {
                *y = v + shift;
            }
        }
        f16::from_bits(d).to_f32() * 0.125
    }
}

/// Whether `dtype` is one of these types.
pub(super) fn is_grid(dtype: GgmlDType) -> bool {
    matches!(
        dtype,
        GgmlDType::IQ3S
            | GgmlDType::IQ3XXS
            | GgmlDType::IQ2S
            | GgmlDType::IQ2XS
            | GgmlDType::IQ2XXS
            | GgmlDType::IQ1M
            | GgmlDType::IQ1S
    )
}

/// [`Grid::rows`] of block `b` of the row at `row`, blocks of `dtype`.
///
/// # Safety
/// `dtype` [`is_grid`], and `row` points to more than `b` readable blocks of it.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
pub(super) unsafe fn read(dtype: GgmlDType, row: *const u8, b: usize, out: &mut GridRows) -> f32 {
    match dtype {
        GgmlDType::IQ3S => (*(row as *const BlockIQ3s).add(b)).rows(out),
        GgmlDType::IQ3XXS => (*(row as *const BlockIQ3xxs).add(b)).rows(out),
        GgmlDType::IQ2S => (*(row as *const BlockIQ2s).add(b)).rows(out),
        GgmlDType::IQ2XS => (*(row as *const BlockIQ2xs).add(b)).rows(out),
        GgmlDType::IQ2XXS => (*(row as *const BlockIQ2xxs).add(b)).rows(out),
        GgmlDType::IQ1M => (*(row as *const BlockIQ1m).add(b)).rows(out),
        GgmlDType::IQ1S => (*(row as *const BlockIQ1s).add(b)).rows(out),
        _ => unreachable!("is_grid() gates dtypes"),
    }
}

impl<T: Grid> GgmlType for T {
    const DTYPE: GgmlDType = T::KIND;
    const BLCK_SIZE: usize = QK_K;
    type VecDotType = BlockQ8K;

    fn to_float(xs: &[Self], ys: &mut [f32]) {
        debug_assert_eq!(ys.len(), xs.len() * QK_K, "{:?}: size mismatch", T::KIND);
        let mut e = GridRows::ZERO;
        for (x, ys) in xs.iter().zip(ys.as_chunks_mut::<QK_K>().0) {
            let d = x.expand(&mut e);
            for ((ys, values), &scale) in ys
                .as_chunks_mut::<GROUP>()
                .0
                .iter_mut()
                .zip(e.values.as_chunks::<GROUP>().0)
                .zip(&e.scales)
            {
                let d = d * scale as f32;
                for (y, &v) in ys.iter_mut().zip(values) {
                    *y = d * v as f32;
                }
            }
        }
    }

    /// Not called: [`GgmlDType::is_read_only`] types are refused before.
    fn from_float(_xs: &[f32], _ys: &mut [Self]) {
        panic!(
            "{:?} has no quantizer: its blocks come from a file",
            T::KIND
        )
    }

    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        let blocks = n / QK_K;
        T::vec_dot_simd(&xs[..blocks], &ys[..blocks])
            .unwrap_or_else(|| Self::vec_dot_unopt(n, xs, ys))
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(
            n.is_multiple_of(QK_K),
            "{:?}: {n} is not divisible by {QK_K}",
            T::KIND
        );
        let mut e = GridRows::ZERO;
        let mut sumf = 0f32;
        for (x, y) in xs.iter().zip(ys).take(n / QK_K) {
            let d = x.expand(&mut e) * y.d;
            let mut sum = 0i32;
            for ((values, q8), &scale) in e
                .values
                .as_chunks::<GROUP>()
                .0
                .iter()
                .zip(y.qs.as_chunks::<GROUP>().0)
                .zip(&e.scales)
            {
                let dot: i32 = values
                    .iter()
                    .zip(q8)
                    .map(|(&v, &q)| v as i32 * q as i32)
                    .sum();
                sum += scale as i32 * dot;
            }
            sumf += d * sum as f32;
        }
        sumf
    }
}

/// IQ1_S has one odd multiplier and one shift direction for each group of 32.
/// The four three-bit high indices share the low 12 bits of that group's word.
#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIQ1s {
    d: f16,
    qs: [u8; QK_K / 8],
    qh: [u16; QK_K / 32],
}
const _: () = assert!(std::mem::size_of::<BlockIQ1s>() == 50);

#[cfg(any(feature = "cuda", feature = "metal", test))]
impl BlockIQ1s {
    // IQ1_M stores the same grid, with a multiplier per 16 and a shift per 8.
    pub(super) fn to_iq1m(&self) -> BlockIQ1m {
        let mut block = BlockIQ1m {
            qs: self.qs,
            qh: [0; 16],
            scales: [0; 4],
        };
        for (i, &h) in self.qh.iter().enumerate() {
            let h = u16::from_le(h);
            let multiplier = (h >> 12) & 7;
            block.scales[i / 2] |= (multiplier | (multiplier << 3)) << (6 * (i % 2));
            for j in 0..4 {
                let nibble = ((h >> (3 * j)) & 7) | ((h >> 12) & 8);
                block.qh[i * 2 + j / 2] |= (nibble as u8) << (4 * (j % 2));
            }
        }
        for (i, scale) in block.scales.iter_mut().enumerate() {
            *scale = (*scale | ((self.d.to_bits() >> (4 * i)) << 12)).to_le();
        }
        block
    }
}

impl Grid for BlockIQ1s {
    const KIND: GgmlDType = GgmlDType::IQ1S;

    fn rows(&self, out: &mut GridRows) -> f32 {
        out.signs.fill(0);
        for (i, &h) in self.qh.iter().enumerate() {
            let h = u16::from_le(h);
            out.scales[2 * i..2 * i + 2].fill(2 * ((h >> 12) & 7) as u8 + 1);
            let shift = if h & 0x8000 == 0 { 1 } else { -1 };
            for j in 0..4 {
                let index = self.qs[4 * i + j] as usize | (((h as usize >> (3 * j)) & 7) << 8);
                let at = 32 * i + 8 * j;
                for (v, q) in out.values[at..at + 8].iter_mut().zip(&GRID_1[index]) {
                    *v = q + shift;
                }
            }
        }
        self.d.to_f32() * 0.125
    }
}

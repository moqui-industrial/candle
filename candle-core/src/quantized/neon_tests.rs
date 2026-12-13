//! The NEON forms of the SDOT and SMMLA kernels (`HW = false`), which run on any arm64 CPU,
//! against the instructions' definitions and the scalar `vec_dot_unopt`, and, where the CPU
//! has the instructions, the `HW = true` forms against the NEON ones bit for bit.

use super::*;
use crate::quantized::k_quants::{BlockQ5_0, GgmlType};
use crate::quantized::repack::{
    pack_to_q4_0x4, pack_to_q4kx8, pack_to_q5kx8, pack_to_q6kx8, pack_to_q8_0x4,
};

const K: usize = 2 * QK_K;

fn values(seed: u64, len: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..len)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = ((s >> 33) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0;
            // sub-blocks of different ranges, so their scales and mins differ
            r * (0.25 + ((i / 32) % 5) as f32 * 0.4)
        })
        .collect()
}

fn quantize<T: GgmlType>(xs: &[f32]) -> Vec<T> {
    let mut ys = vec![T::zeros(); xs.len() / T::BLCK_SIZE];
    T::from_float(xs, &mut ys);
    ys
}

/// `rows` rows of `K` values quantized, row after row.
fn weights<T: GgmlType>(seed: u64, rows: usize) -> Vec<T> {
    quantize(&values(seed, rows * K))
}

fn row<T>(blocks: &[T], r: usize, per_row: usize) -> &[T] {
    &blocks[r * per_row..(r + 1) * per_row]
}

fn assert_close(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let tol = 1e-3 * (1.0 + w.abs());
        assert!((g - w).abs() <= tol, "{what}[{i}]: {g} vs {w}");
    }
}

fn assert_same_bits(what: &str, hw: &[f32], neon: &[f32]) {
    let hw: Vec<u32> = hw.iter().map(|x| x.to_bits()).collect();
    let neon: Vec<u32> = neon.iter().map(|x| x.to_bits()).collect();
    assert_eq!(hw, neon, "{what}: instruction and NEON forms differ");
}

/// The Q8_0 rows of an interleaved 4-row block run: `d[r]`, and element e of row r at
/// `(e / IL) * IL * 4 + r * IL + e % IL`.
fn q8_0x4_rows(x4: &[BlockQ8_0x4], il: usize) -> Vec<Vec<BlockQ8_0>> {
    (0..4)
        .map(|r| {
            x4.iter()
                .map(|p| {
                    let mut b = BlockQ8_0::zeros();
                    b.d = p.d[r];
                    for e in 0..QK8_0 {
                        b.qs[e] = p.qs[(e / il) * il * 4 + r * il + e % il];
                    }
                    b
                })
                .collect()
        })
        .collect()
}

/// The Q8_K rows of an interleaved 4-row block run, as `q8_0x4_rows`, with their sums.
fn q8k_x4_rows(x4: &[BlockQ8Kx4], il: usize) -> Vec<Vec<BlockQ8K>> {
    (0..4)
        .map(|r| {
            x4.iter()
                .map(|p| {
                    let mut b = BlockQ8K::zeros();
                    b.d = p.d[r];
                    for e in 0..QK_K {
                        b.qs[e] = p.qs[(e / il) * il * 4 + r * il + e % il];
                    }
                    for (i, sum) in b.bsums.iter_mut().enumerate() {
                        *sum = b.qs[i * 16..(i + 1) * 16].iter().map(|&q| q as i16).sum();
                    }
                    b
                })
                .collect()
        })
        .collect()
}

#[test]
fn sdot_and_smmla_neon_forms_are_exact() {
    let mut cases: Vec<([i8; 16], [i8; 16])> =
        vec![([-128; 16], [-128; 16]), ([127; 16], [-128; 16])];
    let v = values(1, 64 * 32);
    for c in v.as_chunks::<32>().0 {
        let a = std::array::from_fn(|i| (c[i] * 100.0) as i8);
        let b = std::array::from_fn(|i| (c[16 + i] * 100.0) as i8);
        cases.push((a, b));
    }
    let acc0 = [7i32, -3, 1 << 20, -(1 << 20)];
    for (a, b) in cases {
        let want_dot: [i32; 4] = std::array::from_fn(|l| {
            acc0[l]
                + (0..4)
                    .map(|j| a[4 * l + j] as i32 * b[4 * l + j] as i32)
                    .sum::<i32>()
        });
        // SMMLA: a and b as 2x8 matrices, lanes [a0.b0, a0.b1, a1.b0, a1.b1]
        let want_mm: [i32; 4] = std::array::from_fn(|l| {
            let (i, j) = (l / 2, l % 2);
            acc0[l]
                + (0..8)
                    .map(|e| a[8 * i + e] as i32 * b[8 * j + e] as i32)
                    .sum::<i32>()
        });
        let mut got = [0i32; 4];
        unsafe {
            let (va, vb, vacc) = (
                vld1q_s8(a.as_ptr()),
                vld1q_s8(b.as_ptr()),
                vld1q_s32(acc0.as_ptr()),
            );
            vst1q_s32(got.as_mut_ptr(), sdot_neon(vacc, va, vb));
            assert_eq!(got, want_dot, "sdot_neon {a:?} {b:?}");
            vst1q_s32(got.as_mut_ptr(), smmla_neon(vacc, va, vb));
            assert_eq!(got, want_mm, "smmla_neon {a:?} {b:?}");
            if has_dotprod() {
                vst1q_s32(got.as_mut_ptr(), sdot_hw(vacc, va, vb));
                assert_eq!(got, want_dot, "sdot {a:?} {b:?}");
            }
            if has_i8mm() {
                vst1q_s32(got.as_mut_ptr(), smmla_hw(vacc, va, vb));
                assert_eq!(got, want_mm, "smmla {a:?} {b:?}");
            }
        }
    }
}

/// A plain kernel's NEON form against `vec_dot_unopt`, and its dispatching entry (the SDOT
/// form on a CPU with DotProd) against the NEON form.
fn check_plain<T: GgmlType>(
    what: &str,
    neon: unsafe fn(&[T], &[T::VecDotType]) -> f32,
    entry: fn(&[T], &[T::VecDotType]) -> f32,
) {
    for seed in 0..3 {
        let xs = weights::<T>(10 + seed, 1);
        let ys: Vec<T::VecDotType> = quantize(&values(20 + seed, K));
        let want = T::vec_dot_unopt(K, &xs, &ys);
        let got = unsafe { neon(&xs, &ys) };
        assert_close(what, &[got], &[want]);
        if has_dotprod() {
            assert_same_bits(what, &[entry(&xs, &ys)], &[got]);
        }
    }
}

#[test]
fn plain_kernels_neon_forms() {
    check_plain::<BlockQ4_0>(
        "q4_0",
        |x, y| unsafe { vec_dot_q4_0_q8_0_kernel::<false>(K, x, y) },
        |x, y| vec_dot_q4_0_q8_0(K, x, y),
    );
    check_plain::<BlockQ5_0>(
        "q5_0",
        |x, y| unsafe { vec_dot_q5_0_q8_0_kernel::<false>(K, x, y) },
        |x, y| vec_dot_q5_0_q8_0(K, x, y),
    );
    check_plain::<BlockQ8_0>(
        "q8_0",
        |x, y| unsafe { vec_dot_q8_0_q8_0_kernel::<false>(K, x, y) },
        |x, y| vec_dot_q8_0_q8_0(K, x, y),
    );
    check_plain::<BlockQ2K>(
        "q2k",
        |x, y| unsafe { vec_dot_q2k_q8k_kernel::<false>(K, x, y) },
        |x, y| vec_dot_q2k_q8k(K, x, y),
    );
    check_plain::<BlockQ3K>(
        "q3k",
        |x, y| unsafe { vec_dot_q3k_q8k_kernel::<false>(K, x, y) },
        |x, y| vec_dot_q3k_q8k(K, x, y),
    );
    check_plain::<BlockQ4K>(
        "q4k",
        |x, y| unsafe { vec_dot_q4k_q8k_kernel::<false>(K, x, y) },
        |x, y| vec_dot_q4k_q8k(K, x, y),
    );
    check_plain::<BlockQ5K>(
        "q5k",
        |x, y| unsafe { vec_dot_q5k_q8k_kernel::<false>(K, x, y) },
        |x, y| vec_dot_q5k_q8k(K, x, y),
    );
    check_plain::<BlockQ6K>(
        "q6k",
        |x, y| unsafe { vec_dot_q6k_q8k_kernel::<false>(K, x, y) },
        |x, y| vec_dot_q6k_q8k(K, x, y),
    );
    check_plain::<BlockQ8K>(
        "q8k",
        |x, y| unsafe { vec_dot_q8k_q8k_kernel::<false>(K, x, y) },
        |x, y| vec_dot_q8k_q8k(K, x, y),
    );
}

type Rows4<'a, T> = (&'a [T], &'a [T], &'a [T], &'a [T]);
type Plain4<T> =
    for<'a, 'b> unsafe fn(Rows4<'a, T>, &'b [<T as GgmlType>::VecDotType]) -> (f32, f32, f32, f32);
type Plain4Entry<T> =
    for<'a, 'b> fn(Rows4<'a, T>, &'b [<T as GgmlType>::VecDotType]) -> (f32, f32, f32, f32);

/// A 4-row plain kernel, as `check_plain`.
fn check_plain4<T: GgmlType>(what: &str, neon: Plain4<T>, entry: Plain4Entry<T>) {
    let per_row = K / T::BLCK_SIZE;
    let xs = weights::<T>(30, 4);
    let ys: Vec<T::VecDotType> = quantize(&values(31, K));
    let rows = (
        row(&xs, 0, per_row),
        row(&xs, 1, per_row),
        row(&xs, 2, per_row),
        row(&xs, 3, per_row),
    );
    let want: Vec<f32> = (0..4)
        .map(|r| T::vec_dot_unopt(K, row(&xs, r, per_row), &ys))
        .collect();
    let (a, b, c, d) = unsafe { neon(rows, &ys) };
    assert_close(what, &[a, b, c, d], &want);
    if has_dotprod() {
        let (e, f, g, h) = entry(rows, &ys);
        assert_same_bits(what, &[e, f, g, h], &[a, b, c, d]);
    }
}

// Q5_0 with an odd number of blocks, and n shorter than the slices
#[test]
fn q5_0_honours_n() {
    let xs = weights::<BlockQ5_0>(70, 1);
    let ys: Vec<BlockQ8_0> = quantize(&values(71, K));
    for blocks in [1usize, 3, 7] {
        let n = blocks * QK8_0;
        let want = BlockQ5_0::vec_dot_unopt(n, &xs[..blocks], &ys[..blocks]);
        let got = unsafe { vec_dot_q5_0_q8_0_kernel::<false>(n, &xs, &ys) };
        assert_close("q5_0 n", &[got], &[want]);
        if has_dotprod() {
            assert_same_bits("q5_0 n", &[vec_dot_q5_0_q8_0(n, &xs, &ys)], &[got]);
        }
    }
}

#[test]
fn plain_4_row_kernels_neon_forms() {
    check_plain4::<BlockQ8_0>(
        "4 q8_0",
        |(a, b, c, d), y| unsafe { vec_dot_4_q8_0_q8_0_kernel::<false>(K, a, b, c, d, y) },
        |(a, b, c, d), y| vec_dot_4_q8_0_q8_0(K, a, b, c, d, y),
    );
    check_plain4::<BlockQ4K>(
        "4 q4k",
        |(a, b, c, d), y| unsafe { vec_dot_4_q4k_q8k_kernel::<false>(K, a, b, c, d, y) },
        |(a, b, c, d), y| vec_dot_4_q4k_q8k(K, a, b, c, d, y),
    );
    check_plain4::<BlockQ6K>(
        "4 q6k",
        |(a, b, c, d), y| unsafe { vec_dot_4_q6k_q8k_kernel::<false>(K, a, b, c, d, y) },
        |(a, b, c, d), y| vec_dot_4_q6k_q8k(K, a, b, c, d, y),
    );
}

type Gemv<T, P, const W: usize> =
    for<'a, 'b> unsafe fn(usize, &'a [P], &'b [<T as GgmlType>::VecDotType]) -> [f32; W];

/// A packed gemv (one row against a group of `W` packed columns): the NEON form against
/// `vec_dot_unopt` of each column, and the instruction form, where the CPU has `hw_ok`,
/// against the NEON one.
fn check_gemv<T: GgmlType, P, const W: usize>(
    what: &str,
    pack: impl Fn(&[T], usize) -> Vec<P>,
    neon: Gemv<T, P, W>,
    hw: Gemv<T, P, W>,
    hw_ok: bool,
) {
    let per_row = K / T::BLCK_SIZE;
    let xs = weights::<T>(40, W);
    let ys: Vec<T::VecDotType> = quantize(&values(41, K));
    let packed = pack(&xs, W);
    let want: Vec<f32> = (0..W)
        .map(|c| T::vec_dot_unopt(K, row(&xs, c, per_row), &ys))
        .collect();
    let got = unsafe { neon(K, &packed, &ys) };
    assert_close(what, &got, &want);
    if hw_ok {
        assert_same_bits(what, &unsafe { hw(K, &packed, &ys) }, &got);
    }
}

#[test]
fn packed_gemv_neon_forms() {
    let (dot, mm) = (has_dotprod(), has_i8mm());
    check_gemv::<BlockQ4_0, _, 4>(
        "q4_0x4 4x4",
        |b, n| pack_to_q4_0x4(b, n, 4),
        vec_dot_4_q4_0x4_q8_0_4x4_kernel::<false>,
        vec_dot_4_q4_0x4_q8_0_4x4,
        dot,
    );
    check_gemv::<BlockQ4_0, _, 4>(
        "q4_0x4 4x8",
        |b, n| pack_to_q4_0x4(b, n, 8),
        vec_dot_4_q4_0x4_q8_0_4x8_kernel::<false>,
        vec_dot_4_q4_0x4_q8_0_4x8,
        dot,
    );
    check_gemv::<BlockQ8_0, _, 4>(
        "q8_0x4 4x4",
        |b, n| pack_to_q8_0x4(b, n, 4),
        vec_dot_4_q8_0x4_q8_0_4x4_kernel::<false>,
        vec_dot_4_q8_0x4_q8_0_4x4,
        dot,
    );
    check_gemv::<BlockQ8_0, _, 4>(
        "q8_0x4 4x8",
        |b, n| pack_to_q8_0x4(b, n, 8),
        vec_dot_4_q8_0x4_q8_0_4x8_kernel::<false>,
        vec_dot_4_q8_0x4_q8_0_4x8,
        dot,
    );
    check_gemv::<BlockQ4K, _, 8>(
        "q4kx8",
        pack_to_q4kx8,
        vec_dot_8_q4k_q8k_kernel::<false>,
        |n, x, y| unsafe { vec_dot_8_q4k_q8k(n, x, y) },
        dot,
    );
    check_gemv::<BlockQ5K, _, 8>(
        "q5kx8 8x4",
        |b, n| pack_to_q5kx8(b, n, 4),
        vec_dot_8_q5kx8_q8k_8x4_kernel::<false>,
        vec_dot_8_q5kx8_q8k_8x4,
        dot,
    );
    check_gemv::<BlockQ5K, _, 8>(
        "q5kx8 8x8",
        |b, n| pack_to_q5kx8(b, n, 8),
        vec_dot_8_q5kx8_q8k_8x8_kernel::<false>,
        vec_dot_8_q5kx8_q8k_8x8,
        mm,
    );
    check_gemv::<BlockQ6K, _, 8>(
        "q6kx8 8x4",
        |b, n| pack_to_q6kx8(b, n, 4),
        vec_dot_8_q6kx8_q8k_8x4_kernel::<false>,
        vec_dot_8_q6kx8_q8k_8x4,
        dot,
    );
    check_gemv::<BlockQ6K, _, 8>(
        "q6kx8 8x8",
        |b, n| pack_to_q6kx8(b, n, 8),
        vec_dot_8_q6kx8_q8k_8x8_kernel::<false>,
        vec_dot_8_q6kx8_q8k_8x8,
        mm,
    );
}

type Tile<L, R> = unsafe fn(*mut f32, usize, usize, usize, &[L], &[R], usize);

/// A packed 4-row tile against a group of `w` packed columns, as `check_gemv`. `lhs` is the
/// tile's four rows as the kernel reads them, `lhs_rows` the same rows one by one.
#[allow(clippy::too_many_arguments)]
fn check_tile<T: GgmlType, L, R>(
    what: &str,
    w: usize,
    xs: &[T],
    rhs: &[R],
    lhs: &[L],
    lhs_rows: &[Vec<T::VecDotType>],
    neon: Tile<L, R>,
    hw: Tile<L, R>,
    hw_ok: bool,
) {
    let per_row = K / T::BLCK_SIZE;
    let kb = rhs.len();
    let want: Vec<f32> = (0..4)
        .flat_map(|r| (0..w).map(move |c| (r, c)))
        .map(|(r, c)| T::vec_dot_unopt(K, row(xs, c, per_row), &lhs_rows[r]))
        .collect();
    let mut got = vec![0f32; 4 * w];
    unsafe { neon(got.as_mut_ptr(), w, 0, 0, lhs, rhs, kb) };
    assert_close(what, &got, &want);
    if hw_ok {
        let mut got_hw = vec![0f32; 4 * w];
        unsafe { hw(got_hw.as_mut_ptr(), w, 0, 0, lhs, rhs, kb) };
        assert_same_bits(what, &got_hw, &got);
    }
}

#[test]
fn packed_tiles_neon_forms() {
    let (dot, mm) = (has_dotprod(), has_i8mm());
    let lhs = values(50, 4 * K);
    for il in [4, 8] {
        let (x4, rows) = {
            let mut x4 = vec![
                BlockQ8_0x4 {
                    d: [f16::ZERO; 4],
                    qs: [0; QK8_0 * 4]
                };
                K / QK8_0
            ];
            if il == 4 {
                quantize_q8_0x4_interleaved::<4>(&lhs, K, 0, &mut x4);
            } else {
                quantize_q8_0x4_interleaved::<8>(&lhs, K, 0, &mut x4);
            }
            let rows = q8_0x4_rows(&x4, il);
            (x4, rows)
        };
        let q4_0 = weights::<BlockQ4_0>(51, 4);
        let q8_0 = weights::<BlockQ8_0>(52, 4);
        let (q4_0x4, q8_0x4) = (pack_to_q4_0x4(&q4_0, 4, il), pack_to_q8_0x4(&q8_0, 4, il));
        if il == 4 {
            check_tile(
                "q4_0x4 tile",
                4,
                &q4_0,
                &q4_0x4,
                &x4,
                &rows,
                store_q4_0x4_4x4_kernel::<false>,
                store_q4_0x4_4x4,
                dot,
            );
            check_tile(
                "q8_0x4 tile",
                4,
                &q8_0,
                &q8_0x4,
                &x4,
                &rows,
                store_q8_0x4_4x4_kernel::<false>,
                store_q8_0x4_4x4,
                dot,
            );
        } else {
            check_tile(
                "q4_0x4 i8mm tile",
                4,
                &q4_0,
                &q4_0x4,
                &x4,
                &rows,
                store_q4_0x4_4x4_i8mm_kernel::<false>,
                store_q4_0x4_4x4_i8mm,
                mm,
            );
            check_tile(
                "q8_0x4 i8mm tile",
                4,
                &q8_0,
                &q8_0x4,
                &x4,
                &rows,
                store_q8_0x4_4x4_i8mm_kernel::<false>,
                store_q8_0x4_4x4_i8mm,
                mm,
            );
        }

        let mut k4 = vec![
            BlockQ8Kx4 {
                d: [0.; 4],
                qs: [0; QK_K * 4],
                bsums: [0; QK_K / 4]
            };
            K / QK_K
        ];
        if il == 4 {
            quantize_q8k_x4_interleaved::<4>(&lhs, K, 0, &mut k4);
        } else {
            quantize_q8k_x4_interleaved::<8>(&lhs, K, 0, &mut k4);
        }
        let rows = q8k_x4_rows(&k4, il);
        let q5k = weights::<BlockQ5K>(53, 8);
        let q6k = weights::<BlockQ6K>(54, 8);
        let (q5kx8, q6kx8) = (pack_to_q5kx8(&q5k, 8, il), pack_to_q6kx8(&q6k, 8, il));
        if il == 4 {
            check_tile(
                "q5kx8 tile",
                8,
                &q5k,
                &q5kx8,
                &k4,
                &rows,
                store_q5kx8_4x8_kernel::<false>,
                store_q5kx8_4x8,
                dot,
            );
            check_tile(
                "q6kx8 tile",
                8,
                &q6k,
                &q6kx8,
                &k4,
                &rows,
                store_q6kx8_4x8_kernel::<false>,
                store_q6kx8_4x8,
                dot,
            );
        } else {
            check_tile(
                "q5kx8 i8mm tile",
                8,
                &q5k,
                &q5kx8,
                &k4,
                &rows,
                store_q5kx8_4x8_i8mm_kernel::<false>,
                store_q5kx8_4x8_i8mm,
                mm,
            );
            check_tile(
                "q6kx8 i8mm tile",
                8,
                &q6k,
                &q6kx8,
                &k4,
                &rows,
                store_q6kx8_4x8_i8mm_kernel::<false>,
                store_q6kx8_4x8_i8mm,
                mm,
            );
            let q4k = weights::<BlockQ4K>(55, 8);
            check_tile(
                "q4kx8 i8mm tile",
                8,
                &q4k,
                &pack_to_q4kx8(&q4k, 8),
                &k4,
                &rows,
                store_q4kx8_4x8_i8mm_kernel::<false>,
                store_q4kx8_4x8_i8mm,
                mm,
            );
        }
    }

    // the DotProd Q4_K tile reads four plain Q8_K rows
    let q4k = weights::<BlockQ4K>(56, 8);
    let rows: Vec<Vec<BlockQ8K>> = (0..4).map(|r| quantize(&lhs[r * K..(r + 1) * K])).collect();
    let flat: Vec<BlockQ8K> = rows.iter().flatten().cloned().collect();
    check_tile(
        "q4kx8 tile",
        8,
        &q4k,
        &pack_to_q4kx8(&q4k, 8),
        &flat,
        &rows,
        store_q4kx8_4x8_kernel::<false>,
        store_q4kx8_4x8,
        dot,
    );
}

// The DotProd Q4_K tile at a row and column inside a larger output (12 x 24, the tile at
// (4, 8), sentinels on every side): it writes its 4x8 block there, with the output's row
// stride, and nothing else.
#[test]
fn q4kx8_tile_writes_its_block_only() {
    let (n, row0, col0) = (24, 4, 8);
    let q4k = weights::<BlockQ4K>(60, 8);
    let packed = pack_to_q4kx8(&q4k, 8);
    let lhs = values(61, 4 * K);
    let rows: Vec<Vec<BlockQ8K>> = (0..4).map(|r| quantize(&lhs[r * K..(r + 1) * K])).collect();
    let flat: Vec<BlockQ8K> = rows.iter().flatten().cloned().collect();
    let per_row = K / QK_K;
    let mut forms = vec![false];
    if has_dotprod() {
        forms.push(true);
    }
    let mut outs = Vec::new();
    for hw in forms {
        let mut dst = vec![f32::NAN; 12 * n];
        unsafe {
            let f: Tile<BlockQ8K, BlockQ4Kx8> = if hw {
                store_q4kx8_4x8
            } else {
                store_q4kx8_4x8_kernel::<false>
            };
            f(dst.as_mut_ptr(), n, row0, col0, &flat, &packed, per_row);
        }
        for (i, &v) in dst.iter().enumerate() {
            let (r, c) = (i / n, i % n);
            if (row0..row0 + 4).contains(&r) && (col0..col0 + 8).contains(&c) {
                let want =
                    BlockQ4K::vec_dot_unopt(K, row(&q4k, c - col0, per_row), &rows[r - row0]);
                assert_close("q4kx8 tile at (4, 8)", &[v], &[want]);
            } else {
                assert!(
                    v.is_nan(),
                    "q4kx8 tile wrote outside its block at ({r}, {c})"
                );
            }
        }
        outs.push(dst);
    }
    if let [neon, hw] = &outs[..] {
        let bits = |d: &[f32]| d.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(hw),
            bits(neon),
            "q4kx8 tile: instruction and NEON forms differ"
        );
    }
}

// matmul_q4k_x8's driver in its NEON form: the gemv (m = 1), rows as gemvs (m = 3), and tiles
// with a gemv tail (m = 9) over two groups of columns (n = 16).
#[test]
fn q4kx8_matmul_driver_neon_form() {
    use crate::quantized::k_quants::matmul_q4k_x8_on;
    let n = 16;
    let per_row = K / QK_K;
    let q4k = weights::<BlockQ4K>(62, n);
    let packed = pack_to_q4kx8(&q4k, n);
    for m in [1usize, 3, 9] {
        let lhs = values(63 + m as u64, m * K);
        let want: Vec<f32> = (0..m)
            .flat_map(|r| {
                let y: Vec<BlockQ8K> = quantize(&lhs[r * K..(r + 1) * K]);
                (0..n)
                    .map(|c| BlockQ4K::vec_dot_unopt(K, row(&q4k, c, per_row), &y))
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut got = vec![f32::NAN; m * n];
        unsafe { matmul_q4k_x8_on::<false>((m, K, n), &lhs, &packed, &mut got).unwrap() };
        assert_close(&format!("q4kx8 matmul m={m}"), &got, &want);
        if has_dotprod() {
            let mut got_hw = vec![f32::NAN; m * n];
            unsafe { matmul_q4k_x8_on::<true>((m, K, n), &lhs, &packed, &mut got_hw).unwrap() };
            assert_same_bits(&format!("q4kx8 matmul m={m}"), &got_hw, &got);
        }
    }
}

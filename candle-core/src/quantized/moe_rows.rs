//! A mixture of experts' prompt on the CPU, expert by expert: an expert's rows are read and unpacked once for all the
//! tokens that chose it, where the vec-dot kernels unpack a row again for each token. The kernels are the CPU's own:
//! `moe_x86` (AVX-512 VNNI; the K-quants and the i-quants) and `moe_neon` (arm64; the i-quants).

use super::k_quants::{BlockQ8K, QK_K};
use super::GgmlDType;

#[cfg(target_arch = "aarch64")]
#[path = "moe_neon.rs"]
mod arch;
#[cfg(target_arch = "x86_64")]
#[path = "moe_x86.rs"]
mod arch;

pub(crate) use arch::supported;
#[cfg(target_arch = "aarch64")]
pub(crate) use arch::vec_dot;
use arch::{dots, layout, prepare_one, unpack, Act, Unpacked};

/// An expert's rows a task of the pool takes, for all the (token, choice) pairs that chose the expert.
const ROWS_PER_TASK: usize = 32;

/// The mixture-of-experts products of each of `mats` for one input, expert by expert: each matrix is `(experts, n, k)`
/// blocks of `dtype` at a pointer, with its output `(batch, topk, n)`; `lhs` is `(batch, x_rows, k)` with `x_rows` 1
/// or `topk`, `ids` `(batch, topk)` (each below `experts`). The input is quantized and laid out once for all the
/// matrices, whose tasks share one pass of the pool.
///
/// # Safety
/// `supported(dtype)`; `k` is whole superblocks; each pointer is `experts * n * k / 256` readable blocks of `dtype`;
/// each output is `batch * topk * n` long and `lhs` `batch * x_rows * k`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn indexed(
    dtype: GgmlDType,
    mats: &mut [(*const u8, &mut [f32])],
    (n_experts, n, k): (usize, usize, usize),
    lhs: &[f32],
    x_rows: usize,
    ids: &[u32],
    topk: usize,
) {
    use rayon::prelude::*;
    let kb = k / QK_K;
    let prepared = prepare_rows(dtype, lhs, k);
    let pairs = pairs_by_expert(ids, n_experts);
    let x_of = |pair: usize| if x_rows == 1 { pair / topk } else { pair };
    let row_bytes = kb * dtype.type_size();
    let slices = n.div_ceil(ROWS_PER_TASK);
    let tasks: Vec<(usize, usize, usize)> = (0..mats.len())
        .flat_map(|m| {
            let pairs = &pairs;
            (0..n_experts)
                .filter(move |&e| !pairs[e].is_empty())
                .flat_map(move |e| (0..slices).map(move |s| (m, e, s)))
        })
        .collect();
    let mats: Vec<(usize, usize)> = mats
        .iter_mut()
        .map(|(w, out)| (*w as usize, out.as_mut_ptr() as usize))
        .collect();
    tasks.par_iter().for_each_init(
        || (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
        |(acts, ptrs, unpacked, dots), &(m, expert, slice)| {
            let (w, out) = mats[m];
            let rows = slice * ROWS_PER_TASK..((slice + 1) * ROWS_PER_TASK).min(n);
            acts.clear();
            acts.extend(pairs[expert].iter().map(|&pair| {
                let x = x_of(pair as usize);
                &prepared[x * kb..(x + 1) * kb]
            }));
            ptrs.clear();
            ptrs.extend(
                rows.clone()
                    .map(|row| (w + (expert * n + row) * row_bytes) as *const u8),
            );
            dots.clear();
            dots.resize(ptrs.len() * acts.len(), 0f32);
            rows_dots(dtype, ptrs, kb, acts, unpacked, dots);
            for (row, dots) in rows.zip(dots.chunks_exact(acts.len())) {
                for (&pair, &v) in pairs[expert].iter().zip(dots) {
                    // SAFETY: each (pair, row) of an output belongs to one task alone: the pair's expert and the
                    // row's slice; the index is within the output, `batch * topk * n` long.
                    *(out as *mut f32).add(pair as usize * n + row) = v;
                }
            }
        },
    );
}

/// Rows of activations quantized to Q8_K and laid out for `dtype`'s rows, a row per task of the pool.
fn prepare_rows(dtype: GgmlDType, lhs: &[f32], k: usize) -> Vec<Act> {
    use super::k_quants::GgmlType;
    use rayon::prelude::*;
    let kb = k / QK_K;
    let lay = layout(dtype);
    let mut prepared = vec![Act::ZERO; lhs.len() / k * kb];
    prepared
        .par_chunks_mut(kb)
        .zip(lhs.par_chunks(k))
        .for_each_init(Vec::new, |q, (a, x)| {
            q.resize(kb, BlockQ8K::zeros());
            BlockQ8K::from_float(x, q);
            for (a, q) in a.iter_mut().zip(q.iter()) {
                prepare_one(lay, q, a);
            }
        });
    prepared
}

/// The (token, choice) pairs that chose each expert.
fn pairs_by_expert(ids: &[u32], n_experts: usize) -> Vec<Vec<u32>> {
    let mut pairs: Vec<Vec<u32>> = vec![Vec::new(); n_experts];
    for (pair, &e) in ids.iter().enumerate() {
        pairs[e as usize].push(pair as u32);
    }
    pairs
}

/// The rows of a matrix of `dtype` the kernels read: `kb` blocks each, from `w`.
#[derive(Clone, Copy)]
pub(crate) struct Weights {
    pub(crate) w: *const u8,
    pub(crate) dtype: GgmlDType,
}

// SAFETY: the weights are read only, by the pool's tasks while the caller holds them.
unsafe impl Send for Weights {}
unsafe impl Sync for Weights {}

impl Weights {
    fn rows(
        &self,
        first: usize,
        rows: std::ops::Range<usize>,
        kb: usize,
        out: &mut Vec<*const u8>,
    ) {
        let row_bytes = kb * self.dtype.type_size();
        out.clear();
        out.extend(rows.map(|r| (self.w as usize + (first + r) * row_bytes) as *const u8));
    }
}

/// Rows of the output a task of the down projection takes, for every expert.
const DOWN_ROWS_PER_TASK: usize = 16;

/// A whole SwiGLU mixture of experts for a prompt (see `QTensor::moe_swiglu_cpu`): for `x` `(batch, k)` and its
/// choices `ids` and `weights` `(batch, topk)`, `out` `(batch, n)` gets `sum_j weights * down(silu(gate x) * up x)`.
/// Gate and up run in the same tasks, an expert's slice of rows each, writing the SwiGLU of their products; the down
/// projection's tasks each take a slice of the output's rows for every expert and add the weighted products into
/// `out` directly, so no buffer of every (token, choice)'s output is written and summed.
///
/// # Safety
/// The dtypes `supported`; `k` and `width` whole superblocks; `gate` and `up` point to
/// `(experts, width, k)` blocks, `down` to `(experts, n, width)`; `ids` below `experts`; the slices sized as above.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn moe_swiglu(
    [gate, up, down]: [Weights; 3],
    (n_experts, width, n, k): (usize, usize, usize, usize),
    x: &[f32],
    ids: &[u32],
    weights: &[f32],
    topk: usize,
    out: &mut [f32],
) {
    use rayon::prelude::*;
    let (kb, kbw) = (k / QK_K, width / QK_K);
    let pairs = pairs_by_expert(ids, n_experts);
    let prepared = prepare_rows(gate.dtype, x, k);
    // Up's own, where its type reads the activations another way than gate's.
    let prepared_up =
        (layout(up.dtype) != layout(gate.dtype)).then(|| prepare_rows(up.dtype, x, k));
    // Gate and up, an expert's slice of rows a task, into h `(pairs, width)`.
    let mut h = vec![0f32; ids.len() * width];
    let h_at = h.as_mut_ptr() as usize;
    let slices = width.div_ceil(ROWS_PER_TASK);
    let tasks: Vec<(usize, usize)> = (0..n_experts)
        .filter(|&e| !pairs[e].is_empty())
        .flat_map(|e| (0..slices).map(move |s| (e, s)))
        .collect();
    tasks.par_iter().for_each_init(
        || (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()),
        |(acts, ptrs, unpacked, g, u), &(expert, slice)| {
            let rows = slice * ROWS_PER_TASK..((slice + 1) * ROWS_PER_TASK).min(width);
            acts.clear();
            acts.extend(pairs[expert].iter().map(|&pair| {
                let t = pair as usize / topk;
                &prepared[t * kb..(t + 1) * kb]
            }));
            let len = rows.len() * acts.len();
            g.clear();
            g.resize(len, 0f32);
            u.clear();
            u.resize(len, 0f32);
            gate.rows(expert * width, rows.clone(), kb, ptrs);
            rows_dots(gate.dtype, ptrs, kb, acts, unpacked, g);
            up.rows(expert * width, rows.clone(), kb, ptrs);
            if let Some(prepared) = &prepared_up {
                acts.clear();
                acts.extend(pairs[expert].iter().map(|&pair| {
                    let t = pair as usize / topk;
                    &prepared[t * kb..(t + 1) * kb]
                }));
            }
            rows_dots(up.dtype, ptrs, kb, acts, unpacked, u);
            for (i, row) in rows.enumerate() {
                for (j, &pair) in pairs[expert].iter().enumerate() {
                    let (g, u) = (g[i * acts.len() + j], u[i * acts.len() + j]);
                    // SAFETY: each (pair, row) of h belongs to this task alone (the pair's expert, the row's
                    // slice), and is within h.
                    *(h_at as *mut f32).add(pair as usize * width + row) =
                        g / (1.0 + (-g).exp()) * u;
                }
            }
        },
    );
    let prepared = prepare_rows(down.dtype, &h, width);
    drop(h);
    // Each expert's (token, weight) for its pairs, once rather than in the products' loop.
    let tokens: Vec<Vec<(usize, f32)>> = pairs
        .iter()
        .map(|p| {
            p.iter()
                .map(|&pair| (pair as usize / topk, weights[pair as usize]))
                .collect()
        })
        .collect();
    // Down, a slice of the output's rows a task for every expert, weighted into `out`.
    let out_at = out.as_mut_ptr() as usize;
    (0..n.div_ceil(DOWN_ROWS_PER_TASK))
        .into_par_iter()
        .for_each_init(
            || (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            |(acts, ptrs, unpacked, dots), slice| {
                let rows = slice * DOWN_ROWS_PER_TASK..((slice + 1) * DOWN_ROWS_PER_TASK).min(n);
                for (expert, pairs) in pairs.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
                    acts.clear();
                    acts.extend(pairs.iter().map(|&pair| {
                        let p = pair as usize;
                        &prepared[p * kbw..(p + 1) * kbw]
                    }));
                    dots.clear();
                    dots.resize(rows.len() * acts.len(), 0f32);
                    down.rows(expert * n, rows.clone(), kbw, ptrs);
                    rows_dots(down.dtype, ptrs, kbw, acts, unpacked, dots);
                    let np = acts.len();
                    for (j, &(token, w)) in tokens[expert].iter().enumerate() {
                        // SAFETY: the output's rows of this slice belong to this task alone, for every token;
                        // they are within `out`, `batch * n` long.
                        let o = std::slice::from_raw_parts_mut(
                            (out_at as *mut f32).add(token * n + rows.start),
                            rows.len(),
                        );
                        for (i, o) in o.iter_mut().enumerate() {
                            *o += w * dots[i * np + j];
                        }
                    }
                }
            },
        );
}

/// The tokens a sweep over the rows takes: their activations stay in L1 while the rows pass (8 rows of 2048 values,
/// prepared, are 24 KB).
const TOKENS_PER_SWEEP: usize = 8;

/// `out[r * acts.len() + i]` = row `r` (`kb` blocks of `dtype` at `rows[r]`) dotted with the activations `acts[i]`
/// (`kb` each, prepared for `dtype`). The rows are unpacked first, then swept a few tokens at a time.
///
/// # Safety
/// `supported(dtype)`, and each of `rows` points to `kb` readable blocks of `dtype`.
unsafe fn rows_dots(
    dtype: GgmlDType,
    rows: &[*const u8],
    kb: usize,
    acts: &[&[Act]],
    unpacked: &mut Vec<Unpacked>,
    out: &mut [f32],
) {
    unpacked.clear();
    unpacked.resize(rows.len() * kb, Unpacked::ZERO);
    for (row, u) in rows.iter().zip(unpacked.chunks_exact_mut(kb)) {
        for (b, u) in u.iter_mut().enumerate() {
            unpack(dtype, *row, b, u);
        }
    }
    let lay = layout(dtype);
    let tokens = acts.len();
    for (g, sweep) in acts.chunks(TOKENS_PER_SWEEP).enumerate() {
        let t0 = g * TOKENS_PER_SWEEP;
        for (r, u) in unpacked.chunks_exact(kb).enumerate() {
            let out = &mut out[r * tokens + t0..r * tokens + t0 + sweep.len()];
            let (fours, rest) = sweep.as_chunks::<4>();
            let (out4, out_rest) = out.as_chunks_mut::<4>();
            for (a, o) in fours.iter().zip(out4) {
                *o = dots::<4>(lay, u, *a);
            }
            for (a, o) in rest.iter().zip(out_rest) {
                *o = dots::<1>(lay, u, [a])[0];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantized::iq_grid_quants::*;
    use crate::quantized::iq_quants::BlockIQ4xs;
    use crate::quantized::k_quants::{BlockQ4K, GgmlType};

    fn activations(tokens: usize, k: usize) -> Vec<BlockQ8K> {
        let x: Vec<f32> = (0..tokens * k)
            .map(|i| ((i * 104729) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        let mut xq = vec![BlockQ8K::zeros(); tokens * k / QK_K];
        BlockQ8K::from_float(&x, &mut xq);
        xq
    }

    fn prepare(dtype: GgmlDType, xq: &[BlockQ8K]) -> Vec<Act> {
        let mut out = vec![Act::ZERO; xq.len()];
        for (a, x) in out.iter_mut().zip(xq) {
            prepare_one(layout(dtype), x, a);
        }
        out
    }

    /// `n` blocks of any bytes, each with a scale that is a number.
    fn blocks<T: GgmlType>(n: usize) -> Vec<T> {
        let size = std::mem::size_of::<T>();
        let mut seed = 0x2545_F491u32;
        let mut out: Vec<T> = Vec::with_capacity(n);
        for b in 0..n {
            let mut bytes: Vec<u8> = (0..size)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    (seed >> 11) as u8
                })
                .collect();
            let d = half::f16::from_f32(0.001 * (b % 7 + 1) as f32).to_bits();
            if T::DTYPE == GgmlDType::IQ1M {
                // A nibble of the scale at the top of each of the last four words.
                for i in 0..4 {
                    let at = size - 8 + 2 * i + 1;
                    bytes[at] = bytes[at] & 0x0F | ((d >> (4 * i)) as u8 & 0xF) << 4;
                }
            } else {
                bytes[..2].copy_from_slice(&d.to_le_bytes());
            }
            // SAFETY: the block types are plain data, valid for any bytes, and `bytes` is as long as one.
            out.push(unsafe { (bytes.as_ptr() as *const T).read_unaligned() });
        }
        out
    }

    fn rows_give_the_vec_dots<T: GgmlType<VecDotType = BlockQ8K>>() {
        if !supported(T::DTYPE) {
            return;
        }
        let (kb, rows, tokens) = (3, 5, 11);
        let w = blocks::<T>(rows * kb);
        let xq = activations(tokens, kb * QK_K);
        let prepared = prepare(T::DTYPE, &xq);
        let acts: Vec<&[Act]> = prepared.chunks(kb).collect();
        let ptrs: Vec<*const u8> = w.chunks(kb).map(|r| r.as_ptr() as *const u8).collect();
        let mut out = vec![0f32; rows * tokens];
        // SAFETY: the type is supported, and each row has `kb` blocks.
        unsafe { rows_dots(T::DTYPE, &ptrs, kb, &acts, &mut Vec::new(), &mut out) };
        for (r, w) in w.chunks(kb).enumerate() {
            for (t, x) in xq.chunks(kb).enumerate() {
                let (got, unopt) = (out[r * tokens + t], T::vec_dot_unopt(kb * QK_K, w, x));
                let dot = T::vec_dot(kb * QK_K, w, x);
                // The size of what is summed: the values' own rounding is all they may differ by.
                let mut values = vec![0f32; kb * QK_K];
                T::to_float(w, &mut values);
                let size: f32 = values
                    .iter()
                    .zip(x.iter().flat_map(|x| x.qs.iter().map(|&q| x.d * q as f32)))
                    .map(|(w, x)| (w * x).abs())
                    .sum();
                for v in [got, dot] {
                    assert!(
                        (v - unopt).abs() <= 2e-6 * size,
                        "{:?} row {r} token {t}: {v}, not {unopt}",
                        T::DTYPE
                    );
                }
            }
        }
    }

    #[test]
    fn an_i_quants_rows_give_its_dot_products() {
        rows_give_the_vec_dots::<BlockIQ4xs>();
        rows_give_the_vec_dots::<BlockIQ3s>();
        rows_give_the_vec_dots::<BlockIQ3xxs>();
        rows_give_the_vec_dots::<BlockIQ2s>();
        rows_give_the_vec_dots::<BlockIQ2xs>();
        rows_give_the_vec_dots::<BlockIQ2xxs>();
        rows_give_the_vec_dots::<BlockIQ1m>();
        rows_give_the_vec_dots::<BlockIQ1s>();
    }

    fn time_of<T: GgmlType<VecDotType = BlockQ8K>>() {
        if !supported(T::DTYPE) {
            return;
        }
        let (k, tokens, rows, reps) = (2048, 16, 512, 60);
        let kb = k / QK_K;
        let w = blocks::<T>(rows * kb);
        let xq = activations(tokens, k);
        let prepared = prepare(T::DTYPE, &xq);
        let acts: Vec<&[Act]> = prepared.chunks(kb).collect();
        let (mut u, mut out) = (Vec::new(), vec![0f32; 32 * tokens]);
        let per = |started: std::time::Instant| {
            started.elapsed().as_secs_f64() * 1e9 / (reps * rows * tokens * kb) as f64
        };
        let started = std::time::Instant::now();
        for _ in 0..reps {
            for rows in w.chunks(32 * kb) {
                let ptrs: Vec<*const u8> =
                    rows.chunks(kb).map(|r| r.as_ptr() as *const u8).collect();
                // SAFETY: the type is supported, and each row has `kb` blocks.
                unsafe { rows_dots(T::DTYPE, &ptrs, kb, &acts, &mut u, &mut out) };
            }
        }
        let rows_ns = per(started);
        let started = std::time::Instant::now();
        for _ in 0..reps {
            for w in w.chunks(kb) {
                for x in xq.chunks(kb) {
                    std::hint::black_box(T::vec_dot(k, w, x));
                }
            }
        }
        println!(
            "{:?}: rows {rows_ns:.2} ns, vec_dot {:.2} ns a superblock-dot",
            T::DTYPE,
            per(started)
        );
    }

    /// `cargo test --release -p candle-core --lib moe_rows -- --ignored --nocapture`
    #[test]
    #[ignore = "a timing"]
    fn row_dots_time() {
        time_of::<BlockQ4K>();
        time_of::<BlockIQ4xs>();
        time_of::<BlockIQ3s>();
        time_of::<BlockIQ3xxs>();
        time_of::<BlockIQ2s>();
        time_of::<BlockIQ2xs>();
        time_of::<BlockIQ2xxs>();
        time_of::<BlockIQ1m>();
    }
}

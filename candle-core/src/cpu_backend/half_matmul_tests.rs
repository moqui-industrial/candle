//! The half-precision matmul in f32 against the f32 gemm on the same values, over the rhs
//! layouts it meets, with blocks small enough that the rhs takes several.
use super::*;

fn values(seed: usize, len: usize) -> Vec<f32> {
    // small multiples of 1/8, exact in f16 and bf16
    (0..len)
        .map(|i| (((i * 7919 + seed * 104729) % 33) as f32 - 16.0) / 8.0)
        .collect()
}

/// `in_f32_blocks` (with blocks of `block_elements`) against `MatMul` on the same values in
/// f32, for f16 and bf16.
fn check(
    what: &str,
    bmnk: (usize, usize, usize, usize),
    lhs_len: usize,
    lhs_l: &Layout,
    rhs_len: usize,
    rhs_l: &Layout,
    block_elements: usize,
) {
    let (lhs, rhs) = (values(1, lhs_len), values(2, rhs_len));
    let want = MatMul(bmnk).f(&lhs, lhs_l, &rhs, rhs_l).unwrap();
    let lhs16: Vec<f16> = lhs.iter().map(|&x| f16::from_f32(x)).collect();
    let rhs16: Vec<f16> = rhs.iter().map(|&x| f16::from_f32(x)).collect();
    let got = in_f32_blocks(bmnk, &lhs16, lhs_l, &rhs16, rhs_l, block_elements).unwrap();
    let lhsb: Vec<bf16> = lhs.iter().map(|&x| bf16::from_f32(x)).collect();
    let rhsb: Vec<bf16> = rhs.iter().map(|&x| bf16::from_f32(x)).collect();
    let got_b = in_f32_blocks(bmnk, &lhsb, lhs_l, &rhsb, rhs_l, block_elements).unwrap();
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, w) in want.iter().enumerate() {
        // the sums are exact in f32; only the narrowing to f16 or bf16 rounds
        assert_eq!(got[i], f16::from_f32(*w), "{what} f16 [{i}]");
        assert_eq!(got_b[i], bf16::from_f32(*w), "{what} bf16 [{i}]");
    }
}

#[test]
fn half_matmul_in_f32_over_rhs_layouts() {
    let (b, m, k, n) = (3, 5, 64, 40);
    let lhs_l = Layout::contiguous((b, m, k));
    // a linear layer: the (n, k) weight broadcast over the batch and read through .t()
    let rhs_l = Layout::contiguous((n, k))
        .transpose(0, 1)
        .unwrap()
        .broadcast_as((b, k, n))
        .unwrap();
    for block in [k * 3, k * 16, usize::MAX] {
        check(
            "linear",
            (b, m, n, k),
            b * m * k,
            &lhs_l,
            n * k,
            &rhs_l,
            block,
        );
    }
    // a batched rhs, row-major
    let rhs_l = Layout::contiguous((b, k, n));
    check(
        "batched",
        (b, m, n, k),
        b * m * k,
        &lhs_l,
        b * k * n,
        &rhs_l,
        k * 7,
    );
    // two batch dimensions
    let lhs2 = Layout::contiguous((2, 3, m, k));
    let rhs2 = Layout::contiguous((2, 3, k, n));
    check(
        "two batch dims",
        (6, m, n, k),
        6 * m * k,
        &lhs2,
        6 * k * n,
        &rhs2,
        k * 5,
    );
    // neither dimension contiguous: every other element of a wider matrix, from an offset
    let rhs_l = Layout::new((k, n).into(), vec![2 * n, 2], 1);
    let lhs1 = Layout::contiguous((m, k));
    check(
        "strided",
        (1, m, n, k),
        m * k,
        &lhs1,
        2 * k * n + 1,
        &rhs_l,
        k * 9,
    );
}

// A narrowed weight read through .t(): its rows start past the storage's first, and it spans
// over 64K elements, so the widening runs on the pool.
#[test]
fn half_matmul_in_f32_narrowed_transposed_weight() {
    let (m, k, rows) = (4, 256, 300);
    let w_l = Layout::contiguous((rows, k)).narrow(0, 10, 280).unwrap();
    let rhs_l = w_l.transpose(0, 1).unwrap();
    let lhs_l = Layout::contiguous((m, k));
    for block in [usize::MAX, k * 50] {
        check(
            "narrowed .t()",
            (1, m, 280, k),
            m * k,
            &lhs_l,
            rows * k,
            &rhs_l,
            block,
        );
    }
}

/// A lhs widened once for several products gives each what `matmul` does, at an offset and
/// for a dtype that is not widened.
#[test]
fn a_shared_lhs_multiplies_as_matmul() {
    fn check<T: WithDType + std::fmt::Debug>() {
        let of = |seed, len| -> Vec<T> {
            let values = values(seed, len);
            values.iter().map(|&x| T::from_f64(x as f64)).collect()
        };
        let (m, k, n) = (5, 700, 9);
        let lhs = of(1, m * k + 3);
        let lhs_l = Layout::contiguous_with_offset((m, k), 3);
        let shared = SharedLhs::new(&lhs);
        for seed in [2, 3] {
            let rhs = of(seed, k * n);
            let rhs_l = Layout::contiguous((k, n));
            let got = shared.matmul((1, m, n, k), &lhs_l, &rhs, &rhs_l).unwrap();
            let want = matmul((1, m, n, k), &lhs, &lhs_l, &rhs, &rhs_l).unwrap();
            assert_eq!(got, want, "{:?}", T::DTYPE);
        }
    }
    check::<f16>();
    check::<bf16>();
    check::<f32>();
}

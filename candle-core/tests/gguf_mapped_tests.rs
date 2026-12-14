//! GGUF tensors mapped from the file instead of copied (huggingface/candle#4061, ported): every CPU path that reads the
//! blocks (dot products, the repacks built at the first multiply, the mixture-of-experts kernels, dequantize,
//! embedding, the upload to a GPU) gives what the copied tensor gives, and the mapped storage refuses writes.

use candle_core::quantized::gguf_file::{self, Content};
use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{Device, Module, Result, Tensor};
use std::path::{Path, PathBuf};

/// A file of its own under the system's temporary directory, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        Self(std::env::temp_dir().join(format!(
            "candle-gguf-mapped-{}-{}-{name}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Writes `tensors` (each random values of `shape`, quantized to its dtype) to a GGUF.
fn write(scratch: &Scratch, tensors: &[(&str, GgmlDType, &[usize])]) -> Result<()> {
    let dev = Device::Cpu;
    let mut qs = Vec::new();
    for &(name, dtype, shape) in tensors {
        let src = Tensor::randn(0f32, 1f32, shape, &dev)?;
        qs.push((name, QTensor::quantize(&src, dtype)?));
    }
    let refs: Vec<(&str, &QTensor)> = qs.iter().map(|(n, q)| (*n, q)).collect();
    let mut file = std::fs::File::create(scratch.path())?;
    gguf_file::write(&mut file, &[], &refs)
}

/// The tensor `name` read the usual way, into memory of its own.
fn copied(path: &Path, name: &str, dev: &Device) -> Result<QTensor> {
    let mut file = std::fs::File::open(path)?;
    let content = Content::read(&mut file)?;
    content.tensor(&mut file, name, dev)
}

fn mapped(path: &Path) -> Result<(Content, std::sync::Arc<memmap2::Mmap>)> {
    // SAFETY: the test's own file, not written while it is mapped.
    unsafe { Content::from_mmap(path) }
}

/// Whether `q`'s bytes are inside `map`, so nothing was copied.
fn borrows(q: &QTensor, map: &memmap2::Mmap) -> Result<bool> {
    let data = q.data()?;
    let (at, base) = (data.as_ptr() as usize, map.as_ptr() as usize);
    Ok(at >= base && at + data.len() <= base + map.len())
}

const DTYPES: [GgmlDType; 10] = [
    GgmlDType::F32,
    GgmlDType::F16,
    GgmlDType::BF16,
    GgmlDType::Q4_0,
    GgmlDType::Q8_0,
    GgmlDType::Q4K,
    GgmlDType::Q5K,
    GgmlDType::Q6K,
    GgmlDType::IQ4NL,
    GgmlDType::IQ4XS,
];

/// A mapped tensor is the copied one, by its bytes, its values, its products (a decode step's row, and a prompt's rows
/// through the repacked tiles where the CPU has them) and its embedding rows; and it borrows the map.
#[test]
fn mapped_tensors_match_the_copied_ones() -> Result<()> {
    let dev = Device::Cpu;
    let scratch = Scratch::new("dtypes");
    let names: Vec<String> = DTYPES.iter().map(|d| format!("{d:?}")).collect();
    let shape: &[usize] = &[32, 512];
    let tensors: Vec<(&str, GgmlDType, &[usize])> = DTYPES
        .iter()
        .zip(&names)
        .map(|(&d, n)| (n.as_str(), d, shape))
        .collect();
    write(&scratch, &tensors)?;
    let (content, map) = mapped(scratch.path())?;
    for name in &names {
        let a = copied(scratch.path(), name, &dev)?;
        let b = content.tensor_mapped(&map, name, &dev)?;
        assert!(borrows(&b, &map)?, "{name} was copied");
        assert!(!borrows(&a, &map)?, "{name}");
        assert_eq!((a.dtype(), a.shape()), (b.dtype(), b.shape()), "{name}");
        assert_eq!(a.data()?.as_ref(), b.data()?.as_ref(), "{name}");
        assert_eq!(
            a.dequantize(&dev)?.to_vec2::<f32>()?,
            b.dequantize(&dev)?.to_vec2::<f32>()?,
            "{name}"
        );
        let ids = Tensor::new(&[3u32, 0, 31], &dev)?;
        assert_eq!(
            a.embedding(&ids)?.to_vec2::<f32>()?,
            b.embedding(&ids)?.to_vec2::<f32>()?,
            "{name}"
        );
        let (a, b) = (QMatMul::from_qtensor(a)?, QMatMul::from_qtensor(b)?);
        for rows in [1, 5, 32] {
            let xs = Tensor::randn(0f32, 1f32, (rows, 512), &dev)?;
            assert_eq!(
                a.forward(&xs)?.to_vec2::<f32>()?,
                b.forward(&xs)?.to_vec2::<f32>()?,
                "{name} times {rows} rows"
            );
        }
    }
    Ok(())
}

/// Mapped blocks are read-only: quantizing into them is an error, not a write through the map.
#[test]
fn mapped_storage_refuses_writes() -> Result<()> {
    let scratch = Scratch::new("refuse");
    write(&scratch, &[("w", GgmlDType::Q4K, &[2, 256])])?;
    let (content, map) = mapped(scratch.path())?;
    let info = &content.tensor_infos["w"];
    let start = (content.tensor_data_offset + info.offset) as usize;
    let size = 2 * GgmlDType::Q4K.type_size();
    let before = map[start..start + size].to_vec();
    let QStorage::Cpu(mut storage) =
        QStorage::from_mapped(map.clone(), start..start + size, GgmlDType::Q4K)?
    else {
        panic!("mapped storage is the CPU's")
    };
    let xs = vec![1f32; 512];
    let err = storage.from_float(&xs).unwrap_err().to_string();
    assert!(err.contains("read-only"), "{err}");
    assert!(storage.from_float_imatrix(&xs, &[1f32; 256], 256).is_err());
    assert_eq!(map[start..start + size], before[..]);
    Ok(())
}

/// A window that is not whole blocks, does not start aligned, or runs past the map is an error, not a slice.
#[test]
fn mapped_window_is_checked() -> Result<()> {
    let scratch = Scratch::new("window");
    write(&scratch, &[("w", GgmlDType::Q4K, &[2, 512])])?;
    let (content, map) = mapped(scratch.path())?;
    let info = &content.tensor_infos["w"];
    let start = (content.tensor_data_offset + info.offset) as usize;
    let size = 4 * GgmlDType::Q4K.type_size();
    let of =
        |range: std::ops::Range<usize>| QStorage::from_mapped(map.clone(), range, GgmlDType::Q4K);
    assert!(of(start..start + size - 1).is_err());
    assert!(of(start + 1..start + 1 + size).is_err());
    assert!(of(start..map.len() + 1).is_err());
    #[allow(clippy::reversed_empty_ranges)]
    let backwards = start + size..start;
    assert!(of(backwards).is_err());
    let q = QTensor::new(of(start..start + size)?, (2, 512))?;
    assert_eq!(q.storage_size_in_bytes(), size);
    // a tensor table entry that runs past the file
    let mut bad = Content::read(&mut std::fs::File::open(scratch.path())?)?;
    bad.tensor_infos.get_mut("w").expect("w").offset = map.len() as u64;
    assert!(bad.tensor_mapped(&map, "w", &Device::Cpu).is_err());
    Ok(())
}

/// A window not aligned for its block type (a table entry no writer makes) is copied rather than refused.
#[test]
fn a_misaligned_window_is_copied() -> Result<()> {
    let dev = Device::Cpu;
    let scratch = Scratch::new("misaligned");
    write(
        &scratch,
        &[
            ("a", GgmlDType::Q8_0, &[2, 256]),
            ("b", GgmlDType::Q8_0, &[2, 256]),
        ],
    )?;
    let (mut content, map) = mapped(scratch.path())?;
    let info = content.tensor_infos.get_mut("a").expect("a");
    info.offset += 1;
    let start = (content.tensor_data_offset + content.tensor_infos["a"].offset) as usize;
    let q = content.tensor_mapped(&map, "a", &dev)?;
    assert!(!borrows(&q, &map)?, "copied");
    let size = 2 * 8 * GgmlDType::Q8_0.type_size();
    assert_eq!(q.data()?.as_ref(), &map[start..start + size]);
    Ok(())
}

/// The mixture-of-experts paths read stacked mapped experts as they read copied ones: the indexed matmul pair by pair
/// (a decode step) and expert by expert (a prompt; AVX-512 VNNI's kernel where the CPU has it), and the fused SwiGLU.
#[test]
fn mapped_experts_run_the_moe_paths() -> Result<()> {
    let dev = Device::Cpu;
    let (experts, width, n, k, topk) = (5, 256, 256, 512, 2);
    let scratch = Scratch::new("experts");
    write(
        &scratch,
        &[
            ("gate", GgmlDType::Q4K, &[experts, width, k]),
            ("up", GgmlDType::Q4K, &[experts, width, k]),
            ("down", GgmlDType::Q6K, &[experts, n, width]),
        ],
    )?;
    let (content, map) = mapped(scratch.path())?;
    let load = |name: &str| -> Result<(QTensor, QTensor)> {
        Ok((
            copied(scratch.path(), name, &dev)?,
            content.tensor_mapped(&map, name, &dev)?,
        ))
    };
    let (gate, up, down) = (load("gate")?, load("up")?, load("down")?);
    for batch in [1, 3, 7] {
        let x = Tensor::randn(0f32, 1.0, (batch, k), &dev)?;
        let ids: Vec<u32> = (0..batch * topk)
            .map(|i| (i * 3 % experts) as u32)
            .collect();
        let ids = Tensor::from_vec(ids, (batch, topk), &dev)?;
        let weights = Tensor::ones((batch, topk), candle_core::DType::F32, &dev)?;
        let a = QTensor::moe_swiglu_cpu(&gate.0, &up.0, &down.0, &x, &ids, &weights)?;
        let b = QTensor::moe_swiglu_cpu(&gate.1, &up.1, &down.1, &x, &ids, &weights)?;
        assert_eq!(
            a.to_vec2::<f32>()?,
            b.to_vec2::<f32>()?,
            "swiglu, batch {batch}"
        );
        let x3 = x.unsqueeze(1)?;
        let a = gate.0.indexed_moe_forward(&x3, &ids)?;
        let b = gate.1.indexed_moe_forward(&x3, &ids)?;
        assert_eq!(
            a.to_vec3::<f32>()?,
            b.to_vec3::<f32>()?,
            "indexed, batch {batch}"
        );
    }
    // arm64's packed expert gemv (DotProd), built from the mapped blocks; None elsewhere
    let x2 = Tensor::randn(0f32, 1.0, (3, k), &dev)?;
    let ids2 = Tensor::from_vec(vec![0u32, 4, 2, 2, 1, 3], (3, topk), &dev)?;
    if let (Some(a), Some(b)) = (
        gate.0.indexed_gemv(&x2, &ids2)?,
        gate.1.indexed_gemv(&x2, &ids2)?,
    ) {
        assert_eq!(
            a.flatten_all()?.to_vec1::<f32>()?,
            b.flatten_all()?.to_vec1::<f32>()?
        );
    }
    let (gate, mapped_gate) = (
        QMatMul::from_qtensor(gate.0)?,
        QMatMul::from_qtensor(gate.1)?,
    );
    let x = Tensor::randn(0f32, 1.0, (3, 1, k), &dev)?;
    let ids = Tensor::from_vec(vec![0u32, 4, 2, 2, 1, 3], (3, topk), &dev)?;
    assert_eq!(
        gate.indexed_moe_forward(&x, &ids)?.to_vec3::<f32>()?,
        mapped_gate
            .indexed_moe_forward(&x, &ids)?
            .to_vec3::<f32>()?
    );
    Ok(())
}

/// A mapped tensor outlives its file's name: the store removes a model's files, or renames a new download over one,
/// while a session may still hold it, and the map keeps the old file.
// Unix only: on Windows a mapped file cannot be renamed over or removed.
#[cfg(unix)]
#[test]
fn a_mapped_tensor_outlives_its_file_name() -> Result<()> {
    let dev = Device::Cpu;
    let scratch = Scratch::new("replaced");
    write(&scratch, &[("w", GgmlDType::Q8_0, &[16, 256])])?;
    let want = copied(scratch.path(), "w", &dev)?
        .dequantize(&dev)?
        .to_vec2::<f32>()?;
    let (content, map) = mapped(scratch.path())?;
    let q = content.tensor_mapped(&map, "w", &dev)?;
    drop(map);
    // another file renamed over the name, then the name removed
    let other = Scratch::new("other");
    write(&other, &[("w", GgmlDType::Q8_0, &[16, 256])])?;
    std::fs::rename(other.path(), scratch.path())?;
    std::fs::remove_file(scratch.path())?;
    assert_eq!(q.dequantize(&dev)?.to_vec2::<f32>()?, want);
    Ok(())
}

/// A tensor mapped for the CPU is uploaded to a GPU from the map: through `read_mapped` straight to the device, and
/// from the mapped storage's bytes (what a prompt's CPU experts do).
#[cfg(feature = "cuda")]
#[test]
fn mapped_tensors_upload_to_cuda() -> Result<()> {
    let cpu = Device::Cpu;
    let gpu = Device::new_cuda(0)?;
    let scratch = Scratch::new("cuda");
    write(
        &scratch,
        &[
            ("q4k", GgmlDType::Q4K, &[32, 512]),
            ("q8_0", GgmlDType::Q8_0, &[32, 512]),
        ],
    )?;
    let (content, map) = mapped(scratch.path())?;
    for name in ["q4k", "q8_0"] {
        let want = copied(scratch.path(), name, &cpu)?
            .dequantize(&cpu)?
            .to_vec2::<f32>()?;
        let direct = content.tensor_mapped(&map, name, &gpu)?;
        assert!(direct.device().is_cuda());
        assert_eq!(direct.dequantize(&cpu)?.to_vec2::<f32>()?, want, "{name}");
        let on_cpu = content.tensor_mapped(&map, name, &cpu)?;
        let storage = QStorage::from_data(on_cpu.data()?, &gpu, on_cpu.dtype())?;
        let moved = QTensor::new(storage, on_cpu.shape().clone())?;
        assert_eq!(moved.dequantize(&cpu)?.to_vec2::<f32>()?, want, "{name}");
    }
    Ok(())
}

#[cfg(feature = "metal")]
mod metal {
    use super::*;

    const BLOCKS: [GgmlDType; 14] = [
        GgmlDType::F32,
        GgmlDType::F16,
        GgmlDType::BF16,
        GgmlDType::Q4_0,
        GgmlDType::Q4_1,
        GgmlDType::Q5_0,
        GgmlDType::Q5_1,
        GgmlDType::Q8_0,
        GgmlDType::Q2K,
        GgmlDType::Q4K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
        GgmlDType::IQ4NL,
        GgmlDType::IQ4XS,
    ];

    fn bits(t: &Tensor) -> Result<Vec<u32>> {
        let v = t.flatten_all()?.to_vec1::<f32>()?;
        Ok(v.iter().map(|v| v.to_bits()).collect())
    }

    /// On Metal a mapped tensor is the copied one in every kernel that reads the blocks, at whatever offset its window
    /// has in its first page: the bytes, dequantize, the embedding, and the products by each kernel a count of rows and a
    /// shape of the weights picks (a row, a wide row by segments, a few rows, a matrix tile).
    #[test]
    fn mapped_tensors_match_the_copied_ones() -> Result<()> {
        let dev = Device::new_metal(0)?;
        let scratch = Scratch::new("metal-dtypes");
        let shapes: [&[usize]; 3] = [&[32, 512], &[24, 4096], &[70, 256]];
        let names: Vec<Vec<String>> = BLOCKS
            .iter()
            .map(|d| (0..shapes.len()).map(|i| format!("{d:?}.{i}")).collect())
            .collect();
        let mut tensors: Vec<(&str, GgmlDType, &[usize])> = Vec::new();
        for (dtype, names) in BLOCKS.iter().zip(&names) {
            for (name, shape) in names.iter().zip(shapes) {
                tensors.push((name, *dtype, shape));
            }
        }
        write(&scratch, &tensors)?;
        let (content, map) = mapped(scratch.path())?;
        let mut offsets = std::collections::BTreeSet::new();
        for (name, _, shape) in &tensors {
            offsets
                .insert((content.tensor_data_offset + content.tensor_infos[*name].offset) % 16384);
            let a = copied(scratch.path(), name, &dev)?;
            let b = content.tensor_mapped(&map, name, &dev)?;
            assert!(b.is_mapped() && !a.is_mapped(), "{name}");
            assert_eq!(
                a.storage_size_in_bytes(),
                b.storage_size_in_bytes(),
                "{name}"
            );
            assert_eq!(a.data()?.as_ref(), b.data()?.as_ref(), "{name}");
            assert_eq!(
                bits(&a.dequantize(&dev)?)?,
                bits(&b.dequantize(&dev)?)?,
                "{name}"
            );
            let ids = Tensor::new(&[3u32, 0, 21], &dev)?;
            assert_eq!(
                bits(&a.embedding(&ids)?)?,
                bits(&b.embedding(&ids)?)?,
                "{name}"
            );
            if a.dtype() == GgmlDType::BF16 {
                // No product by a bf16 row: `QMatMul` dequantizes it.
                continue;
            }
            for rows in [1, 3, 40] {
                let xs = Tensor::randn(0f32, 1f32, (rows, shape[1]), &dev)?;
                assert_eq!(
                    bits(&xs.apply_op1_no_bwd(&a)?)?,
                    bits(&xs.apply_op1_no_bwd(&b)?)?,
                    "{name} times {rows} rows"
                );
            }
        }
        assert!(offsets.len() > 10, "windows at many offsets: {offsets:?}");
        Ok(())
    }

    /// The expert kernels over mapped experts, for a step's few tokens and a prompt's.
    #[test]
    fn mapped_experts_match_the_copied_ones() -> Result<()> {
        let dev = Device::new_metal(0)?;
        let scratch = Scratch::new("metal-experts");
        let dtypes = [GgmlDType::Q8_0, GgmlDType::Q4K, GgmlDType::IQ4XS];
        let names: Vec<String> = dtypes.iter().map(|d| format!("{d:?}")).collect();
        let shape: &[usize] = &[6, 64, 512];
        let mut tensors: Vec<(&str, GgmlDType, &[usize])> =
            vec![("first", GgmlDType::Q8_0, &[3, 32])];
        tensors.extend(
            dtypes
                .iter()
                .zip(&names)
                .map(|(&d, n)| (n.as_str(), d, shape)),
        );
        write(&scratch, &tensors)?;
        let (content, map) = mapped(scratch.path())?;
        for name in &names {
            let a = copied(scratch.path(), name, &dev)?;
            let b = content.tensor_mapped(&map, name, &dev)?;
            assert!(b.is_mapped());
            for tokens in [1usize, 200] {
                let x = Tensor::randn(0f32, 1f32, (tokens, 1, 512), &dev)?;
                let ids: Vec<u32> = (0..tokens * 2).map(|i| (i * 5 % 6) as u32).collect();
                let ids = Tensor::from_vec(ids, (tokens, 2), &dev)?;
                let groups = QTensor::moe_groups(&ids, 6)?;
                let rows = x.squeeze(1)?;
                let grouped = |q: &QTensor| bits(&q.moe_grouped_forward(&rows, &groups)?.unwrap());
                assert_eq!(
                    grouped(&a)?,
                    grouped(&b)?,
                    "{name}, {tokens} tokens grouped"
                );
                assert_eq!(
                    bits(&a.indexed_moe_forward(&x, &ids)?)?,
                    bits(&b.indexed_moe_forward(&x, &ids)?)?,
                    "{name}, {tokens} tokens"
                );
            }
        }
        Ok(())
    }

    /// The last tensor over a map dropped, the file unlinked and the caller's map gone, with the GPU's work over it not yet
    /// run: the buffer keeps the pages until it has.
    #[test]
    fn a_mapped_tensor_dropped_before_the_gpu_ran_is_still_read() -> Result<()> {
        let dev = Device::new_metal(0)?;
        for _ in 0..20 {
            let scratch = Scratch::new("metal-drop");
            write(&scratch, &[("w", GgmlDType::Q8_0, &[2048, 1024])])?;
            let want = copied(scratch.path(), "w", &dev)?;
            let xs = Tensor::randn(0f32, 1f32, (64, 1024), &dev)?;
            let want = bits(&xs.apply_op1_no_bwd(&want)?)?;
            let (content, map) = mapped(scratch.path())?;
            let weak = std::sync::Arc::downgrade(&map);
            let got = {
                let w = content.tensor_mapped(&map, "w", &dev)?;
                drop(map);
                xs.apply_op1_no_bwd(&w)?
            };
            drop(scratch);
            assert!(weak.upgrade().is_some(), "the buffer holds the map");
            assert_eq!(bits(&got)?, want);
            dev.synchronize()?;
            assert!(weak.upgrade().is_none(), "the map went with the buffer");
        }
        Ok(())
    }
}

# bwarp on the Large Text Compression Benchmark

The [Large Text Compression Benchmark](https://www.mattmahoney.net/dc/text.html) (LTCB) ranks
programs by the compressed size of enwik9 plus the size of the zipped decompresser, and also reports
enwik8, compression and decompression times in ns/byte, and memory. This page records bwarp's
figures, how they were measured, and a draft entry. `tools\ltcb.ps1` reproduces them.

## Results

`bwarp compress --segment 16 --slice 16` and `bwarp decompress`. Each time is the wall clock of the whole
process, CUDA start-up and teardown included, and the best of 3 runs. All round trips were checked byte for
byte. The times include writing the output to the drive, past the file cache, but the input is read warm:
after the first run it comes from the Windows file cache, not the SSD.

| | enwik8 | enwik9 |
|---|---|---|
| Compressed bytes | 23,511,124 | 181,939,260 |
| Compression, ns/byte: v0.2.0, RTX 3090 | 2.99 | 1.94 |
| Compression, ns/byte: v0.1.0, RTX 5070 Ti | 2.58 | 1.60 |
| Decompression, ns/byte: v0.2.0, RTX 3090 | 2.19 | 1.02 |
| Decompression, ns/byte: v0.1.0, RTX 5070 Ti | 2.04 | 0.93 |

v0.2.0 was measured on 2026-12-28 with the binary of the release; its times are the median of three runs of
`tools\ltcb.ps1`. v0.1.0 was measured on 2026-11-18. It has no code for the RTX 3090, and the RTX 5070 Ti
hasn't been measured with v0.2.0. [rtx3090.md](rtx3090.md) compares the two GPUs on the same code.

| v0.2.0 | Bytes |
|---|---|
| Decompresser: the zipped source (`git archive --format=zip -9`; `src`, CMake files, `build.bat`, `LICENSE`) | 102,088 |
| **enwik9 + decompresser** | **182,041,348** |

Peak memory of v0.2.0 on enwik9, from polling the running processes on the RTX 3090:

| | Host | GPU |
|---|---|---|
| Compression | 1.3 GiB | 10.6 GiB |
| Decompression | 1.3 GiB | 6.4 GiB |

The GPU needs about 10 bytes of memory per input byte to compress a block. Blocks are at most 1 GiB,
so a 16 GB card compresses enwik9 in one block.

## Settings

- **`--segment 16 --slice 16`:** frequency tables and streams per 64 KiB instead of the default
  32 KiB. This saves 0.54% on enwik9 at no cost in speed. It costs a little on smaller or mixed data
  (+0.20% on enwik8, +0.10% on Silesia), so it isn't the default. enwik8 is reported with the same
  options, as LTCB expects one setting for both.
- **`--sample 20`** would save another 57 KB on enwik9 (181,882,040 bytes), but decompression takes 1.27 instead
  of 1.02 ns/byte on the RTX 3090. It isn't used.

## Where the time goes (enwik9, RTX 5070 Ti, v0.1.0)

- **Compression** (~1.6 s):
  - ~0.35 s fixed cost: CUDA initialisation (~90 ms), the 1 GiB page-locked buffer (~60 ms),
    reserving the GPU memory pool (~65 ms), and teardown (~150 ms).
  - ~1.13 s on the GPU: the BWT build (ranking 383 ms, class sorts 117 ms, merge 452 ms) and the
    encoder.
  - Reading the input overlaps with setup.
- **Decompression** (~0.9 s): ~0.2 s setup, ~0.3 s on the GPU, and the 1 GB write. The write's
  speed depends on the drive's state, so this time varies by up to ±0.3 s.

## Test machine

- **GPU:** NVIDIA GeForce RTX 5070 Ti (16 GB, sm_120), driver 610.88, CUDA 13.5. For the RTX 3090
  figures: GeForce RTX 3090 (24 GB, sm_86), driver 621.47, CUDA 13.5.
- **CPU and memory:** AMD Ryzen 7 5800X, 64 GB DDR4-3600.
- **Drive and OS:** Samsung 970 NVMe SSD, Windows 11 Pro.

## Draft entry

```
Program         bwarp 0.2.0 (GPU)
Options         compress --segment 16 --slice 16
enwik8          23,511,124
enwik9          181,939,260
Decompresser    102,088 (zipped source)
Total           182,041,348
Comp ns/byte    1.9
Decomp ns/byte  1.0
Mem (MB)        11,300 GPU + 1,400 host
Alg             BWT
Note            GPU (RTX 3090); BWT and entropy coding both on the GPU
Machine         Ryzen 7 5800X, 64 GB DDR4-3600, RTX 3090 24 GB, Windows 11 Pro
```

The source zip was checked to build with `build.bat` in an empty folder. For a later version, rerun
`tools\ltcb.ps1` and repeat that check on the commit being submitted.

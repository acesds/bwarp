# bwarp internals

How the GPU code in `src/cuda/` works, and why it is written the way it is. The comments in the code are short; this is the background they leave out. [format.md](format.md) describes the compressed format and its terms (segments, slices, lanes, contexts), and the [README](../README.md#complexity) has the running times and memory use.

A block goes through these steps:

| Step | Source |
|---|---|
| Compress: rank a sample of the suffixes | `samplerank.cuh` |
| Sort the other suffixes, in 6 classes | `classsort.cuh` |
| Merge the lists into the BWT | `merge.cuh` |
| Choose the tables, encode tables and streams | `encode.cuh` |
| Decompress: decode tables and streams | `decode.cuh` |
| Invert the BWT | `inverse.cuh` |

`gpubwarp.cu` runs the steps and handles memory and transfers.

## BWT construction

- **Sample ranking** (`samplerank.cuh`) works on the list of sample suffixes that aren't resolved yet. Each has a group id, the number of sample suffixes known to be smaller, which ends up as its rank. A pass sorts the list by a subkey and then stably by group id, and splits a group wherever the subkey changes. Groups of one are resolved and leave the list. The first passes use characters as subkeys. The doubling rounds use the group id at p + h, for h = 32, 64 and so on. This is the Larsson-Sadakane algorithm without refinement within a round.
- **Memory of the sample ranking**: there are two buffers each for the positions and for the 64-bit keys. The key buffers also hold ids, scans and flags. After each sort, every new group's start gets its new id (the old id plus its offset in the old group), and a max-scan spreads it over the group. A large list that enters a doubling round in group order keeps its group offsets too, so that round needs only a segmented sort. CUB sorts a segment in one block, hence `kMaxSegment`.
- **Class sorts** order the suffixes outside the sample, grouped by their distance d to the next sampled position. Suffix i in class d ≥ 1 is ordered by its first character and then by suffix i + 1, which is in class d − 1. So each class takes one stable 8-bit radix pass over the predecessors of the class before, walked in order. That class is walked with position n in front, so that suffix n − 1 sorts first among those with the same first character. The keys carry 4 characters and shift by one per class, so only classes 1 and 5 read the text.
- **Merging** places each element at its index in its own list plus the number of smaller elements in the other lists. The counts come from walking the merge paths of all 21 pairs of sublists, cut into chunks, one per thread. To cut the lists into tiles, each splitter is located in every list by binary search, over at most g − 1 elements as the splitters are sorted already (g is their spacing). The splitters are sorted by the same merge, one level down. All steps before the final merge work in the output buffer, so they don't add to the peak memory.
- **Random writes**: above 2^22 of them, a radix pass on the top 8 bits of the target goes first, so the L2 cache can combine them.
- **Output**: the merge writes the character before the suffix in row r to byte r + 1. Byte 0 belongs to the sentinel's row and becomes the text's last character. The byte of the suffix at position 0 is left out, and its row is stored as `primary`.
- **Transfers** go through two pinned chunks, since pinning the caller's buffers costs about 36 ms/GB, and unpinning them 11 ms/GB.

## Encoder

- **Finding runs** (`forEachRun`): each thread takes 16 bytes and ranks them all before counting, so that the atomics don't wait on loads. The end of a run finds its start in the same 16 bytes or, through a block-wide max-scan, in earlier ones.
- **Choosing a table** (`chooseTables`): each block tries every K and count precision for one segment. Rows c < K − 1 are the same for every K, so they are costed once, and each K adds only its last row, which merges the contexts from K − 1 up. The same goes for the length rows. Of equal costs the first wins, as in the CPU encoder.
- **Packed counts**: with segments of up to 2^16 bytes, no rank can have 2^16 tokens, so ranks r and r + 128 share a word. That leaves room for three blocks per SM instead of two.
- **Costing rows in parallel**: a row's adaptive probabilities form independent chains, so each warp takes one part of them and the costs are added up. Part 0 is the "nonzero" flag after a prediction of 0 (40% of the entries in text), part 1 the "used" flag and the other "nonzero" flags, and part 2 + r the residuals in residual context r. Within a warp, each lane holds one probability: in parts 0 and 1, lane z holds `nonzero[z]`, and in the residual parts, lanes 0 to 15 hold `length` and 16 to 31 `top`. Each sees its decisions in the serial coder's order, so the costs come out identical. Such a chain runs as long as its warp's steps, so each step is kept short and free of branches, and idle lanes read `cost[0]`, so that a step loads at most two cache lines.
- **Encoding a table** (`encodeTables`): lane 0 records the coder's operations, and the warp then encodes them backwards.
- **Encoding the streams** (`encodeSlices`): each warp encodes one slice, with the lanes walking their runs backwards through the decoder's order. Each lane loads 16 bytes at a time and finds the runs in registers (`RunReader`), because byte loads from 32 different cache lines overload a small L2 cache. The words go to scratch memory first. Once their sizes are known, they go to their final place.

## Decoder

- **Tables** (`decodeTables`): each warp decodes one table. Lane 0 runs the coder, and in between the whole warp ranks the bytes and predicts the rows.
- **Writing runs** (`RunWriter`): lanes are 1 KiB apart, so writing single bytes would cost a memory transaction each. Each lane collects its bytes in registers and stores 16 at a time, at a cost that doesn't depend on the run length.

## Device memory

Each context reserves the memory for its largest block up front, as one pool. On Windows, the process's first GPU operation then takes about 25 ms longer per GiB reserved (measured on an RTX 3090), presumably because the driver maps the memory then. So it pays to reserve little, and to let that time overlap with other setup:

- The text replaces the BWT in its buffer: `walkChains` no longer needs the BWT, and both have n bytes.
- `decompress` reserves its device memory before it allocates the page-locked text buffer.

## Inverse BWT

The rows are the n + 1 sorted rotations, and row 0 is the sentinel's. The stored BWT leaves out the sentinel, which is in row `primary`, so its index i is row i + (i ≥ `primary`). LF maps the row of suffix i to the row of suffix i − 1, and psi is its inverse. `rankTiles` gets both from a stable ranking of the BWT's characters. `walkChains` then recovers the text along one chain per sample:

- Chain j writes text positions [j × 2^logSample, (j + 1) × 2^logSample). It walks backward with LF from the row of its end: `samples[j]`, or row 0 for the last chain.
- With at most 2,048 chains, each also walks forward with psi and the two walks split the range in half. The forward walk starts from `primary` for chain 0 and from `samples[j - 1]` for the others. This doubles the loads in flight, at the cost of computing psi and touching twice the memory. With more chains, enough loads are in flight anyway.
- Each warp takes 32 chains in one direction, so its threads don't diverge.
- Every step waits on a load that depends on the one before, so the speed comes from the number of chains.
- LF and psi are permutations of the rows, so even corrupt input can't lead a walk out of bounds.

## Tuning

`src/cuda/tuning.h` has the launch and partitioning parameters. In a build with `-DBWARP_TUNING=ON`, each can be overridden by an environment variable, so that one binary can try many values. Such a build prints the values in use to stderr, and reports invalid ones and ignores them. The defaults in brackets are for GPUs with compute capability 8.x ([why](rtx3090.md#parameters)).

| Variable | Meaning | Default |
|---|---|---|
| `BWARP_TUNE_THREADS` | Threads per block of the BWT's element-wise kernels | 256 |
| `BWARP_TUNE_PARTITION_THRESHOLD` | Random writes above which they are partitioned first | 2^22 |
| `BWARP_TUNE_PARTITION_BITS` | Radix bits of that partitioning pass | 8 |
| `BWARP_TUNE_MERGE_G` | Splitter spacing | 128 (256) |
| `BWARP_TUNE_MERGE_TILE` | Elements per merge tile | 256 |
| `BWARP_TUNE_MERGE_CAPACITY` | Records per tile in shared memory | 480 |
| `BWARP_TUNE_MERGE_THREADS` | Threads per merge block | 256 |
| `BWARP_TUNE_MERGE_OVERFLOW_CAPACITY` | Records per tile of the overflow merge | 960 (1280) |
| `BWARP_TUNE_MERGE_OVERFLOW_THREADS` | Threads per overflow merge block | 512 (640) |
| `BWARP_TUNE_MERGE_LEVELS` | Levels of splitter merging below the top one | 1 |
| `BWARP_TUNE_STAGING_MB` | Size of a pinned transfer buffer in MiB | 8 |

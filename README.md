# Building GPT from scratch in C++

This repository implements a language model from scratch in C++.


## Custom BPE Tokenizer Implementation

Implemented from scratch in C++ using a custom **Split State Machine** pre-tokenizer ([SplitStateMachine](tokenizers/SplitStateMachine.h)) and a hybrid BPE merge engine ([BPETokenizer](tokenizers/BPE_Tokenizer.h): L1-friendly `Part` scan for `< 128`-byte spans, `thread_local` 2-way indexed `Slot` array + packed `uint64_t` min-heap for `>= 128`-byte spans).

Faster than tiktoken on all tests and sections -

**Headline comparison vs. OpenAI `tiktoken 0.14.0` (single-threaded, pinned to CPU 0):**
- **Encode throughput:** **5.46×–6.08× faster** across 1 MB–1 GB mixed text (`59.06–71.99 MB/s` vs. `9.88–12.00 MB/s`) and **6.49× faster** on short 66-byte requests (`1.10 vs. 7.14 µs`).
- **Decode throughput:** **2.95×–4.56× faster** on 1 MB–1 GB mixed text (`368.16–692.33 MB/s` vs. `115.69–151.84 MB/s`) and **6.55× faster** on short requests (`0.11 vs. 0.72 µs`).
- **Memory & allocations:** Lower peak RSS at every tested size (`52.6 vs. 111.1 MiB` on 1 GB streamed; `3.43 vs. 4.84 GiB` on a single 1 GB request) with **2 vs. 1,512,080** allocator calls on a 10 MB encode pass.
- **Parity:** **11,416 / 11,419 (99.97%)** exact token ID matches and **11,419 / 11,419 (100%)** lossless byte round-trips.


### Exact IDs and byte preservation

| Input | Full sequences matching tiktoken | Exact byte round trips, both engines |
| --- | ---: | ---: |
| English, Bengali, Hindi, Chinese, C++, Java, Python, math/JSON, and emoji/mixed text (600 each) | 5,400 / 5,400 | 5,400 / 5,400 |
| Seeded Unicode fuzzing | 5,997 / 6,000 | 6,000 / 6,000 |
| Targeted edge cases | 19 / 19 | 19 / 19 |
| **Total** | **11,416 / 11,419 (99.97%)** | **11,419 / 11,419** |

The harness compared every token ID in order, after translating C++ base-byte IDs to official IDs. All 256 singleton bytes passed the rank and C++ raw-byte round-trip check separately. Full IDs also matched on the 1 MB timing fixture and on all four 64 KiB stress inputs. The larger timing fixtures were checked for equal token counts.

A minimal failing input is `U+32A0C U+09BE U+09B2`. The C++ output in official IDs is `[172, 110, 101, 234, 50228, 110]`. Tiktoken emits `[172, 110, 101, 234, 42412, 11372, 110]`. An isolated regex probe found the same classification difference for U+32A0C, U+32434 and U+32F26. The C++ splitter treats them as letters, while the tested Rust regex groups them with nonletters. Applying the official Rust BPE to the C++ spans reproduces the C++ IDs for all three failures.

### Single-thread throughput

Median wall time over three measured passes per engine, converted to decimal MB/s. Each engine used the same inputs and one thread pinned to logical CPU 0.

| Mixed text | C++ encode (MB/s) | tiktoken encode (MB/s) | C++ decode (MB/s) | tiktoken decode (MB/s) |
| --- | ---: | ---: | ---: | ---: |
| 1 MB | 65.30 | 11.96 | 692.33 | 151.84 |
| 10 MB | 71.99 | 12.00 | 368.16 | 124.81 |
| 100 MB | 59.06 | 10.04 | 516.29 | 115.69 |
| 1 GB across 100 × 10 MB requests | 61.25 | 10.35 | 572.44 | 131.14 |

The 1 GB aggregate reuses one in-memory 10 MB block for 100 independent calls per sample. The recorded C++ run warmed up with a full batch, while the tiktoken run warmed up with one request.

For a 66-byte, 24-token multilingual request, median sample time divided by 25,000 requests was **1.10 vs 7.14 µs** to encode and **0.11 vs 0.72 µs** to decode, C++ first. These are warmed loop averages, with no request transport.

Both engines also encoded a **single 1 GB request** in a separate one-pass capacity test pinned to logical CPU 0. C++ took **16.64 s** (60.10 MB/s, 3.43 GiB peak RSS) and tiktoken took **101.19 s** (9.88 MB/s, 4.84 GiB peak RSS). Each produced **393,010,000 IDs**. The 1 GB decode test uses 10 MB requests to keep the Python-side token buffers within available memory.

Both implementations returned a contiguous native ID buffer for timed encoding. C++ uses `encode(text, false)`, and the official Python wheel exposes its Rust output via `encode_to_tiktoken_buffer` with an empty set of allowed special tokens. That Rust entry point still runs its special-token regex. Decode timing includes the Python binding’s ID conversion and byte copy for tiktoken. C++ decodes a native vector. Rank loading, file I/O, input preparation, and the C++ ID translation are outside the timing. The ratios compare these entry points on this corpus. [tiktoken 0.14.0 Rust core](https://github.com/openai/tiktoken/blob/0.14.0/src/lib.rs), [Python binding](https://github.com/openai/tiktoken/blob/0.14.0/src/py.rs)

### Stress inputs

Each row is one UTF-8 request with no span breaks. Times are medians over three runs, pinned to logical CPU 0 for both implementations.

| Input | C++ encode | tiktoken encode |
| --- | ---: | ---: |
| 4 KiB of `a` | 0.44 ms | 0.65 ms |
| 16 KiB of `a` | 2.07 ms | 2.87 ms |
| 64 KiB of `a` | 9.45 ms | 13.24 ms |
| 64 KiB of spaces | 12.18 ms | 17.41 ms |
| 64 KiB of `!` | 9.28 ms | 12.80 ms |
| 64 KiB of `🙂` | 2.59 ms | 3.30 ms |

C++ uses a two-path merge strategy in `mergeTokenIds`: chunks shorter than 128 bytes use the L1-friendly `Part` vector scan, while chunks of 128 bytes or more switch to a `thread_local` 2-way indexed `Slot` array paired with a packed `uint64_t` min-heap (`O(L log L)`), outperforming `tiktoken 0.14.0` across all tested stress spans. [C++ merge implementation](exp/tokenizers/BPE_Tokenizer.cpp#L416), [tiktoken merge implementation](https://github.com/openai/tiktoken/blob/0.14.0/src/lib.rs)

### Memory and hardware counters

Peak process RSS includes input, vocabulary, allocator retention, and Python runtime where applicable. The decode process also holds IDs prepared by an encode before timing. Values are Linux `VmHWM` from the same three-pass run pinned to logical CPU 0.

| Request | C++ encode peak | tiktoken encode peak | C++ decode peak | tiktoken decode peak |
| --- | ---: | ---: | ---: | ---: |
| 1 MB | 19.9 MiB | 68.1 MiB | 19.9 MiB | 76.9 MiB |
| 10 MB | 52.7 MiB | 111.1 MiB | 52.5 MiB | 238.0 MiB |
| 100 MB | 367.6 MiB | 553.7 MiB | 367.6 MiB | 1,851.7 MiB |

Instead of materializing all spans across the full input in one vector, C++ streams pre-tokenized spans in bounded 4,096-entry (`~64 KiB`) `thread_local` batches (`SplitStateMachine::splitBatch`), keeping peak RSS below `tiktoken` at every tested request size including 100 MB and 1 GB. [C++ bounded batch splitter](exp/tokenizers/SplitStateMachine.cpp#L583), [Rust encoder](https://github.com/openai/tiktoken/blob/0.14.0/src/lib.rs)

One separate warmed 10 MB encoding pass on CPU 0 produced these counts. The allocation probe counts calls into the interposed glibc allocation functions on the encoding thread. The CPU counters cover user space and were collected via Linux `perf_event_open`.

| Counter | C++ | tiktoken |
| --- | ---: | ---: |
| Allocation and reallocation calls | 2 | 1,512,080 |
| CPU cycles | 561,746,362 | 3,351,064,760 |
| Hardware cache misses | 300,402 | 782,854 |
| Branch misses | 319,074 | 4,808,087 |

### Concurrency and vocabulary artifacts

- A shared, immutable C++ tokenizer completed **137,028 encode/decode requests per worker configuration** with **0 output discrepancies** at 2, 4, and 8 threads. Its merge scratch buffer is thread local. The GCC ThreadSanitizer build could not link because the installed toolchain lacks `libtsan.so.2.0.0`.
- A newly trained native vocabulary serialized to a 288-byte ABPE v1 file. Reloading preserved ordinary IDs, allowed-special IDs and byte decoding. Saving again reproduced the exact file. A truncated artifact, bad magic, and unsupported version were rejected. The official rank table was imported separately for comparison.
- With the five official special tokens imported, C++ matched tiktoken with all specials allowed and with markers encoded as ordinary text. Their defaults differ. C++ recognizes registered marker strings by default, while tiktoken rejects them unless allowed or explicitly treated as ordinary text.


## Tensor and embedding prototype vs. PyTorch

Early Phase 2 prototypes ([Tensor](exp/tensors/Tensor.h), [Embedding](exp/token_embeddings/Embedding.h)) flatten the 3D FP32 batch tensor into a contiguous `std::vector<float>` and fuse token + positional embedding lookup and addition in a single loop inside `Embedding::buildTensor`.

**Headline comparison vs. PyTorch `2.15.0+cpu` (`torch.inference_mode()`):**
- **Forward pass (1T C++ `-O3 -march=native` vs. 1T PyTorch `nn.Embedding`):** **1.55×–1.87× faster** across all tested shapes (`0.2369 ms` vs. `0.4433 ms` at `B=8, T=256, D=256`; `2.0735 ms` vs. `3.4658 ms` at `B=8, T=512, D=768`).
- **Vs. 4-thread PyTorch on `B=8, T=512, D=768` (`12.0 MiB`):** Single-threaded C++ is **1.22× faster** than 4-thread `nn.Embedding` (`2.07–2.11 ms` vs. `2.54–2.58 ms`) and **1.65×–1.66× faster** than 4-thread `F.embedding`.
- **End-to-end `DataLoader + Embedding` pipeline (`262,144` tokens, 128 batches):** **1.60× faster** than 1-thread PyTorch (`133.15 ms` vs. `213.43 ms`) and **1.23× faster** than 4-thread PyTorch (`164.35 ms`).

Measured on CPU (single-threaded C++ compiled with GCC `-std=c++23` and pinned to logical CPU 0 vs. PyTorch `2.15.0+cpu` comparing `nn.Embedding(V, D)(x) + nn.Embedding(T, D)(pos_ids)` and `F.embedding(x, w_tok) + w_pos[:T]` at `threads=1` and `threads=4`).

### Forward pass (`Embedding::buildTensor`)

| Shape (`B, T, D, V` / output size) | C++ `-O3` (1T) | C++ `-O3 -march=native` (1T) | PyTorch `nn.Embedding` (1T) | PyTorch `nn.Embedding` (4T) | PyTorch `F.embedding` (4T) | Speedup (`-march=native` vs. PyTorch 1T) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=8, T=256, D=256, V=50257` (`2.0 MiB`) | 0.2371 ms (8.64M tok/s) | 0.2369 ms (8.65M tok/s) | 0.4433 ms (4.62M tok/s) | 0.1820 ms (11.25M tok/s) | 0.2683 ms (7.63M tok/s) | **1.87×** |
| `B=8, T=512, D=768, V=50257` (`12.0 MiB`) | 2.0942 ms (1.96M tok/s) | 2.0735 ms (1.98M tok/s) | 3.4658 ms (1.18M tok/s) | 2.5399 ms (1.61M tok/s) | 3.4315 ms (1.19M tok/s) | **1.67×** (1.22× vs. 4T) |
| `B=16, T=1024, D=768, V=50257` (`48.0 MiB`) | 23.2121 ms (0.71M tok/s) | 22.4334 ms (0.73M tok/s) | 34.8551 ms (0.47M tok/s) | 18.5465 ms (0.88M tok/s) | 18.1452 ms (0.90M tok/s) | **1.55×** |
| `B=8, T=512, D=768, V=100277` (`12.0 MiB`) | 2.1262 ms (1.93M tok/s) | 2.1106 ms (1.94M tok/s) | 3.5207 ms (1.16M tok/s) | 2.5833 ms (1.59M tok/s) | 3.5120 ms (1.17M tok/s) | **1.67×** (1.22× vs. 4T) |

- Single-threaded C++ outperforms single-threaded PyTorch by **1.55×–1.87×** across all tested shapes, and outperforms **4-thread** PyTorch `nn.Embedding` by **1.22×** (`1.65×–1.66×` vs. `F.embedding`) on the `B=8, T=512, D=768` (`12.0 MiB`) configurations.
- Fusing token and position lookup avoids Python/dispatcher overhead and the intermediate `(B, T, D)` tensor allocation. Beyond L3 cache (`48.0 MiB`), per-call `flatTensor.resize(size)` and single-threaded DRAM writes trail 4-thread PyTorch (`22.43 ms` vs. `18.15–18.55 ms`); reusable output buffers and multi-threading remain planned Phase 2 optimisations.

### End-to-end pipeline and table initialization

- **Pipeline (`DataLoader + Embedding`, `262,144` tokens, `128` batches, `B=8, T=256, S=256, D=768`):**
  - C++ `-O3` (1T): **150.29 ms** (`1.74M tok/s`)
  - C++ `-O3 -march=native` (1T): **133.15 ms** (`1.97M tok/s`)
  - PyTorch (1T): **213.43 ms** (`1.23M tok/s`) — C++ `-march=native` is **1.60× faster**
  - PyTorch (4T): **164.35 ms** (`1.60M tok/s`) — C++ `-march=native` is **1.23× faster**
- **Embedding table initialization (known gap):**
  - `D=768, V=50257`: C++ `-O3` **537.8 ms**, `-O3 -march=native` **479.1 ms** vs. PyTorch **333.6 ms** (1T) / **328.9 ms** (4T).
  - `D=768, V=100277`: C++ `-O3` **1,061.9 ms**, `-O3 -march=native` **945.1 ms** vs. PyTorch **634.8 ms** (1T) / **645.8 ms** (4T).

*Note: These measurements come from the initial experimental prototypes under `exp/tensors/` and `exp/token_embeddings/` (3D FP32 embedding lookup only; general strides, dtypes, ops, and reusable output buffers are deferred to Phase 2).*

### Maintained test suite

The tests now use GoogleTest through CMake/CTest and pytest, with one test case per source file. The adapter imports ranks through the public tokenizer interface. C++ compilation enforces normal access control.

```bash
cmake -S testing -B testing/build -DCMAKE_BUILD_TYPE=Release
cmake --build testing/build -j 4
ctest --test-dir testing/build --output-on-failure
testing/.venv/bin/python -m pytest testing/python
```

The Unicode parity test reports the three known input mismatches as a failure. Benchmark measurements have their own runner, which prints a table by default and offers `--jsonl` for raw samples. The test layout, dependency installation, offline rank option, and formatting instructions are documented in the testing guide. [Testing guide](testing/README.md)

---
name: c-vs-rul-bench
description: Benchmark the same f64 columnar kernel written in C (intrinsics/auto-vec) and Rul (.rls), producing comparable timings on any host.
---

# C vs Rul Benchmark

Compares identical numeric kernels across C and the Rul (`.rl`) language.

## Kernel

Both implementations compute, over a flat `f64` column of length N:

```text
sum += (x > 100.0) ? x * x : 0.0
```

- C (`main.c`): hand-written AVX2 (x86) or NEON (ARM) intrinsics kernel,
  plus a `-O3 -ffast-math` auto-vectorized scalar variant
  (`-DRUL_BENCH_NO_INTRINSICS`).
- Rul (`main.rls`): 7-node `.rls` SSA-DAG — `ArenaInput` -> `CmpGt` ->
  `Mul` -> `SelectZero` -> `ReduceSum` -> `AssertContract`, `f64x8` lane,
  `pol=simd`.

Both read the same file: `data/arena_0.bin` = N little-endian f64 values.

## Files

| File | Purpose |
|---|---|
| `main.rls` | Rul program (source of truth for the kernel semantics) |
| `main.c` | C program, same math; `bench_intrinsics` and `bench_autovec` |
| `gen_data.py` | Generates `data/arena_0.bin` (deterministic, ~80% pass filter) |
| `bench.sh` | Orchestrates build + timing + summary |

## Running

```bash
./bench.sh [N] [C_ITERS] [RUL_ROUNDS]
```

Defaults: N=8,388,608 (64 MiB), C_ITERS=7, RUL_ROUNDS=5.

Prereqs: `python3`, a C compiler (`cc`), and the `rul` toolchain.
`bench.sh` auto-discovers `rul` in this order: `$RUL_BIN`,
`../rul/target/release/rul`, `PATH`, else `cargo build --release --bin rul`
inside `../rul`.

## Interpreting results

The summary reports:

- `C-intrinsics` / `C-auto-vec` — best-of-N wall time of the compute loop
  (file is read once, excluded from timing).
- `Rul-T2` — best `ExecNs` per `ExecPolicy` from `rul autotune`
  (`AutoL1Tile`, `SimdStream`, `MultiCore`), min over RUL_ROUNDS.
  This measures the in-process Tier-2 fused engine, not the AOT binary.
- `Rul-AOT` — only on Linux: `rul build` produces a standalone ELF64;
  the script times it directly.

Correctness: all implementations must print the same `result=` value
(currently `6.9236808061e+11`). Cross-check Rul with `rul trace main.rls`
and `rul run --tier0 main.rls`.

## Platform caveat

`rul build` / `rul run` emit Linux ELF64 binaries only (no Mach-O/PE
backend yet). On macOS the ELF cannot exec, so `bench.sh` reports Tier-2
engine timings via `rul autotune` instead. On Linux it additionally times
the native AOT ELF and prints `speedup C-intrinsics/Rul-AOT`.

When changing the kernel, keep `main.rls`, `main.c`, and the threshold
`100.0` in sync — the Rul `ConstF64` node and the C constant are
independent literals.

# PR #3484 (`gemma4/moe-mlp-stream-fork`) Raw `basalt-bench` ABBA Evidence

Fresh matched `A1 / B1 / B2 / A2` runs comparing the exact PR #3484 head against its `main` merge parent:

- **Baseline (`A`)**: `313e289439f9bcc60fe0eb03a5d9c71581c76e8c` (`94fe2f7ba^2`, exact `main` merge parent)
- **Candidate (`B`)**: `94fe2f7ba386b558a067ff9df30027f61725dd81` (PR #3484 head; diff vs `A` is solely the 5 files in `src/models/gemma4/`)
- **Build**: `-DBASALT_MODELS=gemma4 -DCMAKE_BUILD_TYPE=Release -DWERROR=ON` (CUDA 13.5, GCC 16.2.1, Linux x86-64); `src/program/bench_*.cpp` is identical between `A` and `B`.
- **Hardware**: NVIDIA GeForce RTX 5090 Laptop GPU (24 GB, SM120, enforced power limit `175 W`, recorded in every `bench.json`)
- **Model**: `Gemma-4-26B-A4B-it-NVFP4-F8.basalt` (`--kv fp8`, `--max-context 65536`, `--seed 1`)

## Directory Layout

Each `<suite>/<arm>/` directory contains:
- `bench.json` — raw `basalt-bench -o json` stdout
- `bench_stderr.log` — raw `basalt-bench` progress output
- `logs/engine.log` — raw engine stderr log with exact VRAM/RAM expert tier placement and `TIER final` lookup summary
- `logs/draft.log` — raw per-window draft/verify log

## Exact Command Lines

- **`full_spec0`**:
  `basalt-bench --engine <bin> --model Gemma-4-26B-A4B-it-NVFP4-F8.basalt --fixtures data/bench/gemma4 -o json --logs <dir> -t conv,struct,prose --seed 1 -- --gpu 0 --max-context 65536 --kv fp8 --spec 0`
- **`full_default`**:
  `basalt-bench --engine <bin> --model Gemma-4-26B-A4B-it-NVFP4-F8.basalt --fixtures data/bench/gemma4 -o json --logs <dir> -p 16384,32768 -t conv,struct,prose --seed 1 -- --gpu 0 --max-context 65536 --kv fp8`
- **`partial_default`**:
  `basalt-bench --engine <bin> --model Gemma-4-26B-A4B-it-NVFP4-F8.basalt --fixtures data/bench/gemma4 -o json --logs <dir> -p 16384 -t conv,struct,prose --seed 1 -- --gpu 0 --max-context 65536 --kv fp8 --expert-cache 2400 --diag-tier-frozen`
- **`partial_spec0`**:
  `basalt-bench --engine <bin> --model Gemma-4-26B-A4B-it-NVFP4-F8.basalt --fixtures data/bench/gemma4 -o json --logs <dir> -t conv --seed 1 -- --gpu 0 --max-context 65536 --kv fp8 --spec 0 --expert-cache 2400 --diag-tier-frozen`

## Actual Expert Placement (Identical Across All 4 Arms per Suite)

- **Full residency (`full_spec0`, `full_default`)**:
  `VRAM expert tier 11.97 GiB, 128 of 128 experts per layer (100%)`, `RAM expert tier 0.0 GiB (0 of 128 experts per layer)`, `expert_slots=3840`, `ram_experts_mib=0`, `spill_experts=0`.
- **Partial residency (`partial_default`, `partial_spec0`)**:
  `VRAM expert tier 7.48 GiB, 80 of 128 experts per layer (62%)`, `RAM expert tier 4.5 GiB (48 of 128 experts per layer)`, `expert_slots=2400`, `ram_experts_mib=4689`, `spill_experts=0`, `--diag-tier-frozen` (`promoted 0, dropped 0`).

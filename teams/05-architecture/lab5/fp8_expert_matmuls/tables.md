### Runs

`cuda_graph xN`: each arm captured in its own CUDA graph and replayed in N interleaved rounds; `profiler x1`: the profiler's sum of kernel durations (an earlier method; it leaves out the GPU's own gaps between kernels, which favours arms with many kernels).

| file | GPU | torch | CUDA | torchao | triton | driver, clocks, power, temperature at the first start | processes | bench time | GPU time of GEMM / linear rows |
|---|---|---|---|---|---|---|---:|---:|---|
| `class-a-final-20261129-135107.jsonl` | one cloud GPU (class A), dynamic compile | 2.14.1+cu130 | 13.0 | 0.18.0 | 3.8.0 | 620.70.06, 345 MHz, 1980 MHz, 67.70 W, 700.00 W, 24.22 | 8 | 1887 s | cuda_graph x3 / cuda_graph x3 |
| `class-a-static-20261129-162928.jsonl` | one cloud GPU (class A), static compile, fresh process per M | 2.14.1+cu130 | 13.0 | 0.18.0 | 3.8.0 | 620.70.06, 345 MHz, 1980 MHz, 71.62 W, 700.00 W, 28.88 | 37 | 2312 s | - / cuda_graph x3 |

### What runs on each GPU

| GPU | arm | GEMM rows ok / failed | linear rows ok / failed | first error |
|---|---|---|---|---|
| one cloud GPU (class A), dynamic compile | bf16 | 342 / 0 | 114 / 0 |  |
| one cloud GPU (class A), dynamic compile | fp8_tensor | 684 / 0 | 114 / 0 |  |
| one cloud GPU (class A), dynamic compile | fp8_row | 684 / 0 | 114 / 0 |  |
| one cloud GPU (class A), dynamic compile | fp8_block | 342 / 0 | 114 / 0 |  |
| one cloud GPU (class A), dynamic compile | fp8_block_triton | 342 / 0 | 114 / 0 |  |
| one cloud GPU (class A), static compile, fresh process per M | bf16 | 0 / 0 | 74 / 0 |  |
| one cloud GPU (class A), static compile, fresh process per M | fp8_tensor | 0 / 0 | 74 / 0 |  |
| one cloud GPU (class A), static compile, fresh process per M | fp8_row | 0 / 0 | 74 / 0 |  |
| one cloud GPU (class A), static compile, fresh process per M | fp8_block | 0 / 0 | 74 / 0 |  |
| one cloud GPU (class A), static compile, fresh process per M | fp8_block_triton | 0 / 0 | 74 / 0 |  |

### One whole expert (2 x up + down), forward + backward, every cast: fp8 speedup over bf16 (GPU time)

| GPU | shape | arm | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 | fp8 wins (> 1.05x) from M |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | fp8_tensor | 0.30 (0.29-0.31) | 0.29 (0.28-0.29) | 0.27 (0.26-0.27) | 0.23 (0.23-0.23) | 0.20 (0.20-0.20) | 0.14 (0.14-0.14) | 0.12 (0.12-0.12) | 0.11 (0.11-0.11) | not within 16384 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | fp8_row | 0.30 (0.29-0.30) | 0.30 (0.30-0.30) | 0.30 (0.30-0.30) | 0.29 (0.29-0.29) | 0.26 (0.26-0.26) | 0.21 (0.21-0.22) | 0.17 (0.17-0.17) | 0.17 (0.16-0.17) | not within 16384 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | fp8_block | 0.37 (0.36-0.38) | 0.37 (0.37-0.38) | 0.39 (0.39-0.39) | 0.40 (0.39-0.40) | 0.40 (0.40-0.41) | 0.40 (0.39-0.40) | 0.41 (0.41-0.41) | 0.40 (0.39-0.41) | not within 16384 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | fp8_block_triton | 0.44 (0.44-0.45) | 0.45 (0.44-0.45) | 0.44 (0.44-0.45) | 0.41 (0.41-0.41) | 0.38 (0.38-0.38) | 0.33 (0.32-0.33) | 0.28 (0.28-0.28) | 0.24 (0.23-0.24) | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | fp8_tensor | 0.35 (0.34-0.35) | 0.34 (0.34-0.34) | 0.34 (0.34-0.35) | 0.33 (0.32-0.33) | 0.27 (0.27-0.27) | 0.26 (0.26-0.26) | 0.28 (0.28-0.28) | 0.28 (0.28-0.28) | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | fp8_row | 0.28 (0.28-0.28) | 0.29 (0.29-0.29) | 0.31 (0.31-0.32) | 0.33 (0.32-0.33) | 0.31 (0.31-0.31) | 0.24 (0.24-0.24) | 0.25 (0.25-0.25) | 0.25 (0.25-0.25) | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | fp8_block | 0.40 (0.40-0.40) | 0.43 (0.42-0.43) | 0.48 (0.48-0.49) | 0.54 (0.53-0.54) | 0.58 (0.57-0.58) | 0.61 (0.60-0.61) | 0.69 (0.68-0.70) | 0.74 (0.72-0.74) | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | fp8_block_triton | 0.43 (0.43-0.44) | 0.45 (0.45-0.45) | 0.49 (0.49-0.50) | 0.48 (0.46-0.48) | 0.48 (0.48-0.48) | 0.45 (0.44-0.45) | 0.46 (0.45-0.46) | 0.43 (0.43-0.43) | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | fp8_tensor | 0.37 (0.37-0.37) | 0.36 (0.36-0.36) | 0.36 (0.36-0.37) | 0.35 (0.35-0.35) | 0.32 (0.32-0.32) | 0.33 (0.33-0.33) | 0.34 (0.34-0.34) | 0.35 (0.35-0.35) | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | fp8_row | 0.28 (0.28-0.28) | 0.29 (0.29-0.29) | 0.30 (0.30-0.30) | 0.32 (0.32-0.33) | 0.19 (0.19-0.19) | 0.19 (0.19-0.19) | 0.20 (0.20-0.20) | 0.20 (0.20-0.20) | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | fp8_block | 0.41 (0.41-0.41) | 0.42 (0.42-0.43) | 0.46 (0.45-0.46) | 0.50 (0.49-0.50) | 0.51 (0.51-0.51) | 0.53 (0.52-0.53) | 0.57 (0.57-0.57) | 0.59 (0.59-0.59) | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | fp8_block_triton | 0.42 (0.41-0.42) | 0.41 (0.41-0.41) | 0.43 (0.43-0.43) | 0.43 (0.43-0.44) | 0.39 (0.38-0.39) | 0.36 (0.36-0.36) | 0.36 (0.36-0.36) | 0.35 (0.35-0.35) | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | fp8_tensor | 0.38 (0.38-0.38) | 0.38 (0.38-0.38) | 0.38 (0.37-0.38) | 0.36 (0.35-0.36) | 0.37 (0.37-0.37) | 0.38 (0.38-0.38) | 0.39 (0.39-0.39) | 0.40 (0.40-0.40) | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | fp8_row | 0.27 (0.27-0.27) | 0.29 (0.28-0.29) | 0.30 (0.30-0.31) | 0.32 (0.32-0.33) | 0.20 (0.20-0.21) | 0.20 (0.20-0.20) | 0.21 (0.21-0.21) | 0.20 (0.20-0.20) | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | fp8_block | 0.42 (0.42-0.42) | 0.45 (0.45-0.46) | 0.50 (0.49-0.50) | 0.55 (0.55-0.56) | 0.63 (0.63-0.64) | 0.66 (0.65-0.66) | 0.72 (0.71-0.73) | 0.73 (0.73-0.73) | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | fp8_block_triton | 0.41 (0.41-0.41) | 0.42 (0.42-0.43) | 0.44 (0.43-0.44) | 0.45 (0.45-0.46) | 0.45 (0.45-0.45) | 0.41 (0.41-0.41) | 0.43 (0.43-0.43) | 0.42 (0.42-0.42) | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | fp8_tensor | 0.37 (0.37-0.37) | 0.40 (0.39-0.40) | 0.44 (0.43-0.44) | 0.41 (0.40-0.41) | 0.43 (0.43-0.44) | 0.46 (0.46-0.47) | 0.49 (0.49-0.49) | 0.51 (0.51-0.51) | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | fp8_row | 0.24 (0.24-0.24) | 0.27 (0.27-0.27) | 0.33 (0.33-0.33) | 0.35 (0.35-0.36) | 0.27 (0.27-0.28) | 0.29 (0.28-0.29) | 0.31 (0.31-0.31) | 0.32 (0.32-0.32) | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | fp8_block | 0.43 (0.43-0.43) | 0.48 (0.48-0.49) | 0.60 (0.59-0.60) | 0.64 (0.64-0.64) | 0.69 (0.68-0.69) | 0.78 (0.76-0.78) | 0.84 (0.84-0.85) | 0.87 (0.86-0.87) | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | fp8_block_triton | 0.41 (0.41-0.41) | 0.45 (0.45-0.45) | 0.52 (0.51-0.52) | 0.49 (0.49-0.49) | 0.47 (0.47-0.47) | 0.46 (0.46-0.47) | 0.45 (0.44-0.45) | 0.43 (0.43-0.43) | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | fp8_tensor | 0.40 (0.39-0.40) | 0.40 (0.40-0.40) | 0.43 (0.43-0.44) | 0.45 (0.45-0.45) | 0.50 (0.49-0.50) | 0.54 (0.54-0.55) | 0.58 (0.58-0.58) | 0.60 (0.60-0.60) | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | fp8_row | 0.24 (0.24-0.25) | 0.26 (0.26-0.26) | 0.32 (0.32-0.32) | 0.37 (0.37-0.37) | 0.29 (0.29-0.29) | 0.30 (0.30-0.30) | 0.34 (0.34-0.34) | 0.35 (0.34-0.35) | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | fp8_block | 0.47 (0.47-0.47) | 0.51 (0.50-0.51) | 0.59 (0.59-0.60) | 0.66 (0.66-0.67) | 0.72 (0.71-0.73) | 0.83 (0.82-0.84) | 0.88 (0.88-0.88) | 0.91 (0.91-0.91) | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | fp8_block_triton | 0.43 (0.42-0.43) | 0.45 (0.45-0.45) | 0.48 (0.48-0.48) | 0.49 (0.49-0.50) | 0.47 (0.47-0.48) | 0.49 (0.49-0.50) | 0.48 (0.48-0.48) | 0.47 (0.47-0.47) | not within 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | fp8_tensor | 0.45 (0.45-0.46) | 0.53 (0.53-0.54) | 0.57 (0.57-0.58) | 0.66 (0.66-0.66) | 0.80 (0.80-0.80) | 0.88 (0.88-0.88) | 0.94 (0.93-0.94) | 1.12 (1.00-1.13) | 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | fp8_row | 0.26 (0.25-0.26) | 0.31 (0.31-0.32) | 0.37 (0.37-0.37) | 0.32 (0.32-0.33) | 0.38 (0.38-0.38) | 0.40 (0.40-0.40) | 0.44 (0.44-0.44) | 0.52 (0.48-0.53) | not within 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | fp8_block | 0.54 (0.52-0.54) | 0.65 (0.64-0.65) | 0.71 (0.69-0.71) | 0.83 (0.81-0.83) | 0.99 (0.97-0.99) | 1.049 (1.05-1.05) | 1.11 (1.10-1.11) | 1.28 (1.16-1.30) | 8192 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | fp8_block_triton | 0.40 (0.39-0.40) | 0.46 (0.45-0.46) | 0.48 (0.47-0.48) | 0.53 (0.53-0.53) | 0.55 (0.55-0.55) | 0.54 (0.54-0.54) | 0.55 (0.55-0.55) | 0.57 (0.52-0.57) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | fp8_tensor | - | - | 0.37 (0.37-0.37) | - | 0.39 (0.38-0.39) | 0.50 (0.49-0.51) | 0.56 (0.56-0.56) | 0.62 (0.62-0.63) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | fp8_row | - | - | 0.29 (0.28-0.29) | - | 0.30 (0.30-0.31) | 0.32 (0.32-0.32) | 0.34 (0.33-0.34) | 0.36 (0.36-0.37) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | fp8_block | - | - | 0.40 (0.40-0.40) | - | 0.45 (0.45-0.47) | 0.58 (0.58-0.58) | 0.62 (0.60-0.62) | 0.65 (0.62-0.65) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | fp8_block_triton | - | - | 0.45 (0.45-0.45) | - | 0.43 (0.44-0.44) | 0.43 (0.43-0.43) | 0.43 (0.42-0.43) | 0.35 (0.34-0.35) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | fp8_tensor | - | - | 0.46 (0.46-0.46) | - | 0.58 (0.56-0.58) | 0.67 (0.67-0.69) | 0.81 (0.80-0.84) | 0.88 (0.87-0.89) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | fp8_row | - | - | 0.29 (0.29-0.29) | - | 0.36 (0.36-0.36) | 0.40 (0.39-0.40) | 0.45 (0.45-0.45) | 0.47 (0.47-0.47) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | fp8_block | - | - | 0.50 (0.50-0.50) | - | 0.64 (0.64-0.64) | 0.68 (0.67-0.69) | 0.79 (0.76-0.80) | 0.86 (0.84-0.86) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | fp8_block_triton | - | - | 0.50 (0.50-0.51) | - | 0.55 (0.55-0.55) | 0.53 (0.52-0.53) | 0.54 (0.53-0.54) | 0.51 (0.51-0.51) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | fp8_tensor | - | - | 0.48 (0.47-0.48) | - | 0.61 (0.60-0.63) | 0.72 (0.71-0.73) | 0.82 (0.81-0.82) | 0.89 (0.89-0.89) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | fp8_row | - | - | 0.28 (0.27-0.28) | - | 0.38 (0.38-0.38) | 0.41 (0.41-0.41) | 0.44 (0.44-0.44) | 0.46 (0.46-0.46) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | fp8_block | - | - | 0.49 (0.49-0.49) | - | 0.65 (0.64-0.65) | 0.68 (0.66-0.68) | 0.76 (0.75-0.76) | 0.80 (0.79-0.80) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | fp8_block_triton | - | - | 0.46 (0.46-0.46) | - | 0.46 (0.46-0.47) | 0.44 (0.44-0.44) | 0.44 (0.44-0.45) | 0.45 (0.45-0.45) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | fp8_tensor | - | - | 0.50 (0.49-0.50) | - | 0.65 (0.64-0.66) | 0.74 (0.74-0.76) | 0.83 (0.82-0.83) | 0.88 (0.86-0.88) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | fp8_row | - | - | 0.27 (0.26-0.27) | - | 0.40 (0.39-0.40) | 0.39 (0.39-0.39) | 0.44 (0.44-0.44) | 0.45 (0.45-0.45) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | fp8_block | - | - | 0.52 (0.51-0.52) | - | 0.69 (0.68-0.69) | 0.71 (0.69-0.71) | 0.80 (0.79-0.80) | 0.82 (0.81-0.82) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | fp8_block_triton | - | - | 0.47 (0.46-0.47) | - | 0.48 (0.48-0.48) | 0.44 (0.44-0.45) | 0.47 (0.46-0.47) | 0.48 (0.47-0.48) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | fp8_tensor | - | - | 0.55 (0.54-0.57) | - | 0.73 (0.72-0.74) | 0.89 (0.88-0.90) | 1.00 (1.00-1.02) | 1.076 (1.07-1.08) | 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | fp8_row | - | - | 0.31 (0.31-0.31) | - | 0.46 (0.46-0.46) | 0.54 (0.54-0.55) | 0.59 (0.59-0.59) | 0.63 (0.61-0.63) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | fp8_block | - | - | 0.60 (0.60-0.61) | - | 0.77 (0.76-0.77) | 0.86 (0.83-0.87) | 0.95 (0.94-0.95) | 0.98 (0.98-0.98) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | fp8_block_triton | - | - | 0.53 (0.53-0.54) | - | 0.49 (0.49-0.50) | 0.52 (0.52-0.52) | 0.50 (0.50-0.51) | 0.49 (0.49-0.49) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | fp8_tensor | - | - | 0.51 (0.51-0.53) | - | 0.77 (0.76-0.78) | 0.93 (0.93-0.95) | 1.053 (1.04-1.05) | 1.12 (1.11-1.14) | 8192 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | fp8_row | - | - | 0.28 (0.28-0.29) | - | 0.47 (0.47-0.48) | 0.55 (0.55-0.55) | 0.61 (0.61-0.61) | 0.66 (0.64-0.66) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | fp8_block | - | - | 0.62 (0.61-0.62) | - | 0.80 (0.77-0.80) | 0.95 (0.92-0.95) | 1.020 (1.01-1.02) | 1.057 (1.05-1.06) | 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | fp8_block_triton | - | - | 0.51 (0.50-0.51) | - | 0.52 (0.52-0.52) | 0.54 (0.54-0.55) | 0.56 (0.56-0.56) | 0.54 (0.54-0.54) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | fp8_tensor | - | - | 0.63 (0.63-0.64) | - | 0.99 (0.97-1.00) | 1.13 (1.10-1.13) | 1.22 (1.19-1.24) | 1.32 (1.30-1.43) | 4096 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | fp8_row | - | - | 0.34 (0.33-0.34) | - | 0.59 (0.58-0.60) | 0.66 (0.62-0.66) | 0.73 (0.72-0.73) | 0.79 (0.78-0.85) | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | fp8_block | - | - | 0.74 (0.71-0.74) | - | 1.023 (1.00-1.04) | 1.087 (1.08-1.10) | 1.15 (1.15-1.15) | 1.18 (1.17-1.28) | 4096 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | fp8_block_triton | - | - | 0.49 (0.48-0.49) | - | 0.57 (0.57-0.57) | 0.58 (0.58-0.58) | 0.59 (0.58-0.59) | 0.56 (0.56-0.61) | not within 16384 |

### One whole expert, GEMMs only (operands already in fp8, use_fast_accum as torchao runs them): fp8 speedup over bf16 (GPU time)

| GPU | shape | arm | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 | fp8 wins (> 1.05x) from M |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | fp8_tensor | 1.026 (1.02-1.05) | 1.033 (1.03-1.04) | 1.031 (1.02-1.04) | 1.047 (1.03-1.06) | 1.12 (1.12-1.12) | 1.20 (1.19-1.21) | 1.29 (1.28-1.29) | 1.32 (1.31-1.33) | 2048 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | fp8_row | 0.74 (0.74-0.75) | 0.74 (0.73-0.74) | 0.77 (0.76-0.79) | 0.79 (0.79-0.79) | 0.89 (0.89-0.89) | 0.94 (0.93-0.94) | 0.95 (0.95-0.96) | 0.95 (0.95-0.95) | not within 16384 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | fp8_block | 0.69 (0.68-0.70) | 0.71 (0.71-0.72) | 0.74 (0.74-0.76) | 0.79 (0.79-0.79) | 0.93 (0.93-0.93) | 1.013 (1.00-1.02) | 1.069 (1.06-1.07) | 1.12 (1.12-1.12) | 8192 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | fp8_block_triton | 0.97 (0.96-0.98) | 0.95 (0.94-0.96) | 0.94 (0.94-0.96) | 0.85 (0.85-0.85) | 0.82 (0.82-0.83) | 0.70 (0.69-0.70) | 0.65 (0.64-0.66) | 0.56 (0.55-0.60) | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | fp8_tensor | 1.11 (1.10-1.12) | 1.12 (1.11-1.12) | 1.14 (1.14-1.16) | 1.24 (1.24-1.28) | 1.39 (1.38-1.40) | 1.37 (1.36-1.38) | 1.58 (1.58-1.59) | 1.67 (1.67-1.69) | 128 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | fp8_row | 0.76 (0.76-0.76) | 0.78 (0.78-0.78) | 0.92 (0.91-0.92) | 1.054 (1.05-1.07) | 1.28 (1.27-1.29) | 1.25 (1.25-1.26) | 1.52 (1.52-1.52) | 1.64 (1.63-1.65) | 1024 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | fp8_block | 0.68 (0.69-0.69) | 0.71 (0.71-0.72) | 0.81 (0.81-0.82) | 0.92 (0.92-0.95) | 1.095 (1.08-1.10) | 1.044 (1.04-1.05) | 1.27 (1.27-1.28) | 1.36 (1.35-1.38) | 8192 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | fp8_block_triton | 0.79 (0.78-0.79) | 0.80 (0.79-0.80) | 0.84 (0.84-0.85) | 0.73 (0.73-0.75) | 0.77 (0.76-0.78) | 0.68 (0.68-0.68) | 0.71 (0.71-0.71) | 0.60 (0.59-0.60) | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | fp8_tensor | 1.15 (1.13-1.16) | 1.15 (1.14-1.15) | 1.18 (1.16-1.18) | 1.33 (1.31-1.36) | 1.41 (1.41-1.42) | 1.53 (1.51-1.53) | 1.59 (1.59-1.59) | 1.67 (1.67-1.67) | 128 |
| one cloud GPU (class A), dynamic compile | A1-design | fp8_row | 0.74 (0.73-0.75) | 0.76 (0.75-0.76) | 0.87 (0.86-0.87) | 1.028 (1.02-1.03) | 1.14 (1.13-1.16) | 1.24 (1.23-1.24) | 1.34 (1.34-1.35) | 1.37 (1.37-1.40) | 2048 |
| one cloud GPU (class A), dynamic compile | A1-design | fp8_block | 0.68 (0.67-0.68) | 0.71 (0.70-0.71) | 0.80 (0.79-0.80) | 0.92 (0.91-0.92) | 1.020 (1.01-1.03) | 1.074 (1.06-1.08) | 1.16 (1.16-1.17) | 1.20 (1.20-1.22) | 4096 |
| one cloud GPU (class A), dynamic compile | A1-design | fp8_block_triton | 0.74 (0.73-0.74) | 0.71 (0.70-0.71) | 0.74 (0.73-0.74) | 0.73 (0.72-0.73) | 0.63 (0.63-0.64) | 0.57 (0.57-0.57) | 0.55 (0.55-0.55) | 0.51 (0.51-0.51) | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | fp8_tensor | 1.15 (1.16-1.17) | 1.16 (1.15-1.17) | 1.22 (1.21-1.22) | 1.34 (1.32-1.35) | 1.40 (1.40-1.40) | 1.54 (1.52-1.54) | 1.61 (1.61-1.64) | 1.62 (1.63-1.64) | 128 |
| one cloud GPU (class A), dynamic compile | B3-design | fp8_row | 0.73 (0.72-0.74) | 0.80 (0.79-0.80) | 0.94 (0.92-0.94) | 1.12 (1.11-1.12) | 1.25 (1.25-1.25) | 1.36 (1.35-1.37) | 1.45 (1.45-1.48) | 1.50 (1.50-1.52) | 1024 |
| one cloud GPU (class A), dynamic compile | B3-design | fp8_block | 0.66 (0.66-0.67) | 0.72 (0.72-0.72) | 0.83 (0.83-0.83) | 0.96 (0.95-0.96) | 1.055 (1.05-1.07) | 1.14 (1.14-1.15) | 1.25 (1.24-1.27) | 1.27 (1.27-1.30) | 2048 |
| one cloud GPU (class A), dynamic compile | B3-design | fp8_block_triton | 0.68 (0.67-0.69) | 0.70 (0.69-0.70) | 0.69 (0.68-0.69) | 0.70 (0.70-0.70) | 0.64 (0.64-0.64) | 0.59 (0.59-0.59) | 0.58 (0.58-0.59) | 0.56 (0.55-0.58) | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | fp8_tensor | 1.00 (0.99-1.00) | 1.22 (1.21-1.23) | 1.34 (1.33-1.34) | 1.43 (1.42-1.43) | 1.54 (1.52-1.54) | 1.62 (1.62-1.62) | 1.68 (1.68-1.73) | 1.72 (1.72-1.77) | 256 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | fp8_row | 0.70 (0.69-0.72) | 0.81 (0.81-0.81) | 1.00 (0.99-1.01) | 1.12 (1.12-1.13) | 1.29 (1.28-1.29) | 1.45 (1.45-1.46) | 1.52 (1.52-1.62) | 1.54 (1.54-1.59) | 1024 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | fp8_block | 0.73 (0.72-0.74) | 0.82 (0.81-0.82) | 0.98 (0.98-0.98) | 1.053 (1.05-1.06) | 1.16 (1.13-1.16) | 1.29 (1.28-1.29) | 1.34 (1.34-1.43) | 1.36 (1.36-1.41) | 1024 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | fp8_block_triton | 0.72 (0.72-0.73) | 0.75 (0.75-0.75) | 0.78 (0.78-0.78) | 0.68 (0.68-0.68) | 0.66 (0.65-0.66) | 0.64 (0.64-0.65) | 0.58 (0.58-0.61) | 0.53 (0.53-0.55) | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | fp8_tensor | 1.085 (1.08-1.10) | 1.12 (1.12-1.13) | 1.25 (1.24-1.26) | 1.42 (1.41-1.42) | 1.54 (1.53-1.54) | 1.65 (1.65-1.66) | 1.70 (1.70-1.76) | 1.75 (1.75-1.79) | 128 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | fp8_row | 0.75 (0.75-0.75) | 0.86 (0.86-0.87) | 1.11 (1.11-1.11) | 1.33 (1.30-1.33) | 1.42 (1.42-1.43) | 1.60 (1.60-1.62) | 1.63 (1.63-1.74) | 1.68 (1.69-1.74) | 512 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | fp8_block | 0.75 (0.75-0.76) | 0.84 (0.84-0.85) | 1.043 (1.04-1.05) | 1.19 (1.18-1.19) | 1.23 (1.23-1.25) | 1.39 (1.39-1.42) | 1.42 (1.42-1.52) | 1.45 (1.46-1.50) | 1024 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | fp8_block_triton | 0.71 (0.71-0.71) | 0.74 (0.74-0.75) | 0.76 (0.76-0.76) | 0.72 (0.71-0.72) | 0.67 (0.67-0.67) | 0.66 (0.66-0.67) | 0.62 (0.62-0.66) | 0.58 (0.58-0.60) | not within 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | fp8_tensor | 1.27 (1.26-1.28) | 1.40 (1.38-1.40) | 1.48 (1.47-1.49) | 1.58 (1.58-1.58) | 1.68 (1.68-1.69) | 1.73 (1.73-1.76) | 1.76 (1.75-1.78) | 1.78 (1.76-1.79) | 128 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | fp8_row | 0.87 (0.86-0.87) | 1.049 (1.04-1.05) | 1.28 (1.28-1.30) | 1.51 (1.51-1.53) | 1.62 (1.62-1.67) | 1.64 (1.64-1.69) | 1.70 (1.70-1.70) | 1.75 (1.74-1.76) | 512 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | fp8_block | 0.85 (0.84-0.85) | 1.022 (1.02-1.02) | 1.18 (1.17-1.20) | 1.32 (1.32-1.33) | 1.39 (1.39-1.43) | 1.45 (1.45-1.49) | 1.47 (1.46-1.48) | 1.44 (1.41-1.47) | 512 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | fp8_block_triton | 0.72 (0.72-0.73) | 0.71 (0.71-0.72) | 0.70 (0.69-0.70) | 0.66 (0.66-0.66) | 0.64 (0.64-0.66) | 0.64 (0.63-0.65) | 0.62 (0.61-0.63) | 0.54 (0.54-0.55) | not within 16384 |

### One whole expert, GEMMs only, use_fast_accum off everywhere

| GPU | shape | arm | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 | fp8 wins (> 1.05x) from M |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | fp8_tensor | 1.026 (1.02-1.04) | 1.033 (1.03-1.04) | 1.013 (1.00-1.02) | 1.031 (1.03-1.04) | 1.11 (1.10-1.11) | 1.17 (1.16-1.17) | 1.21 (1.21-1.22) | 1.29 (1.28-1.29) | 2048 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | fp8_row | 0.74 (0.73-0.75) | 0.74 (0.74-0.74) | 0.76 (0.76-0.78) | 0.78 (0.78-0.79) | 0.89 (0.88-0.89) | 0.93 (0.93-0.93) | 0.94 (0.93-0.95) | 0.94 (0.94-0.95) | not within 16384 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | fp8_block | 0.69 (0.68-0.70) | 0.71 (0.71-0.72) | 0.74 (0.74-0.76) | 0.79 (0.79-0.79) | 0.93 (0.93-0.93) | 1.013 (1.00-1.02) | 1.069 (1.06-1.07) | 1.12 (1.12-1.12) | 8192 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | fp8_block_triton | 0.97 (0.96-0.98) | 0.95 (0.94-0.96) | 0.94 (0.94-0.96) | 0.85 (0.85-0.85) | 0.82 (0.82-0.83) | 0.70 (0.69-0.70) | 0.65 (0.64-0.66) | 0.56 (0.55-0.60) | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | fp8_tensor | 1.11 (1.11-1.11) | 1.10 (1.10-1.11) | 1.12 (1.12-1.13) | 1.22 (1.21-1.25) | 1.37 (1.37-1.38) | 1.32 (1.32-1.32) | 1.54 (1.53-1.54) | 1.63 (1.63-1.65) | 128 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | fp8_row | 0.75 (0.75-0.75) | 0.79 (0.78-0.79) | 0.91 (0.91-0.92) | 1.042 (1.05-1.05) | 1.26 (1.25-1.27) | 1.22 (1.21-1.23) | 1.48 (1.47-1.48) | 1.57 (1.57-1.59) | 2048 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | fp8_block | 0.68 (0.69-0.69) | 0.71 (0.71-0.72) | 0.81 (0.81-0.82) | 0.92 (0.92-0.95) | 1.095 (1.08-1.10) | 1.044 (1.04-1.05) | 1.27 (1.27-1.28) | 1.36 (1.35-1.38) | 8192 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | fp8_block_triton | 0.79 (0.78-0.79) | 0.80 (0.79-0.80) | 0.84 (0.84-0.85) | 0.73 (0.73-0.75) | 0.77 (0.76-0.78) | 0.68 (0.68-0.68) | 0.71 (0.71-0.71) | 0.60 (0.59-0.60) | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | fp8_tensor | 1.14 (1.12-1.15) | 1.13 (1.13-1.13) | 1.17 (1.16-1.18) | 1.30 (1.29-1.30) | 1.38 (1.37-1.38) | 1.50 (1.49-1.51) | 1.55 (1.54-1.55) | 1.64 (1.64-1.67) | 128 |
| one cloud GPU (class A), dynamic compile | A1-design | fp8_row | 0.74 (0.73-0.74) | 0.76 (0.76-0.76) | 0.86 (0.85-0.87) | 1.014 (1.01-1.02) | 1.13 (1.12-1.15) | 1.21 (1.20-1.22) | 1.30 (1.30-1.31) | 1.32 (1.32-1.34) | 2048 |
| one cloud GPU (class A), dynamic compile | A1-design | fp8_block | 0.68 (0.67-0.68) | 0.71 (0.70-0.71) | 0.80 (0.79-0.80) | 0.92 (0.91-0.92) | 1.020 (1.01-1.03) | 1.074 (1.06-1.08) | 1.16 (1.16-1.17) | 1.20 (1.20-1.22) | 4096 |
| one cloud GPU (class A), dynamic compile | A1-design | fp8_block_triton | 0.74 (0.73-0.74) | 0.71 (0.70-0.71) | 0.74 (0.73-0.74) | 0.73 (0.72-0.73) | 0.63 (0.63-0.64) | 0.57 (0.57-0.57) | 0.55 (0.55-0.55) | 0.51 (0.51-0.51) | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | fp8_tensor | 1.15 (1.14-1.16) | 1.15 (1.15-1.16) | 1.19 (1.18-1.19) | 1.31 (1.30-1.32) | 1.37 (1.37-1.38) | 1.51 (1.48-1.51) | 1.58 (1.58-1.61) | 1.60 (1.60-1.62) | 128 |
| one cloud GPU (class A), dynamic compile | B3-design | fp8_row | 0.73 (0.72-0.74) | 0.80 (0.80-0.80) | 0.93 (0.92-0.93) | 1.11 (1.10-1.11) | 1.24 (1.24-1.24) | 1.33 (1.32-1.33) | 1.41 (1.41-1.44) | 1.44 (1.44-1.47) | 1024 |
| one cloud GPU (class A), dynamic compile | B3-design | fp8_block | 0.66 (0.66-0.67) | 0.72 (0.72-0.72) | 0.83 (0.83-0.83) | 0.96 (0.95-0.96) | 1.055 (1.05-1.07) | 1.14 (1.14-1.15) | 1.25 (1.24-1.27) | 1.27 (1.27-1.30) | 2048 |
| one cloud GPU (class A), dynamic compile | B3-design | fp8_block_triton | 0.68 (0.67-0.69) | 0.70 (0.69-0.70) | 0.69 (0.68-0.69) | 0.70 (0.70-0.70) | 0.64 (0.64-0.64) | 0.59 (0.59-0.59) | 0.58 (0.58-0.59) | 0.56 (0.55-0.58) | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | fp8_tensor | 0.99 (0.99-1.00) | 1.18 (1.18-1.19) | 1.32 (1.30-1.32) | 1.41 (1.39-1.41) | 1.49 (1.48-1.49) | 1.57 (1.57-1.57) | 1.64 (1.64-1.69) | 1.68 (1.68-1.73) | 256 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | fp8_row | 0.70 (0.69-0.71) | 0.80 (0.80-0.80) | 0.99 (0.99-1.00) | 1.100 (1.08-1.10) | 1.25 (1.24-1.25) | 1.42 (1.42-1.42) | 1.46 (1.46-1.56) | 1.46 (1.47-1.51) | 1024 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | fp8_block | 0.73 (0.72-0.74) | 0.82 (0.81-0.82) | 0.98 (0.98-0.98) | 1.053 (1.05-1.06) | 1.16 (1.13-1.16) | 1.29 (1.28-1.29) | 1.34 (1.34-1.43) | 1.36 (1.36-1.41) | 1024 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | fp8_block_triton | 0.72 (0.72-0.73) | 0.75 (0.75-0.75) | 0.78 (0.78-0.78) | 0.68 (0.68-0.68) | 0.66 (0.65-0.66) | 0.64 (0.64-0.65) | 0.58 (0.58-0.61) | 0.53 (0.53-0.55) | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | fp8_tensor | 1.087 (1.08-1.10) | 1.096 (1.09-1.10) | 1.24 (1.24-1.24) | 1.40 (1.40-1.41) | 1.49 (1.48-1.50) | 1.60 (1.60-1.61) | 1.66 (1.66-1.71) | 1.71 (1.71-1.75) | 128 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | fp8_row | 0.75 (0.74-0.75) | 0.86 (0.86-0.86) | 1.10 (1.10-1.11) | 1.30 (1.28-1.30) | 1.38 (1.36-1.38) | 1.56 (1.56-1.57) | 1.57 (1.57-1.68) | 1.60 (1.60-1.66) | 512 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | fp8_block | 0.75 (0.75-0.76) | 0.84 (0.84-0.85) | 1.043 (1.04-1.05) | 1.19 (1.18-1.19) | 1.23 (1.23-1.25) | 1.39 (1.39-1.42) | 1.42 (1.42-1.52) | 1.45 (1.46-1.50) | 1024 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | fp8_block_triton | 0.71 (0.71-0.71) | 0.74 (0.74-0.75) | 0.76 (0.76-0.76) | 0.72 (0.71-0.72) | 0.67 (0.67-0.67) | 0.66 (0.66-0.67) | 0.62 (0.62-0.66) | 0.58 (0.58-0.60) | not within 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | fp8_tensor | 1.25 (1.24-1.26) | 1.39 (1.39-1.39) | 1.45 (1.44-1.47) | 1.57 (1.57-1.57) | 1.64 (1.63-1.65) | 1.69 (1.69-1.72) | 1.73 (1.72-1.74) | 1.74 (1.72-1.75) | 128 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | fp8_row | 0.87 (0.86-0.87) | 1.044 (1.04-1.04) | 1.26 (1.26-1.28) | 1.48 (1.48-1.49) | 1.58 (1.58-1.62) | 1.59 (1.59-1.62) | 1.62 (1.62-1.62) | 1.66 (1.65-1.67) | 512 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | fp8_block | 0.85 (0.84-0.85) | 1.022 (1.02-1.02) | 1.18 (1.17-1.20) | 1.32 (1.32-1.33) | 1.39 (1.39-1.43) | 1.45 (1.45-1.49) | 1.47 (1.46-1.48) | 1.44 (1.41-1.47) | 512 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | fp8_block_triton | 0.72 (0.72-0.73) | 0.71 (0.71-0.72) | 0.70 (0.69-0.70) | 0.66 (0.66-0.66) | 0.64 (0.64-0.66) | 0.64 (0.63-0.65) | 0.62 (0.61-0.63) | 0.54 (0.54-0.55) | not within 16384 |

### Expert linear, forward + backward: fp8 speedup over bf16 (GPU time)

**fp8_tensor**: bf16 time / fp8 time, forward + backward of one expert linear, all casts included; GPU time per call (CUDA-graph replay, so no host launch gaps; profiler kernel sum if capture failed)

| GPU | shape | linear (d_in -> d_out) | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 | fp8 wins from M |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | up (512 -> 768) | 0.32 | 0.30 | 0.29 | 0.25 | 0.22 | 0.15 | 0.13 | 0.12 | not within 16384 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | down (768 -> 512) | 0.27 | 0.27 | 0.24 | 0.20 | 0.17 | 0.11 | 0.10 | 0.09 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | up (2048 -> 768) | 0.35 | 0.35 | 0.37 | 0.35 | 0.29 | 0.28 | 0.31 | 0.31 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | down (768 -> 2048) | 0.34 | 0.32 | 0.30 | 0.29 | 0.25 | 0.23 | 0.23 | 0.23 | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | up (3072 -> 768) | 0.39 | 0.39 | 0.40 | 0.36 | 0.34 | 0.35 | 0.37 | 0.38 | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | down (768 -> 3072) | 0.34 | 0.33 | 0.32 | 0.34 | 0.29 | 0.28 | 0.29 | 0.30 | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | up (4096 -> 768) | 0.40 | 0.41 | 0.40 | 0.37 | 0.39 | 0.40 | 0.42 | 0.43 | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | down (768 -> 4096) | 0.35 | 0.34 | 0.34 | 0.33 | 0.34 | 0.34 | 0.35 | 0.36 | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | up (3072 -> 1536) | 0.37 | 0.43 | 0.49 | 0.45 | 0.48 | 0.52 | 0.55 | 0.58 | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | down (1536 -> 3072) | 0.36 | 0.34 | 0.37 | 0.35 | 0.37 | 0.38 | 0.40 | 0.40 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | up (4096 -> 1536) | 0.40 | 0.42 | 0.45 | 0.47 | 0.54 | 0.60 | 0.64 | 0.67 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | down (1536 -> 4096) | 0.38 | 0.37 | 0.41 | 0.41 | 0.44 | 0.46 | 0.48 | 0.50 | not within 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | up (7168 -> 2048) | 0.45 | 0.56 | 0.58 | 0.66 | 0.81 | 0.89 | 0.93 | 1.12 | 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | down (2048 -> 7168) | 0.45 | 0.48 | 0.56 | 0.65 | 0.78 | 0.88 | 0.94 | 1.10 | 16384 |
| one cloud GPU (class A), dynamic compile | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.63 | - | - | 0.78 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | up (512 -> 768) | - | - | 0.37 | - | 0.37 | 0.51 | 0.56 | 0.62 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | down (768 -> 512) | - | - | 0.38 | - | 0.42 | 0.49 | 0.55 | 0.62 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | up (2048 -> 768) | - | - | 0.46 | - | 0.56 | 0.66 | 0.82 | 0.88 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | down (768 -> 2048) | - | - | 0.46 | - | 0.60 | 0.70 | 0.79 | 0.88 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | up (3072 -> 768) | - | - | 0.49 | - | 0.60 | 0.72 | 0.82 | 0.89 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | down (768 -> 3072) | - | - | 0.46 | - | 0.63 | 0.71 | 0.82 | 0.89 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | up (4096 -> 768) | - | - | 0.50 | - | 0.66 | 0.74 | 0.83 | 0.87 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | down (768 -> 4096) | - | - | 0.49 | - | 0.63 | 0.75 | 0.82 | 0.88 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | up (3072 -> 1536) | - | - | 0.55 | - | 0.74 | 0.90 | 1.00 | 1.080 | 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | down (1536 -> 3072) | - | - | 0.55 | - | 0.69 | 0.88 | 1.00 | 1.066 | 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | up (4096 -> 1536) | - | - | 0.50 | - | 0.77 | 0.94 | 1.054 | 1.12 | 8192 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | down (1536 -> 4096) | - | - | 0.53 | - | 0.78 | 0.92 | 1.052 | 1.12 | 8192 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | up (7168 -> 2048) | - | - | 0.64 | - | 1.00 | 1.13 | 1.21 | 1.32 | 4096 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | down (2048 -> 7168) | - | - | 0.62 | - | 0.96 | 1.13 | 1.23 | 1.31 | 4096 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.66 | - | - | 0.84 | not within 16384 |

**fp8_row**: bf16 time / fp8 time, forward + backward of one expert linear, all casts included; GPU time per call (CUDA-graph replay, so no host launch gaps; profiler kernel sum if capture failed)

| GPU | shape | linear (d_in -> d_out) | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 | fp8 wins from M |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | up (512 -> 768) | 0.30 | 0.29 | 0.31 | 0.29 | 0.26 | 0.22 | 0.17 | 0.17 | not within 16384 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | down (768 -> 512) | 0.29 | 0.31 | 0.30 | 0.28 | 0.25 | 0.21 | 0.17 | 0.16 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | up (2048 -> 768) | 0.27 | 0.28 | 0.30 | 0.31 | 0.29 | 0.22 | 0.24 | 0.25 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | down (768 -> 2048) | 0.31 | 0.32 | 0.34 | 0.36 | 0.35 | 0.28 | 0.27 | 0.27 | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | up (3072 -> 768) | 0.27 | 0.28 | 0.29 | 0.30 | 0.18 | 0.18 | 0.19 | 0.19 | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | down (768 -> 3072) | 0.30 | 0.31 | 0.32 | 0.36 | 0.22 | 0.21 | 0.22 | 0.22 | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | up (4096 -> 768) | 0.26 | 0.27 | 0.29 | 0.31 | 0.19 | 0.19 | 0.20 | 0.20 | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | down (768 -> 4096) | 0.30 | 0.31 | 0.34 | 0.37 | 0.24 | 0.22 | 0.22 | 0.22 | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | up (3072 -> 1536) | 0.23 | 0.27 | 0.33 | 0.34 | 0.27 | 0.28 | 0.31 | 0.32 | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | down (1536 -> 3072) | 0.26 | 0.27 | 0.33 | 0.37 | 0.29 | 0.30 | 0.33 | 0.34 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | up (4096 -> 1536) | 0.24 | 0.26 | 0.31 | 0.36 | 0.28 | 0.29 | 0.33 | 0.34 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | down (1536 -> 4096) | 0.26 | 0.27 | 0.34 | 0.40 | 0.30 | 0.32 | 0.35 | 0.36 | not within 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | up (7168 -> 2048) | 0.25 | 0.32 | 0.36 | 0.32 | 0.38 | 0.39 | 0.42 | 0.51 | not within 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | down (2048 -> 7168) | 0.27 | 0.30 | 0.38 | 0.34 | 0.39 | 0.43 | 0.48 | 0.54 | not within 16384 |
| one cloud GPU (class A), dynamic compile | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.47 | - | - | 0.57 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | up (512 -> 768) | - | - | 0.29 | - | 0.30 | 0.33 | 0.35 | 0.38 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | down (768 -> 512) | - | - | 0.28 | - | 0.30 | 0.30 | 0.32 | 0.34 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | up (2048 -> 768) | - | - | 0.28 | - | 0.34 | 0.38 | 0.43 | 0.44 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | down (768 -> 2048) | - | - | 0.31 | - | 0.42 | 0.45 | 0.51 | 0.54 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | up (3072 -> 768) | - | - | 0.27 | - | 0.35 | 0.38 | 0.40 | 0.42 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | down (768 -> 3072) | - | - | 0.29 | - | 0.47 | 0.48 | 0.53 | 0.56 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | up (4096 -> 768) | - | - | 0.25 | - | 0.36 | 0.36 | 0.40 | 0.41 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | down (768 -> 4096) | - | - | 0.29 | - | 0.48 | 0.50 | 0.55 | 0.58 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | up (3072 -> 1536) | - | - | 0.30 | - | 0.45 | 0.52 | 0.56 | 0.60 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | down (1536 -> 3072) | - | - | 0.32 | - | 0.50 | 0.59 | 0.65 | 0.70 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | up (4096 -> 1536) | - | - | 0.28 | - | 0.45 | 0.52 | 0.58 | 0.62 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | down (1536 -> 4096) | - | - | 0.30 | - | 0.50 | 0.63 | 0.70 | 0.75 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | up (7168 -> 2048) | - | - | 0.34 | - | 0.58 | 0.62 | 0.68 | 0.74 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | down (2048 -> 7168) | - | - | 0.35 | - | 0.62 | 0.77 | 0.83 | 0.91 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.49 | - | - | 0.62 | not within 16384 |

**fp8_block**: bf16 time / fp8 time, forward + backward of one expert linear, all casts included; GPU time per call (CUDA-graph replay, so no host launch gaps; profiler kernel sum if capture failed)

| GPU | shape | linear (d_in -> d_out) | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 | fp8 wins from M |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | up (512 -> 768) | 0.37 | 0.36 | 0.39 | 0.40 | 0.40 | 0.40 | 0.40 | 0.40 | not within 16384 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | down (768 -> 512) | 0.37 | 0.39 | 0.39 | 0.39 | 0.41 | 0.40 | 0.43 | 0.41 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | up (2048 -> 768) | 0.39 | 0.43 | 0.49 | 0.55 | 0.59 | 0.63 | 0.74 | 0.78 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | down (768 -> 2048) | 0.42 | 0.43 | 0.47 | 0.52 | 0.56 | 0.58 | 0.62 | 0.65 | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | up (3072 -> 768) | 0.42 | 0.43 | 0.47 | 0.49 | 0.50 | 0.53 | 0.57 | 0.59 | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | down (768 -> 3072) | 0.40 | 0.41 | 0.43 | 0.50 | 0.53 | 0.54 | 0.58 | 0.60 | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | up (4096 -> 768) | 0.43 | 0.46 | 0.51 | 0.57 | 0.64 | 0.68 | 0.74 | 0.75 | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | down (768 -> 4096) | 0.41 | 0.44 | 0.50 | 0.52 | 0.62 | 0.63 | 0.69 | 0.70 | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | up (3072 -> 1536) | 0.42 | 0.48 | 0.59 | 0.62 | 0.68 | 0.77 | 0.85 | 0.87 | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | down (1536 -> 3072) | 0.45 | 0.49 | 0.60 | 0.67 | 0.69 | 0.78 | 0.84 | 0.86 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | up (4096 -> 1536) | 0.46 | 0.50 | 0.58 | 0.65 | 0.72 | 0.83 | 0.89 | 0.91 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | down (1536 -> 4096) | 0.49 | 0.51 | 0.62 | 0.68 | 0.73 | 0.84 | 0.87 | 0.91 | not within 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | up (7168 -> 2048) | 0.54 | 0.67 | 0.72 | 0.83 | 0.99 | 1.038 | 1.10 | 1.28 | 8192 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | down (2048 -> 7168) | 0.54 | 0.59 | 0.70 | 0.83 | 0.98 | 1.073 | 1.13 | 1.28 | 4096 |
| one cloud GPU (class A), dynamic compile | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.69 | - | - | 0.80 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | up (512 -> 768) | - | - | 0.39 | - | 0.46 | 0.58 | 0.61 | 0.64 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | down (768 -> 512) | - | - | 0.40 | - | 0.44 | 0.58 | 0.62 | 0.66 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | up (2048 -> 768) | - | - | 0.50 | - | 0.65 | 0.70 | 0.83 | 0.90 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | down (768 -> 2048) | - | - | 0.50 | - | 0.63 | 0.65 | 0.73 | 0.78 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | up (3072 -> 768) | - | - | 0.50 | - | 0.64 | 0.68 | 0.77 | 0.80 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | down (768 -> 3072) | - | - | 0.49 | - | 0.67 | 0.67 | 0.75 | 0.79 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | up (4096 -> 768) | - | - | 0.52 | - | 0.70 | 0.73 | 0.83 | 0.84 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | down (768 -> 4096) | - | - | 0.50 | - | 0.66 | 0.67 | 0.74 | 0.78 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | up (3072 -> 1536) | - | - | 0.60 | - | 0.77 | 0.86 | 0.95 | 0.98 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | down (1536 -> 3072) | - | - | 0.60 | - | 0.76 | 0.86 | 0.95 | 0.97 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | up (4096 -> 1536) | - | - | 0.61 | - | 0.80 | 0.95 | 1.022 | 1.059 | 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | down (1536 -> 4096) | - | - | 0.65 | - | 0.79 | 0.95 | 1.017 | 1.053 | 16384 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | up (7168 -> 2048) | - | - | 0.75 | - | 1.045 | 1.087 | 1.16 | 1.17 | 4096 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | down (2048 -> 7168) | - | - | 0.72 | - | 0.98 | 1.087 | 1.14 | 1.18 | 4096 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.68 | - | - | 0.79 | not within 16384 |

**fp8_block_triton**: bf16 time / fp8 time, forward + backward of one expert linear, all casts included; GPU time per call (CUDA-graph replay, so no host launch gaps; profiler kernel sum if capture failed)

| GPU | shape | linear (d_in -> d_out) | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 | fp8 wins from M |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | up (512 -> 768) | 0.45 | 0.44 | 0.44 | 0.41 | 0.37 | 0.32 | 0.28 | 0.24 | not within 16384 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | down (768 -> 512) | 0.43 | 0.46 | 0.45 | 0.41 | 0.39 | 0.33 | 0.28 | 0.24 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | up (2048 -> 768) | 0.43 | 0.45 | 0.49 | 0.48 | 0.48 | 0.45 | 0.46 | 0.44 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | down (768 -> 2048) | 0.45 | 0.46 | 0.49 | 0.48 | 0.49 | 0.45 | 0.44 | 0.41 | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | up (3072 -> 768) | 0.42 | 0.42 | 0.44 | 0.43 | 0.38 | 0.36 | 0.36 | 0.35 | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | down (768 -> 3072) | 0.41 | 0.41 | 0.41 | 0.44 | 0.40 | 0.36 | 0.37 | 0.35 | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | up (4096 -> 768) | 0.41 | 0.43 | 0.44 | 0.46 | 0.44 | 0.41 | 0.43 | 0.42 | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | down (768 -> 4096) | 0.41 | 0.42 | 0.43 | 0.45 | 0.45 | 0.41 | 0.43 | 0.42 | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | up (3072 -> 1536) | 0.41 | 0.45 | 0.52 | 0.48 | 0.47 | 0.46 | 0.45 | 0.43 | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | down (1536 -> 3072) | 0.42 | 0.43 | 0.51 | 0.50 | 0.47 | 0.47 | 0.44 | 0.42 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | up (4096 -> 1536) | 0.43 | 0.45 | 0.48 | 0.49 | 0.47 | 0.49 | 0.48 | 0.47 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | down (1536 -> 4096) | 0.42 | 0.44 | 0.49 | 0.50 | 0.48 | 0.49 | 0.48 | 0.46 | not within 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | up (7168 -> 2048) | 0.41 | 0.49 | 0.49 | 0.54 | 0.55 | 0.55 | 0.55 | 0.58 | not within 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | down (2048 -> 7168) | 0.39 | 0.41 | 0.47 | 0.52 | 0.53 | 0.54 | 0.54 | 0.55 | not within 16384 |
| one cloud GPU (class A), dynamic compile | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.42 | - | - | 0.46 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | up (512 -> 768) | - | - | 0.45 | - | 0.44 | 0.43 | 0.42 | 0.35 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | down (768 -> 512) | - | - | 0.45 | - | 0.42 | 0.43 | 0.44 | 0.34 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | up (2048 -> 768) | - | - | 0.50 | - | 0.54 | 0.53 | 0.54 | 0.51 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | down (768 -> 2048) | - | - | 0.51 | - | 0.56 | 0.52 | 0.53 | 0.50 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | up (3072 -> 768) | - | - | 0.47 | - | 0.46 | 0.44 | 0.44 | 0.45 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | down (768 -> 3072) | - | - | 0.45 | - | 0.47 | 0.44 | 0.45 | 0.45 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | up (4096 -> 768) | - | - | 0.47 | - | 0.47 | 0.44 | 0.46 | 0.47 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | down (768 -> 4096) | - | - | 0.46 | - | 0.49 | 0.45 | 0.47 | 0.48 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | up (3072 -> 1536) | - | - | 0.53 | - | 0.49 | 0.52 | 0.51 | 0.49 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | down (1536 -> 3072) | - | - | 0.53 | - | 0.50 | 0.52 | 0.50 | 0.48 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | up (4096 -> 1536) | - | - | 0.51 | - | 0.52 | 0.54 | 0.56 | 0.54 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | down (1536 -> 4096) | - | - | 0.53 | - | 0.52 | 0.55 | 0.56 | 0.54 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | up (7168 -> 2048) | - | - | 0.50 | - | 0.58 | 0.58 | 0.59 | 0.57 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | down (2048 -> 7168) | - | - | 0.48 | - | 0.55 | 0.57 | 0.57 | 0.56 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.41 | - | - | 0.45 | not within 16384 |

**bf16 reference**, ms per forward + backward (GPU time per call (CUDA-graph replay, so no host launch gaps; profiler kernel sum if capture failed))

| GPU | shape | linear | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
|---|---|---|---|---|---|---|---|---|---|---|
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | up (512 -> 768) | 0.010 | 0.010 | 0.012 | 0.013 | 0.019 | 0.027 | 0.045 | 0.080 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | down (768 -> 512) | 0.011 | 0.012 | 0.013 | 0.015 | 0.019 | 0.027 | 0.045 | 0.081 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | up (2048 -> 768) | 0.013 | 0.015 | 0.018 | 0.024 | 0.038 | 0.064 | 0.127 | 0.243 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | down (768 -> 2048) | 0.016 | 0.017 | 0.020 | 0.026 | 0.039 | 0.064 | 0.121 | 0.232 |
| one cloud GPU (class A), dynamic compile | A1-design | up (3072 -> 768) | 0.016 | 0.018 | 0.022 | 0.031 | 0.050 | 0.088 | 0.168 | 0.328 |
| one cloud GPU (class A), dynamic compile | A1-design | down (768 -> 3072) | 0.017 | 0.019 | 0.023 | 0.034 | 0.051 | 0.088 | 0.168 | 0.324 |
| one cloud GPU (class A), dynamic compile | B3-design | up (4096 -> 768) | 0.018 | 0.020 | 0.025 | 0.037 | 0.064 | 0.113 | 0.214 | 0.416 |
| one cloud GPU (class A), dynamic compile | B3-design | down (768 -> 4096) | 0.020 | 0.023 | 0.028 | 0.039 | 0.065 | 0.112 | 0.214 | 0.416 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | up (3072 -> 1536) | 0.020 | 0.024 | 0.034 | 0.047 | 0.084 | 0.158 | 0.306 | 0.607 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | down (1536 -> 3072) | 0.022 | 0.025 | 0.035 | 0.052 | 0.084 | 0.159 | 0.307 | 0.601 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | up (4096 -> 1536) | 0.024 | 0.028 | 0.038 | 0.059 | 0.110 | 0.209 | 0.405 | 0.805 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | down (1536 -> 4096) | 0.026 | 0.029 | 0.042 | 0.063 | 0.109 | 0.209 | 0.403 | 0.802 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | up (7168 -> 2048) | 0.049 | 0.066 | 0.086 | 0.136 | 0.257 | 0.480 | 0.950 | 2.183 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | down (2048 -> 7168) | 0.050 | 0.058 | 0.084 | 0.135 | 0.243 | 0.474 | 0.934 | 2.078 |
| one cloud GPU (class A), dynamic compile | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.127 | - | - | 0.859 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | up (512 -> 768) | - | - | 0.011 | - | 0.020 | 0.024 | 0.042 | 0.077 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | down (768 -> 512) | - | - | 0.011 | - | 0.019 | 0.024 | 0.043 | 0.079 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | up (2048 -> 768) | - | - | 0.018 | - | 0.037 | 0.062 | 0.125 | 0.239 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | down (768 -> 2048) | - | - | 0.018 | - | 0.039 | 0.061 | 0.119 | 0.228 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | up (3072 -> 768) | - | - | 0.022 | - | 0.049 | 0.087 | 0.163 | 0.320 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | down (768 -> 3072) | - | - | 0.021 | - | 0.052 | 0.086 | 0.164 | 0.317 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | up (4096 -> 768) | - | - | 0.025 | - | 0.064 | 0.110 | 0.210 | 0.408 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | down (768 -> 4096) | - | - | 0.025 | - | 0.065 | 0.109 | 0.209 | 0.408 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | up (3072 -> 1536) | - | - | 0.032 | - | 0.084 | 0.155 | 0.299 | 0.592 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | down (1536 -> 3072) | - | - | 0.033 | - | 0.084 | 0.155 | 0.299 | 0.590 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | up (4096 -> 1536) | - | - | 0.037 | - | 0.106 | 0.204 | 0.396 | 0.792 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | down (1536 -> 4096) | - | - | 0.039 | - | 0.106 | 0.204 | 0.395 | 0.788 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | up (7168 -> 2048) | - | - | 0.086 | - | 0.253 | 0.470 | 0.928 | 1.859 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | down (2048 -> 7168) | - | - | 0.083 | - | 0.238 | 0.465 | 0.915 | 1.884 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.124 | - | - | 0.843 |

### Expert linear, forward + backward: fp8 speedup over bf16 (eager time, launch gaps included)

**fp8_tensor**: bf16 time / fp8 time, forward + backward of one expert linear, all casts included; eager time per call (CUDA events around a loop of calls; includes host launch gaps)

| GPU | shape | linear (d_in -> d_out) | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 | fp8 wins from M |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | up (512 -> 768) | 0.39 | 0.39 | 0.36 | 0.43 | 0.36 | 0.36 | 0.39 | 0.40 | not within 16384 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | down (768 -> 512) | 0.36 | 0.39 | 0.41 | 0.39 | 0.42 | 0.40 | 0.38 | 0.34 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | up (2048 -> 768) | 0.41 | 0.40 | 0.39 | 0.39 | 0.35 | 0.40 | 0.38 | 0.35 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | down (768 -> 2048) | 0.42 | 0.40 | 0.39 | 0.39 | 0.40 | 0.40 | 0.36 | 0.28 | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | up (3072 -> 768) | 0.38 | 0.39 | 0.38 | 0.42 | 0.33 | 0.35 | 0.40 | 0.36 | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | down (768 -> 3072) | 0.44 | 0.39 | 0.41 | 0.42 | 0.43 | 0.41 | 0.37 | 0.29 | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | up (4096 -> 768) | 0.41 | 0.39 | 0.36 | 0.37 | 0.36 | 0.38 | 0.41 | 0.41 | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | down (768 -> 4096) | 0.42 | 0.39 | 0.35 | 0.38 | 0.39 | 0.38 | 0.39 | 0.33 | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | up (3072 -> 1536) | 0.39 | 0.40 | 0.39 | 0.39 | 0.35 | 0.38 | 0.39 | 0.54 | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | down (1536 -> 3072) | 0.43 | 0.38 | 0.39 | 0.39 | 0.39 | 0.41 | 0.39 | 0.39 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | up (4096 -> 1536) | 0.38 | 0.38 | 0.39 | 0.37 | 0.35 | 0.38 | 0.53 | 0.62 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | down (1536 -> 4096) | 0.41 | 0.38 | 0.37 | 0.38 | 0.37 | 0.39 | 0.46 | 0.48 | not within 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | up (7168 -> 2048) | 0.37 | 0.41 | 0.39 | 0.42 | 0.36 | 0.69 | 0.89 | 1.045 | not within 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | down (2048 -> 7168) | 0.39 | 0.38 | 0.38 | 0.41 | 0.40 | 0.64 | 0.89 | 0.98 | not within 16384 |
| one cloud GPU (class A), dynamic compile | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.32 | - | - | 0.74 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | up (512 -> 768) | - | - | 0.26 | - | 0.22 | 0.24 | 0.25 | 0.30 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | down (768 -> 512) | - | - | 0.24 | - | 0.25 | 0.25 | 0.24 | 0.28 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | up (2048 -> 768) | - | - | 0.25 | - | 0.22 | 0.24 | 0.36 | 0.69 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | down (768 -> 2048) | - | - | 0.25 | - | 0.25 | 0.25 | 0.34 | 0.65 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | up (3072 -> 768) | - | - | 0.26 | - | 0.23 | 0.26 | 0.49 | 0.83 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | down (768 -> 3072) | - | - | 0.24 | - | 0.24 | 0.27 | 0.48 | 0.80 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | up (4096 -> 768) | - | - | 0.24 | - | 0.21 | 0.32 | 0.62 | 0.82 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | down (768 -> 4096) | - | - | 0.24 | - | 0.25 | 0.33 | 0.60 | 0.81 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | up (3072 -> 1536) | - | - | 0.25 | - | 0.22 | 0.45 | 0.86 | 1.018 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | down (1536 -> 3072) | - | - | 0.24 | - | 0.25 | 0.46 | 0.84 | 1.016 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | up (4096 -> 1536) | - | - | 0.24 | - | 0.27 | 0.63 | 0.98 | 1.083 | 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | down (1536 -> 4096) | - | - | 0.24 | - | 0.27 | 0.61 | 0.95 | 1.081 | 16384 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | up (7168 -> 2048) | - | - | 0.26 | - | 0.62 | 1.064 | 1.19 | 1.29 | 4096 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | down (2048 -> 7168) | - | - | 0.26 | - | 0.58 | 1.033 | 1.18 | 1.25 | 8192 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.33 | - | - | 0.80 | not within 16384 |

**fp8_row**: bf16 time / fp8 time, forward + backward of one expert linear, all casts included; eager time per call (CUDA events around a loop of calls; includes host launch gaps)

| GPU | shape | linear (d_in -> d_out) | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 | fp8 wins from M |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | up (512 -> 768) | 0.38 | 0.41 | 0.38 | 0.41 | 0.36 | 0.39 | 0.38 | 0.37 | not within 16384 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | down (768 -> 512) | 0.37 | 0.41 | 0.41 | 0.41 | 0.41 | 0.43 | 0.38 | 0.41 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | up (2048 -> 768) | 0.42 | 0.41 | 0.40 | 0.41 | 0.36 | 0.39 | 0.37 | 0.28 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | down (768 -> 2048) | 0.43 | 0.40 | 0.40 | 0.41 | 0.40 | 0.39 | 0.39 | 0.32 | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | up (3072 -> 768) | 0.40 | 0.40 | 0.39 | 0.40 | 0.35 | 0.31 | 0.34 | 0.19 | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | down (768 -> 3072) | 0.38 | 0.39 | 0.41 | 0.40 | 0.42 | 0.37 | 0.30 | 0.21 | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | up (4096 -> 768) | 0.42 | 0.41 | 0.39 | 0.38 | 0.35 | 0.39 | 0.26 | 0.19 | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | down (768 -> 4096) | 0.42 | 0.40 | 0.37 | 0.40 | 0.40 | 0.35 | 0.26 | 0.21 | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | up (3072 -> 1536) | 0.39 | 0.41 | 0.41 | 0.42 | 0.36 | 0.38 | 0.29 | 0.30 | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | down (1536 -> 3072) | 0.43 | 0.40 | 0.39 | 0.35 | 0.42 | 0.38 | 0.30 | 0.33 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | up (4096 -> 1536) | 0.39 | 0.39 | 0.40 | 0.39 | 0.35 | 0.37 | 0.32 | 0.32 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | down (1536 -> 4096) | 0.44 | 0.39 | 0.39 | 0.39 | 0.38 | 0.36 | 0.32 | 0.35 | not within 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | up (7168 -> 2048) | 0.39 | 0.42 | 0.41 | 0.38 | 0.37 | 0.37 | 0.40 | 0.51 | not within 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | down (2048 -> 7168) | 0.39 | 0.40 | 0.40 | 0.41 | 0.37 | 0.39 | 0.45 | 0.48 | not within 16384 |
| one cloud GPU (class A), dynamic compile | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.34 | - | - | 0.55 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | up (512 -> 768) | - | - | 0.26 | - | 0.22 | 0.25 | 0.25 | 0.30 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | down (768 -> 512) | - | - | 0.24 | - | 0.24 | 0.25 | 0.25 | 0.28 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | up (2048 -> 768) | - | - | 0.25 | - | 0.22 | 0.24 | 0.36 | 0.42 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | down (768 -> 2048) | - | - | 0.26 | - | 0.26 | 0.24 | 0.35 | 0.50 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | up (3072 -> 768) | - | - | 0.25 | - | 0.22 | 0.26 | 0.37 | 0.40 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | down (768 -> 3072) | - | - | 0.25 | - | 0.25 | 0.27 | 0.45 | 0.52 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | up (4096 -> 768) | - | - | 0.25 | - | 0.22 | 0.32 | 0.37 | 0.39 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | down (768 -> 4096) | - | - | 0.25 | - | 0.25 | 0.33 | 0.49 | 0.54 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | up (3072 -> 1536) | - | - | 0.26 | - | 0.22 | 0.44 | 0.53 | 0.57 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | down (1536 -> 3072) | - | - | 0.25 | - | 0.25 | 0.43 | 0.61 | 0.67 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | up (4096 -> 1536) | - | - | 0.24 | - | 0.29 | 0.48 | 0.54 | 0.60 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | down (1536 -> 4096) | - | - | 0.25 | - | 0.29 | 0.57 | 0.65 | 0.74 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | up (7168 -> 2048) | - | - | 0.26 | - | 0.52 | 0.59 | 0.67 | 0.72 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | down (2048 -> 7168) | - | - | 0.24 | - | 0.55 | 0.72 | 0.80 | 0.86 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.34 | - | - | 0.60 | not within 16384 |

**fp8_block**: bf16 time / fp8 time, forward + backward of one expert linear, all casts included; eager time per call (CUDA events around a loop of calls; includes host launch gaps)

| GPU | shape | linear (d_in -> d_out) | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 | fp8 wins from M |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | up (512 -> 768) | 0.19 | 0.19 | 0.17 | 0.19 | 0.18 | 0.19 | 0.20 | 0.21 | not within 16384 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | down (768 -> 512) | 0.17 | 0.19 | 0.19 | 0.19 | 0.21 | 0.20 | 0.19 | 0.21 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | up (2048 -> 768) | 0.18 | 0.19 | 0.19 | 0.18 | 0.17 | 0.19 | 0.19 | 0.19 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | down (768 -> 2048) | 0.21 | 0.19 | 0.19 | 0.20 | 0.20 | 0.19 | 0.20 | 0.20 | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | up (3072 -> 768) | 0.18 | 0.19 | 0.18 | 0.19 | 0.18 | 0.18 | 0.20 | 0.21 | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | down (768 -> 3072) | 0.18 | 0.19 | 0.19 | 0.18 | 0.22 | 0.17 | 0.19 | 0.19 | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | up (4096 -> 768) | 0.19 | 0.19 | 0.18 | 0.17 | 0.18 | 0.20 | 0.20 | 0.30 | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | down (768 -> 4096) | 0.19 | 0.20 | 0.19 | 0.19 | 0.20 | 0.19 | 0.19 | 0.28 | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | up (3072 -> 1536) | 0.19 | 0.20 | 0.20 | 0.20 | 0.19 | 0.20 | 0.23 | 0.41 | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | down (1536 -> 3072) | 0.22 | 0.20 | 0.20 | 0.19 | 0.21 | 0.21 | 0.22 | 0.42 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | up (4096 -> 1536) | 0.20 | 0.20 | 0.19 | 0.19 | 0.19 | 0.20 | 0.29 | 0.57 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | down (1536 -> 4096) | 0.22 | 0.19 | 0.19 | 0.19 | 0.19 | 0.20 | 0.29 | 0.57 | not within 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | up (7168 -> 2048) | 0.20 | 0.20 | 0.20 | 0.20 | 0.19 | 0.35 | 0.67 | 1.074 | 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | down (2048 -> 7168) | 0.19 | 0.20 | 0.20 | 0.21 | 0.21 | 0.35 | 0.67 | 1.14 | 16384 |
| one cloud GPU (class A), dynamic compile | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.18 | - | - | 0.61 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | up (512 -> 768) | - | - | 0.12 | - | 0.11 | 0.11 | 0.11 | 0.13 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | down (768 -> 512) | - | - | 0.11 | - | 0.12 | 0.11 | 0.09 | 0.12 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | up (2048 -> 768) | - | - | 0.11 | - | 0.10 | 0.11 | 0.16 | 0.32 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | down (768 -> 2048) | - | - | 0.12 | - | 0.11 | 0.10 | 0.16 | 0.31 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | up (3072 -> 768) | - | - | 0.11 | - | 0.11 | 0.12 | 0.22 | 0.42 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | down (768 -> 3072) | - | - | 0.11 | - | 0.11 | 0.12 | 0.22 | 0.41 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | up (4096 -> 768) | - | - | 0.11 | - | 0.11 | 0.15 | 0.29 | 0.53 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | down (768 -> 4096) | - | - | 0.11 | - | 0.11 | 0.15 | 0.27 | 0.53 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | up (3072 -> 1536) | - | - | 0.12 | - | 0.12 | 0.23 | 0.44 | 0.80 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | down (1536 -> 3072) | - | - | 0.12 | - | 0.13 | 0.22 | 0.43 | 0.80 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | up (4096 -> 1536) | - | - | 0.12 | - | 0.15 | 0.29 | 0.53 | 0.97 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | down (1536 -> 4096) | - | - | 0.12 | - | 0.15 | 0.29 | 0.54 | 0.98 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | up (7168 -> 2048) | - | - | 0.13 | - | 0.32 | 0.66 | 1.051 | 1.16 | 8192 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | down (2048 -> 7168) | - | - | 0.13 | - | 0.30 | 0.66 | 1.052 | 1.11 | 8192 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.17 | - | - | 0.74 | not within 16384 |

**fp8_block_triton**: bf16 time / fp8 time, forward + backward of one expert linear, all casts included; eager time per call (CUDA events around a loop of calls; includes host launch gaps)

| GPU | shape | linear (d_in -> d_out) | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 | fp8 wins from M |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | up (512 -> 768) | 0.16 | 0.16 | 0.16 | 0.17 | 0.16 | 0.17 | 0.18 | 0.18 | not within 16384 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | down (768 -> 512) | 0.15 | 0.18 | 0.18 | 0.18 | 0.19 | 0.18 | 0.18 | 0.20 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | up (2048 -> 768) | 0.17 | 0.17 | 0.17 | 0.17 | 0.16 | 0.18 | 0.18 | 0.19 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | down (768 -> 2048) | 0.19 | 0.18 | 0.18 | 0.17 | 0.18 | 0.17 | 0.18 | 0.19 | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | up (3072 -> 768) | 0.17 | 0.17 | 0.17 | 0.17 | 0.16 | 0.16 | 0.19 | 0.21 | not within 16384 |
| one cloud GPU (class A), dynamic compile | A1-design | down (768 -> 3072) | 0.16 | 0.16 | 0.19 | 0.18 | 0.17 | 0.17 | 0.18 | 0.16 | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | up (4096 -> 768) | 0.17 | 0.17 | 0.16 | 0.16 | 0.16 | 0.16 | 0.19 | 0.27 | not within 16384 |
| one cloud GPU (class A), dynamic compile | B3-design | down (768 -> 4096) | 0.18 | 0.18 | 0.17 | 0.17 | 0.18 | 0.17 | 0.18 | 0.27 | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | up (3072 -> 1536) | 0.15 | 0.17 | 0.17 | 0.18 | 0.17 | 0.17 | 0.20 | 0.31 | not within 16384 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | down (1536 -> 3072) | 0.19 | 0.18 | 0.18 | 0.15 | 0.19 | 0.19 | 0.19 | 0.30 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | up (4096 -> 1536) | 0.17 | 0.17 | 0.17 | 0.16 | 0.16 | 0.18 | 0.25 | 0.38 | not within 16384 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | down (1536 -> 4096) | 0.19 | 0.16 | 0.17 | 0.17 | 0.18 | 0.18 | 0.25 | 0.38 | not within 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | up (7168 -> 2048) | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.29 | 0.45 | 0.54 | not within 16384 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | down (2048 -> 7168) | 0.17 | 0.17 | 0.18 | 0.19 | 0.18 | 0.29 | 0.43 | 0.48 | not within 16384 |
| one cloud GPU (class A), dynamic compile | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.15 | - | - | 0.38 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | up (512 -> 768) | - | - | 0.11 | - | 0.10 | 0.11 | 0.11 | 0.12 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | down (768 -> 512) | - | - | 0.11 | - | 0.11 | 0.10 | 0.09 | 0.12 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | up (2048 -> 768) | - | - | 0.10 | - | 0.10 | 0.10 | 0.16 | 0.31 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | down (768 -> 2048) | - | - | 0.12 | - | 0.11 | 0.10 | 0.15 | 0.30 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | up (3072 -> 768) | - | - | 0.11 | - | 0.10 | 0.12 | 0.21 | 0.38 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | down (768 -> 3072) | - | - | 0.10 | - | 0.12 | 0.12 | 0.21 | 0.38 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | up (4096 -> 768) | - | - | 0.11 | - | 0.10 | 0.14 | 0.26 | 0.44 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | down (768 -> 4096) | - | - | 0.11 | - | 0.11 | 0.15 | 0.26 | 0.44 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | up (3072 -> 1536) | - | - | 0.11 | - | 0.11 | 0.20 | 0.36 | 0.46 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | down (1536 -> 3072) | - | - | 0.11 | - | 0.12 | 0.20 | 0.37 | 0.45 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | up (4096 -> 1536) | - | - | 0.10 | - | 0.13 | 0.26 | 0.46 | 0.51 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | down (1536 -> 4096) | - | - | 0.10 | - | 0.13 | 0.27 | 0.45 | 0.50 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | up (7168 -> 2048) | - | - | 0.12 | - | 0.29 | 0.53 | 0.56 | 0.55 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | down (2048 -> 7168) | - | - | 0.11 | - | 0.27 | 0.51 | 0.50 | 0.52 | not within 16384 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.16 | - | - | 0.40 | not within 16384 |

**bf16 reference**, ms per forward + backward (eager time per call (CUDA events around a loop of calls; includes host launch gaps))

| GPU | shape | linear | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
|---|---|---|---|---|---|---|---|---|---|---|
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | up (512 -> 768) | 0.253 | 0.251 | 0.240 | 0.269 | 0.252 | 0.280 | 0.283 | 0.298 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | down (768 -> 512) | 0.255 | 0.284 | 0.291 | 0.295 | 0.320 | 0.294 | 0.276 | 0.315 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | up (2048 -> 768) | 0.256 | 0.256 | 0.253 | 0.244 | 0.244 | 0.288 | 0.276 | 0.294 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | down (768 -> 2048) | 0.297 | 0.283 | 0.277 | 0.285 | 0.280 | 0.277 | 0.279 | 0.297 |
| one cloud GPU (class A), dynamic compile | A1-design | up (3072 -> 768) | 0.249 | 0.252 | 0.239 | 0.254 | 0.264 | 0.279 | 0.316 | 0.337 |
| one cloud GPU (class A), dynamic compile | A1-design | down (768 -> 3072) | 0.307 | 0.303 | 0.327 | 0.319 | 0.316 | 0.299 | 0.297 | 0.341 |
| one cloud GPU (class A), dynamic compile | B3-design | up (4096 -> 768) | 0.255 | 0.253 | 0.244 | 0.244 | 0.249 | 0.285 | 0.296 | 0.426 |
| one cloud GPU (class A), dynamic compile | B3-design | down (768 -> 4096) | 0.295 | 0.280 | 0.264 | 0.277 | 0.283 | 0.267 | 0.282 | 0.425 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | up (3072 -> 1536) | 0.242 | 0.252 | 0.249 | 0.256 | 0.262 | 0.274 | 0.317 | 0.619 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | down (1536 -> 3072) | 0.302 | 0.278 | 0.284 | 0.281 | 0.299 | 0.297 | 0.317 | 0.612 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | up (4096 -> 1536) | 0.254 | 0.251 | 0.252 | 0.247 | 0.258 | 0.284 | 0.414 | 0.822 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | down (1536 -> 4096) | 0.308 | 0.271 | 0.277 | 0.271 | 0.278 | 0.284 | 0.412 | 0.828 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | up (7168 -> 2048) | 0.249 | 0.262 | 0.242 | 0.261 | 0.268 | 0.489 | 0.965 | 2.230 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | down (2048 -> 7168) | 0.284 | 0.268 | 0.279 | 0.292 | 0.288 | 0.483 | 0.955 | 2.016 |
| one cloud GPU (class A), dynamic compile | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.245 | - | - | 0.875 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | up (512 -> 768) | - | - | 0.088 | - | 0.085 | 0.084 | 0.086 | 0.100 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | down (768 -> 512) | - | - | 0.083 | - | 0.095 | 0.083 | 0.086 | 0.093 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | up (2048 -> 768) | - | - | 0.081 | - | 0.081 | 0.081 | 0.130 | 0.241 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | down (768 -> 2048) | - | - | 0.088 | - | 0.092 | 0.079 | 0.122 | 0.230 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | up (3072 -> 768) | - | - | 0.085 | - | 0.088 | 0.089 | 0.166 | 0.322 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | down (768 -> 3072) | - | - | 0.082 | - | 0.094 | 0.089 | 0.167 | 0.318 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | up (4096 -> 768) | - | - | 0.083 | - | 0.085 | 0.112 | 0.212 | 0.410 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | down (768 -> 4096) | - | - | 0.084 | - | 0.095 | 0.111 | 0.212 | 0.409 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | up (3072 -> 1536) | - | - | 0.084 | - | 0.086 | 0.157 | 0.300 | 0.592 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | down (1536 -> 3072) | - | - | 0.084 | - | 0.097 | 0.158 | 0.302 | 0.592 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | up (4096 -> 1536) | - | - | 0.086 | - | 0.108 | 0.207 | 0.397 | 0.788 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | down (1536 -> 4096) | - | - | 0.088 | - | 0.109 | 0.206 | 0.398 | 0.791 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | up (7168 -> 2048) | - | - | 0.088 | - | 0.256 | 0.471 | 0.926 | 1.865 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | down (2048 -> 7168) | - | - | 0.087 | - | 0.239 | 0.466 | 0.917 | 1.828 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dense-fastpath | gate_up_all_experts (512 -> 12288) | - | - | - | - | 0.127 | - | - | 0.845 |

### Single GEMMs (operands already quantized, GPU time): M from which fp8 wins, and the best speedup

| GPU | shape | linear | GEMM | fp8_tensor: from M (best x) | fp8_row: from M (best x) | fp8_block: from M (best x) | fp8_block_triton: from M (best x) |
|---|---|---|---|---|---|---|---|
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | up | fwd | 16384 (1.25) | 16384 (1.19) | 16384 (1.22) | none (1.003) |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | up | dgrad | 128 (1.25) | 4096 (1.27) | none (1.022) | none (0.89) |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | up | wgrad | 2048 (1.47) | none (0.79) | 1024 (1.21) | none (1.25) |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | down | fwd | 2048 (1.27) | 4096 (1.26) | none (1.015) | none (0.91) |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | down | dgrad | 16384 (1.26) | 16384 (1.17) | 16384 (1.20) | none (1.019) |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | down | wgrad | 2048 (1.32) | none (0.82) | 2048 (1.19) | none (1.19) |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | up | fwd | 128 (1.57) | 2048 (1.54) | 2048 (1.48) | none (0.79) |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | up | dgrad | 128 (1.37) | 1024 (1.31) | 8192 (1.28) | none (0.92) |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | up | wgrad | 1024 (2.13) | 1024 (2.14) | 2048 (1.68) | none (1.17) |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | down | fwd | 512 (1.38) | 1024 (1.31) | 8192 (1.29) | none (0.94) |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | down | dgrad | 128 (1.59) | 2048 (1.56) | 2048 (1.49) | none (0.76) |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | down | wgrad | 512 (1.82) | 1024 (1.56) | none (0.94) | none (1.091) |
| one cloud GPU (class A), dynamic compile | A1-design | up | fwd | 128 (1.74) | 1024 (1.53) | 2048 (1.55) | none (0.80) |
| one cloud GPU (class A), dynamic compile | A1-design | up | dgrad | 128 (1.50) | 2048 (1.33) | 4096 (1.30) | none (0.94) |
| one cloud GPU (class A), dynamic compile | A1-design | up | wgrad | 256 (1.82) | 8192 (1.12) | none (0.89) | none (1.095) |
| one cloud GPU (class A), dynamic compile | A1-design | down | fwd | 128 (1.50) | 2048 (1.33) | 4096 (1.31) | none (0.97) |
| one cloud GPU (class A), dynamic compile | A1-design | down | dgrad | 128 (1.66) | 1024 (1.55) | 2048 (1.55) | none (0.77) |
| one cloud GPU (class A), dynamic compile | A1-design | down | wgrad | 512 (1.84) | 4096 (1.21) | none (0.96) | none (1.013) |
| one cloud GPU (class A), dynamic compile | B3-design | up | fwd | 128 (1.67) | 1024 (1.62) | 2048 (1.56) | none (0.70) |
| one cloud GPU (class A), dynamic compile | B3-design | up | dgrad | 128 (1.50) | 512 (1.35) | 4096 (1.32) | none (0.93) |
| one cloud GPU (class A), dynamic compile | B3-design | up | wgrad | 512 (1.68) | 1024 (1.43) | 2048 (1.17) | none (1.095) |
| one cloud GPU (class A), dynamic compile | B3-design | down | fwd | 128 (1.49) | 512 (1.36) | 4096 (1.33) | none (0.95) |
| one cloud GPU (class A), dynamic compile | B3-design | down | dgrad | 128 (1.68) | 2048 (1.62) | 2048 (1.57) | none (0.70) |
| one cloud GPU (class A), dynamic compile | B3-design | down | wgrad | 512 (1.72) | 1024 (1.50) | none (0.88) | none (1.00) |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | up | fwd | 128 (1.64) | 512 (1.55) | 512 (1.54) | none (0.77) |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | up | dgrad | 128 (1.69) | 512 (1.52) | 512 (1.51) | none (0.78) |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | up | wgrad | 256 (1.73) | 2048 (1.35) | 8192 (1.10) | none (0.99) |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | down | fwd | 128 (1.69) | 512 (1.53) | 512 (1.51) | none (0.80) |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | down | dgrad | 128 (1.65) | 512 (1.56) | 512 (1.54) | none (0.78) |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | down | wgrad | 256 (1.74) | 2048 (1.36) | 4096 (1.098) | none (0.95) |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | up | fwd | 128 (1.66) | 512 (1.61) | 1024 (1.56) | none (0.74) |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | up | dgrad | 128 (1.70) | 256 (1.56) | 256 (1.52) | none (0.87) |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | up | wgrad | 1024 (1.79) | 1024 (1.76) | 2048 (1.30) | none (0.92) |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | down | fwd | 128 (1.70) | 256 (1.56) | 256 (1.52) | none (0.89) |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | down | dgrad | 128 (1.68) | 512 (1.60) | 1024 (1.56) | none (0.74) |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | down | wgrad | 1024 (1.77) | 1024 (1.72) | 2048 (1.30) | none (0.88) |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | up | fwd | 128 (1.88) | 512 (1.73) | 512 (1.63) | none (0.79) |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | up | dgrad | 128 (1.74) | 256 (1.62) | 256 (1.53) | none (0.81) |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | up | wgrad | 512 (1.76) | 1024 (1.71) | 2048 (1.28) | none (0.98) |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | down | fwd | 128 (1.73) | 256 (1.60) | 256 (1.56) | none (0.81) |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | down | dgrad | 128 (1.82) | 512 (1.72) | 512 (1.62) | none (0.81) |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | down | wgrad | 256 (1.87) | 512 (1.83) | 512 (1.37) | none (1.029) |
| one cloud GPU (class A), dynamic compile | T2-dense-fastpath | gate_up_all_experts | fwd | 2048 (1.44) | 2048 (1.27) | 2048 (1.32) | none (0.76) |
| one cloud GPU (class A), dynamic compile | T2-dense-fastpath | gate_up_all_experts | dgrad | 2048 (1.83) | 2048 (1.63) | 2048 (1.61) | none (0.54) |
| one cloud GPU (class A), dynamic compile | T2-dense-fastpath | gate_up_all_experts | wgrad | 2048 (1.83) | 2048 (1.80) | 2048 (1.36) | none (0.59) |

### Single GEMMs with use_fast_accum=True (GPU time)

| GPU | shape | linear | GEMM | fp8_tensor: from M (best x) | fp8_row: from M (best x) |
|---|---|---|---|---|---|
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | up | fwd | 1024 (1.31) | 16384 (1.21) |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | up | dgrad | 128 (1.39) | 4096 (1.32) |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | up | wgrad | 1024 (1.71) | none (0.79) |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | down | fwd | 256 (1.38) | 4096 (1.33) |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | down | dgrad | 1024 (1.31) | 16384 (1.19) |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | down | wgrad | 1024 (1.48) | none (0.83) |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | up | fwd | 128 (1.67) | 2048 (1.75) |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | up | dgrad | 128 (1.48) | 1024 (1.46) |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | up | wgrad | 512 (2.60) | 1024 (2.21) |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | down | fwd | 128 (1.49) | 1024 (1.46) |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | down | dgrad | 128 (1.68) | 2048 (1.76) |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | down | wgrad | 512 (1.84) | 1024 (1.61) |
| one cloud GPU (class A), dynamic compile | A1-design | up | fwd | 128 (1.75) | 1024 (1.78) |
| one cloud GPU (class A), dynamic compile | A1-design | up | dgrad | 128 (1.54) | 1024 (1.50) |
| one cloud GPU (class A), dynamic compile | A1-design | up | wgrad | 256 (1.87) | 4096 (1.12) |
| one cloud GPU (class A), dynamic compile | A1-design | down | fwd | 128 (1.53) | 1024 (1.49) |
| one cloud GPU (class A), dynamic compile | A1-design | down | dgrad | 128 (1.75) | 1024 (1.79) |
| one cloud GPU (class A), dynamic compile | A1-design | down | wgrad | 256 (1.99) | 2048 (1.26) |
| one cloud GPU (class A), dynamic compile | B3-design | up | fwd | 128 (1.78) | 1024 (1.74) |
| one cloud GPU (class A), dynamic compile | B3-design | up | dgrad | 128 (1.54) | 512 (1.50) |
| one cloud GPU (class A), dynamic compile | B3-design | up | wgrad | 256 (1.88) | 512 (1.54) |
| one cloud GPU (class A), dynamic compile | B3-design | down | fwd | 128 (1.54) | 512 (1.50) |
| one cloud GPU (class A), dynamic compile | B3-design | down | dgrad | 128 (1.81) | 1024 (1.75) |
| one cloud GPU (class A), dynamic compile | B3-design | down | wgrad | 256 (1.89) | 1024 (1.58) |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | up | fwd | 128 (1.78) | 512 (1.78) |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | up | dgrad | 128 (1.71) | 512 (1.79) |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | up | wgrad | 128 (1.89) | 1024 (1.45) |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | down | fwd | 128 (1.71) | 512 (1.80) |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | down | dgrad | 128 (1.78) | 512 (1.78) |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | down | wgrad | 256 (1.91) | 1024 (1.46) |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | up | fwd | 128 (1.81) | 512 (1.78) |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | up | dgrad | 128 (1.75) | 256 (1.81) |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | up | wgrad | 256 (1.90) | 1024 (1.85) |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | down | fwd | 128 (1.76) | 256 (1.82) |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | down | dgrad | 128 (1.82) | 512 (1.79) |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | down | wgrad | 256 (1.90) | 1024 (1.81) |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | up | fwd | 128 (1.89) | 512 (1.86) |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | up | dgrad | 128 (1.81) | 256 (1.91) |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | up | wgrad | 128 (1.91) | 512 (1.85) |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | down | fwd | 128 (1.79) | 256 (1.91) |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | down | dgrad | 128 (1.93) | 512 (1.89) |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | down | wgrad | 128 (1.89) | 512 (1.97) |
| one cloud GPU (class A), dynamic compile | T2-dense-fastpath | gate_up_all_experts | fwd | 2048 (1.53) | 2048 (1.34) |
| one cloud GPU (class A), dynamic compile | T2-dense-fastpath | gate_up_all_experts | dgrad | 2048 (1.88) | 2048 (1.78) |
| one cloud GPU (class A), dynamic compile | T2-dense-fastpath | gate_up_all_experts | wgrad | 2048 (1.89) | 2048 (1.87) |

### Gradient coverage (lab rule 6)

After one forward and backward of each linear checked, each gradient is `covered` (present, not all zero), `none` or `zero`; the fp8 arms are the fast path, bf16 the reference. Checked: A1-design: M 128, 256, 512, 1024, 2048, 4096, 8192, 16384; B3-design: M 128, 256, 512, 1024, 2048, 4096, 8192, 16384; DeepSeek-V3: M 128, 256, 512, 1024, 2048, 4096, 8192, 16384; MiniMax-M2: M 128, 256, 512, 1024, 2048, 4096, 8192, 16384; Qwen3-235B-A22B: M 128, 256, 512, 1024, 2048, 4096, 8192, 16384; Qwen3-30B-A3B: M 128, 256, 512, 1024, 2048, 4096, 8192, 16384; T2-dense-fastpath: M 2048, 16384; T2-dryrun2: M 128, 256, 512, 1024, 2048, 4096, 8192, 16384.

| GPU | arm | weight gradient | input gradient |
|---|---|---|---|
| one cloud GPU (class A), dynamic compile | bf16 | covered | covered |
| one cloud GPU (class A), dynamic compile | fp8_tensor | covered | covered |
| one cloud GPU (class A), dynamic compile | fp8_row | covered | covered |
| one cloud GPU (class A), dynamic compile | fp8_block | covered | covered |
| one cloud GPU (class A), dynamic compile | fp8_block_triton | covered | covered |
| one cloud GPU (class A), static compile, fresh process per M | bf16 | covered | covered |
| one cloud GPU (class A), static compile, fresh process per M | fp8_tensor | covered | covered |
| one cloud GPU (class A), static compile, fresh process per M | fp8_row | covered | covered |
| one cloud GPU (class A), static compile, fresh process per M | fp8_block | covered | covered |
| one cloud GPU (class A), static compile, fresh process per M | fp8_block_triton | covered | covered |

### Peak memory

Extra memory at the peak of one forward + backward, MB, at M = 2048:

| GPU | shape | linear | bf16 | fp8_tensor | fp8_row | fp8_block | fp8_block_triton |
|---|---|---|---|---|---|---|---|
| one cloud GPU (class A), dynamic compile | A1-design | down | 19.5 | 31.5 | 30.0 | 36.4 | 36.4 |
| one cloud GPU (class A), dynamic compile | A1-design | up | 19.5 | 27.0 | 23.3 | 31.0 | 31.0 |
| one cloud GPU (class A), dynamic compile | B3-design | down | 26.0 | 41.0 | 41.0 | 46.5 | 47.5 |
| one cloud GPU (class A), dynamic compile | B3-design | up | 26.0 | 35.0 | 30.5 | 39.8 | 40.8 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | down | 64.0 | 82.0 | 82.0 | 111.0 | 111.0 |
| one cloud GPU (class A), dynamic compile | DeepSeek-V3 | up | 64.0 | 82.0 | 83.0 | 101.7 | 102.7 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | down | 27.0 | 37.5 | 37.5 | 47.0 | 47.0 |
| one cloud GPU (class A), dynamic compile | MiniMax-M2 | up | 27.0 | 36.0 | 34.5 | 43.9 | 43.9 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | down | 34.0 | 48.0 | 47.0 | 59.6 | 59.6 |
| one cloud GPU (class A), dynamic compile | Qwen3-235B-A22B | up | 34.0 | 45.0 | 45.0 | 56.4 | 56.4 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | down | 16.0 | 23.0 | 21.5 | 26.3 | 25.3 |
| one cloud GPU (class A), dynamic compile | Qwen3-30B-A3B | up | 16.0 | 22.0 | 19.5 | 24.2 | 25.2 |
| one cloud GPU (class A), dynamic compile | T2-dense-fastpath | gate_up_all_experts | 62.0 | 105.0 | 87.0 | 118.5 | 118.5 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | down | 5.8 | 10.4 | 7.1 | 10.7 | 10.2 |
| one cloud GPU (class A), dynamic compile | T2-dryrun2 | up | 6.8 | 9.4 | 7.8 | 10.3 | 10.3 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | down | 19.5 | 30.0 | 30.0 | 36.9 | 36.9 |
| one cloud GPU (class A), static compile, fresh process per M | A1-design | up | 20.0 | 23.3 | 23.3 | 31.0 | 32.3 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | down | 25.0 | 40.5 | 41.5 | 47.5 | 46.5 |
| one cloud GPU (class A), static compile, fresh process per M | B3-design | up | 25.0 | 31.0 | 31.0 | 41.3 | 41.3 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | down | 64.0 | 82.0 | 82.0 | 111.0 | 111.0 |
| one cloud GPU (class A), static compile, fresh process per M | DeepSeek-V3 | up | 64.0 | 82.0 | 82.0 | 100.7 | 100.7 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | down | 27.0 | 37.5 | 38.0 | 47.5 | 47.5 |
| one cloud GPU (class A), static compile, fresh process per M | MiniMax-M2 | up | 27.0 | 35.0 | 35.0 | 44.4 | 44.4 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | down | 34.0 | 48.0 | 48.0 | 60.6 | 60.6 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-235B-A22B | up | 34.0 | 44.0 | 45.0 | 56.4 | 56.4 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | down | 14.0 | 20.5 | 21.5 | 26.3 | 27.3 |
| one cloud GPU (class A), static compile, fresh process per M | Qwen3-30B-A3B | up | 14.0 | 17.0 | 17.0 | 24.7 | 24.2 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dense-fastpath | gate_up_all_experts | 62.0 | 105.0 | 87.0 | 118.5 | 118.5 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | down | 5.8 | 7.1 | 7.1 | 9.7 | 9.7 |
| one cloud GPU (class A), static compile, fresh process per M | T2-dryrun2 | up | 5.8 | 8.3 | 8.3 | 10.8 | 10.8 |

### Numerical error

Relative Frobenius error against fp32 (same bf16 inputs, TF32 off), the largest over the shapes at M = 2048; `_emulated` rows are the quantized math in fp32 without the GPU kernel:

| GPU | inputs | arm | y | dx | dW | worst token row of y | worst token row of dx |
|---|---|---|---:|---:|---:|---:|---:|
| one cloud GPU (class A), dynamic compile | gauss | bf16 | 1.66e-03 | 1.66e-03 | 1.66e-03 | 1.86e-03 | 1.90e-03 |
| one cloud GPU (class A), dynamic compile | gauss | fp8_tensor | 3.76e-02 | 5.91e-02 | 5.91e-02 | 4.36e-02 | 7.00e-02 |
| one cloud GPU (class A), dynamic compile | gauss | fp8_row | 3.78e-02 | 3.78e-02 | 3.78e-02 | 4.35e-02 | 4.37e-02 |
| one cloud GPU (class A), dynamic compile | gauss | fp8_block | 3.70e-02 | 3.70e-02 | 3.65e-02 | 4.34e-02 | 4.33e-02 |
| one cloud GPU (class A), dynamic compile | gauss | fp8_block_triton | 3.70e-02 | 3.70e-02 | 3.65e-02 | 4.34e-02 | 4.33e-02 |
| one cloud GPU (class A), dynamic compile | gauss | fp8_tensor_emulated | 3.76e-02 | 5.91e-02 | 5.91e-02 | 4.35e-02 | 7.02e-02 |
| one cloud GPU (class A), dynamic compile | gauss | fp8_row_emulated | 3.77e-02 | 3.77e-02 | 3.77e-02 | 4.34e-02 | 4.36e-02 |
| one cloud GPU (class A), dynamic compile | gauss | fp8_block_emulated | 3.70e-02 | 3.70e-02 | 3.65e-02 | 4.35e-02 | 4.30e-02 |
| one cloud GPU (class A), dynamic compile | outlier | bf16 | 1.66e-03 | 1.66e-03 | 1.68e-03 | 1.93e-03 | 1.90e-03 |
| one cloud GPU (class A), dynamic compile | outlier | fp8_tensor | 3.79e-02 | 5.91e-02 | 5.91e-02 | 6.05e-02 | 7.00e-02 |
| one cloud GPU (class A), dynamic compile | outlier | fp8_row | 3.80e-02 | 3.78e-02 | 3.79e-02 | 6.16e-02 | 4.37e-02 |
| one cloud GPU (class A), dynamic compile | outlier | fp8_block | 3.03e-02 | 3.70e-02 | 3.65e-02 | 3.90e-02 | 4.33e-02 |
| one cloud GPU (class A), dynamic compile | outlier | fp8_block_triton | 3.03e-02 | 3.70e-02 | 3.65e-02 | 3.90e-02 | 4.33e-02 |
| one cloud GPU (class A), dynamic compile | outlier | fp8_tensor_emulated | 3.79e-02 | 5.91e-02 | 5.93e-02 | 6.05e-02 | 7.02e-02 |
| one cloud GPU (class A), dynamic compile | outlier | fp8_row_emulated | 3.79e-02 | 3.77e-02 | 3.78e-02 | 6.17e-02 | 4.36e-02 |
| one cloud GPU (class A), dynamic compile | outlier | fp8_block_emulated | 3.03e-02 | 3.70e-02 | 3.64e-02 | 3.88e-02 | 4.30e-02 |
| one cloud GPU (class A), dynamic compile | rowscale | bf16 | 1.66e-03 | 1.67e-03 | 1.67e-03 | 1.90e-03 | 1.91e-03 |
| one cloud GPU (class A), dynamic compile | rowscale | fp8_tensor | 3.77e-02 | 5.92e-02 | 5.92e-02 | 4.08e-01 | 7.00e-02 |
| one cloud GPU (class A), dynamic compile | rowscale | fp8_row | 3.79e-02 | 3.78e-02 | 3.78e-02 | 4.43e-02 | 4.48e-02 |
| one cloud GPU (class A), dynamic compile | rowscale | fp8_block | 3.71e-02 | 3.72e-02 | 3.15e-02 | 4.40e-02 | 4.37e-02 |
| one cloud GPU (class A), dynamic compile | rowscale | fp8_block_triton | 3.71e-02 | 3.72e-02 | 3.15e-02 | 4.40e-02 | 4.37e-02 |
| one cloud GPU (class A), dynamic compile | rowscale | fp8_tensor_emulated | 3.76e-02 | 5.92e-02 | 5.92e-02 | 4.08e-01 | 6.99e-02 |
| one cloud GPU (class A), dynamic compile | rowscale | fp8_row_emulated | 3.79e-02 | 3.78e-02 | 3.78e-02 | 4.43e-02 | 4.46e-02 |
| one cloud GPU (class A), dynamic compile | rowscale | fp8_block_emulated | 3.70e-02 | 3.71e-02 | 3.15e-02 | 4.39e-02 | 4.39e-02 |

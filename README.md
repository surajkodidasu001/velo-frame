# VeloFrame — Fast Video Diffusion via Distillation & Kernel Optimization

Building on [FastVideo](https://github.com/hao-ai-lab/FastVideo) (Hao AI Lab) to benchmark and
optimize inference for a distilled video diffusion model, then upstream the results.

## Compute setup

- **Primary:** Kaggle Notebooks (free NVIDIA T4 x2 or P100, 16GB VRAM, ~30 hrs/week)
- **Backup:** Google Colab free tier (T4, 16GB VRAM)
- No local GPU (Mac M1 Pro) — all GPU work happens on Kaggle/Colab.

## Plan

| Phase | What | Where it runs | Status |
|---|---|---|---|
| 1. Baseline | Run FastWan2.1-T2V-1.3B as-is. Record latency, peak VRAM, sample outputs. | Kaggle GPU | `notebooks/01_baseline_benchmark.ipynb` |
| 2. Distillation (stretch) | If time allows: small-scale DMD/self-forcing distillation demo, explicitly labeled as reduced-scale, not a from-scratch reproduction. | Kaggle GPU | Not started |
| 3. Kernel optimization | Profile the FastWan checkpoint, identify hotspots (attention layers), write/apply Triton kernels + torch.compile, measure before/after. | Kaggle GPU | Not started |
| 4. Upstream contribution | Open a PR to hao-ai-lab/FastVideo — benchmark script, kernel improvement, or bug fix. | GitHub | Not started |

**Core scope is Phases 1, 3, 4.** Phase 2 is a stretch goal only — see `docs/decision_log.md`
for why (short version: free-tier GPU hours are too scarce/interrupted for real distillation
training; that time is better spent on the kernel work that's most relevant to the target role).

## Repo layout

```
VeloFrame/
├── README.md
├── docs/
│   └── decision_log.md        # why we made the calls we made — useful for interview prep
├── notebooks/
│   └── 01_baseline_benchmark.ipynb   # upload this to Kaggle to run Phase 1
├── scripts/
│   ├── baseline_benchmark.py  # the actual benchmark logic, importable from the notebook or CLI
│   └── env_check.py           # verifies CUDA/GPU/FastVideo install before you burn GPU hours
└── results/
    └── .gitkeep               # baseline_YYYYMMDD.json + sample videos land here
```

## Quick start (on Kaggle)

1. Create a new Kaggle Notebook, enable GPU (Settings → Accelerator → GPU T4 x2 or P100).
2. Upload `notebooks/01_baseline_benchmark.ipynb` (or copy its cells in).
3. Upload `scripts/baseline_benchmark.py` and `scripts/env_check.py` as notebook inputs, or
   paste their contents into cells — Kaggle notebooks can't easily `pip install -e` a local
   package, so treat these as scripts you run inline.
4. Run all cells. Results (latency, peak VRAM, sample video, JSON summary) land in `results/`.

## Model

Starting model: [`FastVideo/FastWan2.1-T2V-1.3B-Diffusers`](https://huggingface.co/FastVideo/FastWan2.1-T2V-1.3B-Diffusers)
— already distilled to 3-step inference by FastVideo, fits in 16GB with CPU offload, and is the
right size for a free-tier GPU. The 14B variants need H100-class hardware and are out of scope.

## Results

**Phase 1 — Baseline:** FastVideo's published numbers for FastWan2.1-1.3B (3-step inference,
5s 480p video in ~21s on a single RTX 4090). Not self-reproduced — see `docs/decision_log.md`
for why.

**Phase 3 — Kernel profiling & optimization:**
- Profiled the DiT transformer directly (bypassing FastVideo's full pipeline, which OOMs on
  free-tier RAM — see Phase 4 below)
- Confirmed `scaled_dot_product_attention` accounts for **78.37%** of total CUDA compute time
  at this model's real shape (12 heads, 128 head_dim, ~32,760 tokens)
- Wrote a custom Triton flash-attention kernel from scratch, verified numerically correct
  (max diff 0.000031 vs. PyTorch's SDPA)
- First attempt (naive 64x64 blocks): 69,240ms — 113x slower than PyTorch's tuned CUTLASS
  kernel on T4
- Diagnosed the cause (register spilling on T4's limited shared memory) and tuned block size
  down to 32x32: **8,376ms — a 7.7x improvement**, though still ~14x slower than PyTorch's
  hand-optimized baseline
- Full honest result: a first-attempt custom kernel losing to a mature, hardware-tuned
  library kernel, with a demonstrated, diagnosed path to real improvement

**Phase 4 — Upstream contribution:** Found, root-caused, and reported a real bug in FastVideo's
own README quickstart example — it OOMs on any 16GB-RAM free-tier environment (Kaggle, Colab)
due to memory duplication during FastVideo's multi-process worker handoff. Verified a working
alternative using `diffusers` directly. Reported as
[hao-ai-lab/FastVideo#1755](https://github.com/hao-ai-lab/FastVideo/issues/1755).

**Bonus:** Got a full end-to-end pipeline working (text encoder + transformer + VAE, loaded
directly via `diffusers` to sidestep the same memory issue from Phase 4) and generated real
videos from text prompts on the same free Kaggle T4 session.

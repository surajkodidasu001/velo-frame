# Decision log

Keeping this so I can explain *why* the project is scoped this way, not just what it does —
this is the kind of thing that comes up in an interview ("why didn't you train it yourself?").

## Why FastWan2.1-1.3B, not the 14B model

The 1.3B distilled checkpoint fits in 16GB VRAM (T4/P100, free-tier Kaggle GPUs) with CPU
offload. The 14B variants are built for H100-class hardware. Since the goal is to demonstrate
kernel optimization and distillation understanding — not to train the biggest model available —
the 1.3B model is the right scope for the compute I actually have.

## Why Phase 2 (distillation) is a stretch goal, not core scope

Real DMD/self-forcing distillation training in FastVideo's own recipe uses ~600k synthetic
latents across a multi-GPU cluster over many hours. A free Kaggle session is capped at ~12
hours with 30 hrs/week total, on a single T4/P100. Attempting a full reproduction would mean:

- Spending most of the project's time budget on training instability and OOM debugging
- Producing a result that can't honestly be compared to FastVideo's published numbers
- Having less time left for the kernel optimization work, which is the part most directly
  relevant to the role I'm applying for

Instead, the core project starts from FastVideo's *already-distilled* checkpoint and puts the
effort into profiling and kernel-level optimization (Phase 3), which is both more tractable on
free compute and more aligned with the "GPU kernel optimization" line item in the job posting.

If time remains after Phase 3 and Phase 4, a small-scale distillation demo (reduced data,
reduced steps) is a reasonable stretch goal — but it gets presented explicitly as a
proof-of-concept, not as reproducing FastVideo's results.

## Why Kaggle over Colab as primary

Both offer free NVIDIA GPUs (T4, 16GB). Kaggle gives more predictable session length (up to
12 hours) and a weekly hour budget (30 hrs) without the idle-timeout unpredictability of Colab's
free tier. Colab is kept as backup for overflow work.

## Why we load the transformer directly instead of using FastVideo's VideoGenerator

In practice, FastVideo's `VideoGenerator.from_pretrained()` repeatedly crashed on Kaggle T4
sessions with an out-of-memory error, even after: (1) removing explicit CPU-offload arguments,
(2) forcing fp16 precision on all three pipeline components, and (3) a full factory reset between
attempts. The crash consistently happened *after* the text encoder finished loading, during the
handoff to FastVideo's `MultiProcExecutor` worker subprocess — this is architectural, not a
misconfiguration: FastVideo's primary execution model always spawns a separate worker process
to run the model, even for a single GPU, and that handoff appears to roughly double memory
pressure at exactly the moment Kaggle's system RAM (not VRAM) runs out.

We also tried switching to a P100 GPU as a quick test — that failed for an unrelated reason:
P100 is Pascal-generation hardware (compute capability sm_60), which the installed PyTorch build
no longer supports at all (`sm_75` is the oldest supported architecture). This ruled out P100
outright, independent of the RAM issue.

Given this, the practical fix was to stop trying to load FastVideo's full pipeline (text encoder
+ VAE + transformer + worker-process orchestration) and instead load just the DiT transformer
directly through `diffusers.WanTransformer3DModel.from_pretrained(..., subfolder="transformer")`.
This is not really a workaround — it's the standard way to do kernel-level profiling work, since
the thing Phase 3 actually optimizes (attention layers) lives entirely inside this one component.
It also sidesteps the T5 text encoder (the single largest memory consumer) and FastVideo's
process-handoff entirely, which is why it succeeds where the full pipeline didn't.

**Consequence for Phase 1:** we don't have a self-reproduced end-to-end video generation baseline
number from this project. Instead, Phase 1's baseline is FastVideo's own published numbers for
FastWan2.1-1.3B (from their HuggingFace model card / blog), cited explicitly as such. Phase 3's
before/after numbers *are* self-measured, at the component (transformer) level rather than
end-to-end — which is arguably more precise for isolating a kernel-level speedup anyway, since it
removes text-encoding and VAE-decoding time (which we didn't touch) from the measurement.

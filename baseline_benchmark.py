"""
Phase 1 — Baseline benchmark for VeloFrame.

Runs FastWan2.1-T2V-1.3B as-is and records the "before" numbers we need to
prove Phase 3's kernel optimizations actually helped:
  - wall-clock generation latency (per prompt, and average)
  - peak GPU memory (allocated + reserved)
  - sample videos, saved for visual quality reference

Run this on a Kaggle/Colab GPU session (T4/P100, 16GB is enough with offload).
Run scripts/env_check.py first.

Usage:
    python baseline_benchmark.py --num-prompts 3 --output-dir ../results
"""
import argparse
import gc
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import torch

# A small, varied prompt set. Keep this short on free-tier GPUs — each
# generation costs real session minutes. Expand once you trust the pipeline.
DEFAULT_PROMPTS = [
    "A curious raccoon peers through a vibrant field of yellow sunflowers, its eyes wide with interest.",
    "A slow-motion shot of coffee being poured into a white ceramic cup, steam rising.",
    "A red fox trots across a snowy forest clearing at dawn, breath visible in the cold air.",
]

MODEL_ID = "FastVideo/FastWan2.1-T2V-1.3B-Diffusers"


@dataclass
class RunResult:
    prompt: str
    latency_seconds: float
    peak_vram_allocated_gb: float
    peak_vram_reserved_gb: float
    output_path: str


def load_generator(cpu_offload: bool):
    """
    Lazily imports fastvideo so env_check.py can run without it installed yet.
    cpu_offload=True trades speed for VRAM headroom — turn it off if you have
    more than 16GB and want a faster/more representative baseline number.
    """
    from fastvideo import VideoGenerator

    return VideoGenerator.from_pretrained(
        MODEL_ID,
        num_gpus=1,
        dit_cpu_offload=cpu_offload,
        vae_cpu_offload=cpu_offload,
        text_encoder_cpu_offload=cpu_offload,
    )


def run_benchmark(prompts, output_dir: Path, cpu_offload: bool) -> list[RunResult]:
    output_dir.mkdir(parents=True, exist_ok=True)
    generator = load_generator(cpu_offload=cpu_offload)

    results = []
    for i, prompt in enumerate(prompts):
        torch.cuda.reset_peak_memory_stats()
        gc.collect()
        torch.cuda.empty_cache()

        start = time.perf_counter()
        video = generator.generate_video(
            prompt,
            return_frames=True,
            output_path=str(output_dir),
            save_video=True,
        )
        elapsed = time.perf_counter() - start

        peak_alloc = torch.cuda.max_memory_allocated() / (1024**3)
        peak_reserved = torch.cuda.max_memory_reserved() / (1024**3)

        result = RunResult(
            prompt=prompt,
            latency_seconds=round(elapsed, 3),
            peak_vram_allocated_gb=round(peak_alloc, 3),
            peak_vram_reserved_gb=round(peak_reserved, 3),
            output_path=f"{output_dir}/prompt_{i:02d}.mp4",
        )
        results.append(result)
        print(
            f"[{i + 1}/{len(prompts)}] {elapsed:.1f}s | "
            f"peak {peak_alloc:.2f}GB alloc / {peak_reserved:.2f}GB reserved | "
            f"'{prompt[:50]}...'"
        )

    return results


def summarize(results: list[RunResult]) -> dict:
    latencies = [r.latency_seconds for r in results]
    peaks = [r.peak_vram_allocated_gb for r in results]
    return {
        "model": MODEL_ID,
        "num_runs": len(results),
        "avg_latency_seconds": round(sum(latencies) / len(latencies), 3),
        "min_latency_seconds": round(min(latencies), 3),
        "max_latency_seconds": round(max(latencies), 3),
        "avg_peak_vram_gb": round(sum(peaks) / len(peaks), 3),
        "max_peak_vram_gb": round(max(peaks), 3),
        "runs": [asdict(r) for r in results],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-prompts", type=int, default=3, help="How many of the default prompts to run")
    parser.add_argument("--output-dir", type=str, default="../results", help="Where videos + JSON summary land")
    parser.add_argument(
        "--no-cpu-offload",
        action="store_true",
        help="Disable CPU offload (needs >16GB VRAM, gives a faster/more representative number)",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU visible. Run scripts/env_check.py to diagnose.")

    prompts = DEFAULT_PROMPTS[: args.num_prompts]
    output_dir = Path(args.output_dir)

    results = run_benchmark(prompts, output_dir, cpu_offload=not args.no_cpu_offload)
    summary = summarize(results)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    summary_path = output_dir / f"baseline_{timestamp}.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print(f"Avg latency:   {summary['avg_latency_seconds']}s")
    print(f"Avg peak VRAM: {summary['avg_peak_vram_gb']}GB")
    print(f"Summary saved to: {summary_path}")
    print("=" * 60)
    print("\nThis is your 'before' number for Phase 3. Keep this JSON file safe.")


if __name__ == "__main__":
    main()

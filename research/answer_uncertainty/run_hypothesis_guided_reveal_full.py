"""Launch the complete 25-epoch, 10-seed reveal experiment on one or more GPUs.

Each GPU worker runs whole seeds independently. Completed archives are published
only after that worker returns successfully. Restarting the launcher skips them.
"""
import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from sequential_cifar_student import HERE


def validate_cache(cache, seeds):
    config = json.loads((cache / "configuration.json").read_text())
    if config["sizes"] != [30000, 15000, 5000, 10000] or config["checkpoints"] != [8, 20] or config["smoke"]:
        raise ValueError("Expected the original full CIFAR caches, checkpoints 8 and 20.")
    for seed in seeds:
        file = cache / f"seed_{seed}.npz"
        if not file.is_file():
            raise FileNotFoundError(file)


def complete(out, seed):
    return all((out / f"seed_{seed}.{extension}").is_file() for extension in ("npz", "json"))


def run_worker(gpu, seeds, args, out):
    env = os.environ.copy()
    # GPU indices refer to the launcher's visible device list.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    physical = visible.split(",")[gpu].strip() if visible else str(gpu)
    env["CUDA_VISIBLE_DEVICES"] = physical
    env["OMP_NUM_THREADS"] = str(args.threads)
    env["MKL_NUM_THREADS"] = str(args.threads)
    for seed in seeds:
        if complete(out, seed):
            print(f"GPU {gpu}: skipping completed seed {seed}", flush=True)
            continue
        work = out / "workers" / f"seed_{seed}"
        work.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, "-B", str(HERE / "hypothesis_guided_reveal.py"),
            "--data", str(args.data), "--cache", str(args.cache),
            "--out", str(work), "--device", "cuda",
            "--start", str(seed), "--seeds", "1",
            "--epochs", "25", "--source-epochs", "25",
            "--permutations", "100", "--threads", str(args.threads),
        ]
        print(f"GPU {gpu}: starting seed {seed}; log {work / 'train.log'}", flush=True)
        if not complete(work, seed):
            with (work / "train.log").open("a") as log:
                subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        meta = json.loads((work / "configuration.json").read_text())
        if meta["epochs"] != 25 or meta["source_epochs"] != 25 or meta["permutations"] != 100 or meta["smoke"] or meta["pilot"]:
            raise ValueError(f"Worker {seed} used an unexpected protocol.")
        for ext in ("npz", "json"):
            shutil.copy2(work / f"seed_{seed}.{ext}", out / f"seed_{seed}.{ext}.tmp")
            (out / f"seed_{seed}.{ext}.tmp").replace(out / f"seed_{seed}.{ext}")
        print(f"GPU {gpu}: completed seed {seed}", flush=True)


def publish_report(out, remote):
    """Publish only the completed experiment's compact report artifacts."""
    out = out.resolve()
    repo = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=HERE, text=True).strip()).resolve()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=repo, text=True).strip()
    if not branch:
        raise RuntimeError("Publication requires a checked-out branch.")
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=repo).returncode:
        raise RuntimeError("The Git index contains staged changes. Resolve them before publishing the report.")
    names = [
        "hypothesis_guided_reveal_report.md", "hypothesis_guided_reveal_summary.json",
        "hypothesis_guided_reveal_effects.png", "hypothesis_guided_reveal_recovery_damage.png",
        "hypothesis_guided_reveal_calibration.png", "hypothesis_guided_reveal_heatmaps.png",
        "configuration.json", *(f"seed_{seed}.json" for seed in range(200, 210)),
    ]
    paths = []
    for name in names:
        path = out / name
        if not path.is_file():
            raise FileNotFoundError(path)
        paths.append(str(path.relative_to(repo)))
    subprocess.run(["git", "add", "--", *paths], cwd=repo, check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=repo).returncode:
        subprocess.run(["git", "commit", "-m", "Publish full hypothesis-guided reveal experiment results"], cwd=repo, check=True)
    subprocess.run(["git", "push", remote, f"HEAD:refs/heads/{branch}"], cwd=repo, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing data_batch_1 … test_batch")
    parser.add_argument("--cache", type=Path, default=HERE / "sequential_cifar_cache")
    parser.add_argument("--out", type=Path, default=HERE / "hypothesis_guided_reveal_results")
    parser.add_argument("--gpus", default="all", help="Comma-separated visible CUDA indices or all")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads per worker")
    parser.add_argument("--publish", action="store_true", help="Commit and push the complete report, figures and compact JSON on the current branch")
    parser.add_argument("--remote", default="origin", help="Git remote for --publish")
    parser.add_argument("--no-report", action="store_true", help="Collect results without generating the consolidated report")
    args = parser.parse_args()
    if args.publish and args.no_report:
        parser.error("--publish requires the consolidated report")
    args.data = args.data.resolve()
    args.cache = args.cache.resolve()
    out = args.out.resolve()
    seeds = list(range(200, 210))
    for name in [*(f"data_batch_{i}" for i in range(1, 6)), "test_batch"]:
        if not (args.data / name).is_file():
            raise FileNotFoundError(args.data / name)
    validate_cache(args.cache, seeds)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch and a visible NVIDIA GPU are required for this launcher.")
    gpus = list(range(torch.cuda.device_count())) if args.gpus == "all" else [int(g) for g in args.gpus.split(",")]
    if not gpus or len(set(gpus)) != len(gpus) or any(g < 0 or g >= torch.cuda.device_count() for g in gpus):
        raise ValueError("Invalid visible GPU indices")
    out.mkdir(parents=True, exist_ok=True)
    existing = out / "configuration.json"
    if existing.exists():
        state = json.loads(existing.read_text())
        if state.get("pilot") or state.get("smoke") or state["epochs"] != 25:
            raise ValueError("Choose a fresh full-run output directory. The given directory contains a pilot or smoke run.")
    for gpu in gpus:
        print(f"GPU {gpu}: {torch.cuda.get_device_name(gpu)}", flush=True)
    pending = [seed for seed in seeds if not complete(out, seed)]
    if pending:
        assignments = [pending[i::len(gpus)] for i in range(len(gpus))]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            jobs = [pool.submit(run_worker, gpu, work, args, out) for gpu, work in zip(gpus, assignments) if work]
            for job in concurrent.futures.as_completed(jobs):
                job.result()
    if not all(complete(out, seed) for seed in seeds):
        raise RuntimeError("Some expected seed archives are missing.")
    worker_meta = sorted((out / "workers").glob("seed_*/configuration.json"))
    if worker_meta:
        config = json.loads(worker_meta[0].read_text())
        config.update(start=200, seeds=10, out=str(out), data=str(args.data), cache=str(args.cache),
                      gpu_indices=gpus, gpu_names=[torch.cuda.get_device_name(g) for g in gpus])
        (out / "configuration.json").write_text(json.dumps(config, indent=2))
    elif not existing.exists():
        raise RuntimeError("Cannot find experiment configuration.")
    if not args.no_report:
        subprocess.run([sys.executable, "-B", str(HERE / "summarize_hypothesis_guided_reveal.py"),
                        "--results", str(out), "--out", str(out), "--data", str(args.data)], check=True)
    if args.publish:
        publish_report(out, args.remote)
    print(f"All ten seeds completed: {out}", flush=True)


if __name__ == "__main__":
    main()

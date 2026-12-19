# Full hypothesis-guided reveal experiment on L40

This run follows [the experiment specification](hypothesis_guided_reveal_spec.md). It uses ten previously trained CIFAR-10 student seeds (200–209), all prescribed controls, 25 acquisition and belief epochs, and 100 exchanges/permutations. The launcher's default is one independent worker per visible CUDA GPU.

## Prepare the files

Clone or update the experiment branch locally and on the GPU machine. From an existing Git checkout use:

```sh
git fetch origin
git switch --track origin/codex/hypothesis-guided-reveal-l40
```

If that branch already exists locally, use `git switch codex/hypothesis-guided-reveal-l40` and pull it. The raw CIFAR-10 Python batches and frozen student caches must be available on the GPU machine. They are excluded from Git because their combined size is approximately 2.7 GiB. The original source data must have the same label order and split hashes.

From the Mac repository root, if the L40 SSH alias is available and the GPU checkout is at `~/CV-2026`, transfer these inputs (adjust the host and paths for your machine).

```sh
ssh temp4L40 'mkdir -p ~/CV-2026/research/answer_uncertainty/sequential_cifar_cache ~/cifar-10-batches-py'
rsync -avP research/answer_uncertainty/sequential_cifar_cache/ temp4L40:~/CV-2026/research/answer_uncertainty/sequential_cifar_cache/
rsync -avP ../ac-models/data/cifar-10-batches-py/ temp4L40:~/cifar-10-batches-py/
```

The launcher verifies the expected cache metadata, and every worker verifies the original split hashes, label order, and feature dimensions.

## Run

Use an environment with CUDA-enabled PyTorch, NumPy, SciPy and Matplotlib. The reference run used PyTorch 2.8.0. Confirm your CUDA environment first.

```sh
nvidia-smi
python3 -c 'import torch, numpy, scipy, matplotlib; print(torch.__version__, torch.cuda.device_count())'
```

From the remote repository root, run in a persistent shell such as tmux.

```sh
python3 -B research/answer_uncertainty/run_hypothesis_guided_reveal_full.py \
  --data "$HOME/cifar-10-batches-py" \
  --gpus all --threads 4 --publish
```

Use `--gpus 0,1,2,3` to explicitly assign four visible devices, or `--gpus 0` for one GPU. `CUDA_VISIBLE_DEVICES` can restrict the devices before launch. Set the CPU thread count according to host capacity. Each worker logs in `hypothesis_guided_reveal_results/workers/seed_XXX/train.log`.

The launcher resumes at the seed level. Completed seeds are skipped on restart. The per-image NPZ archives and worker staging directories remain local to the remote server.

## Report and push

When all ten seeds finish successfully, the launcher assembles the detailed Markdown report, four figures, configuration, compact summary JSON and ten per-seed JSON summaries in `research/answer_uncertainty/hypothesis_guided_reveal_results/`. With `--publish` it stages exactly those deliverables, commits them on the currently checked-out branch, and pushes that branch to `origin`. The Git index must be free of unrelated staged changes. Configure Git author identity and push authentication first.

If the push fails, the local commit and artifacts are preserved. Running `git push origin HEAD` from the remote checkout retries publication. If report generation fails, rerun the original launcher command and it will reuse the completed models. To collect raw arrays, use rsync separately. Pull the experiment branch to obtain the pushed reports.

The report describes both the 3,000-image internal replication and the locked 10,000-image official CIFAR-10 replication. It includes seed-level t intervals and crossed bootstrap intervals, forced and optional acquisition performance, identity interventions, comparison with matched direct and concatenation controls, conditional response quality, and selected examples. The original 3-epoch Mac pilot (one completed seed) is prior preliminary evidence and is excluded from the full run.

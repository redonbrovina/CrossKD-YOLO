# Benchmark instructions: CrossKD for YOLO11

These instructions are for an AI agent (or a person) running the pre-experiment benchmarks on the RTX 5050 laptop. They measure what the training plan needs before any real training starts: whether the setup is correct, how fast each distillation configuration trains, how much GPU memory it needs, and how large the loss terms are.

**Do not start any real training run.** The output of this work is a filled-in report, `experiments/results/BENCHMARK_REPORT.md`. The owner (Redon) uses it to choose the teacher model, subset size, number of epochs and loss weights.

## Rules

1. Follow the steps in order. Do not skip a step, and do not reorder them.
2. Do not edit anything under `ultralytics/` or `tests/`. Only create files under `experiments/results/`, `experiments/data/` and `experiments/runs_benchmark/`.
3. Do not commit, push, merge, or delete files. Leave version control to the owner.
4. Never invent or estimate a number. Every number in the report must come from a CSV file written by the scripts, or be computed from those numbers with Python (Step 9 shows how).
5. If a step fails and the "If something goes wrong" section does not cover it, stop. Write what you ran, the full error message and what you already tried into the report under "Problems", and end there.
6. Run every command from the repository root (the folder that contains `pyproject.toml`). The commands work the same in PowerShell, cmd and bash.
7. Write down the start and end time of every step, the exact command, and anything unusual in the console output (warnings about memory, batch size changes, slow data loading).

## The scripts

All three scripts are in `experiments/` and have been tested. Use them as they are.

| Script | What it does | Output |
| --- | --- | --- |
| `make_subset.py` | Picks a fixed random subset of COCO train images and writes dataset YAML files | `experiments/data/*.yaml` and `*.txt` |
| `eval_teachers.py` | Validates pretrained YOLO11 models and records mAP and validation time | `experiments/results/eval_teachers.csv` |
| `benchmark_speed.py` | Trains a YOLO11n student for a fixed number of batches per configuration and records speed, memory and loss values | `experiments/results/*.csv` |

`benchmark_speed.py` knows these configuration names:

| Name | Teacher | `distill_method` |
| --- | --- | --- |
| `baseline` | none | none (normal training) |
| `feature_s`, `feature_m`, `feature_x` | `yolo11s.pt`, `yolo11m.pt`, `yolo11x.pt` | `feature` |
| `crosskd_s`, `crosskd_m`, `crosskd_x` | same | `crosskd` |
| `crosskd_feature_s`, `crosskd_feature_m`, `crosskd_feature_x` | same | `crosskd_feature` |

Each configuration runs in a separate process. A failure is recorded as a row with `status` other than `ok`, and the script moves on to the next configuration.

## Step 0: Check the machine

1. Plug the laptop into power. Set Windows power mode to "Best performance". Close games, browsers with video, and anything else that uses the GPU. Make sure the laptop will not sleep for at least 4 hours.
2. Check free disk space. COCO needs about 45 GB free during download and unpacking.
3. Run:

    ```bash
    nvidia-smi
    python -c "import torch, ultralytics; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), ultralytics.__file__)"
    ```

4. Check all of these:
    - `torch.cuda.is_available()` is `True`.
    - `torch.__version__` is 2.7.0 or newer, and `torch.version.cuda` is 12.8 or newer.
    - The device capability is `(12, 0)`.
    - `ultralytics.__file__` points inside this repository, not into `site-packages`. If it points to `site-packages`, run `pip install -e .` from the repository root and check again.
5. If any check fails, stop. PyTorch builds with CUDA older than 12.8 do not support this GPU. Report the output.
6. Run the distillation tests:

    ```bash
    pytest tests/test_engine.py -k "distill or crosskd"
    pytest tests/test_cli.py -k distill
    ```

    All must pass. If any fails, stop and report the output.

7. Record in the report: GPU name, driver version and VRAM (from `nvidia-smi`), torch and CUDA versions, OS, CPU, system RAM, and the test results.

## Step 1: Download COCO

Run:

```bash
python -c "from ultralytics.data.utils import check_det_dataset; print(check_det_dataset('coco.yaml')['path'])"
```

This downloads about 20 GB (labels, train2017 and val2017) into the Ultralytics datasets folder and prints its location. It can take hours. If it is interrupted, run it again.

Record the printed path in the report.

## Step 2: Build the subset

Run:

```bash
python experiments/make_subset.py --data coco.yaml --size 20000 --seed 0 --tiny-val 64
```

Expected output: `train subset: 20000 of 118287 images, val: 5000, tiny val: 64`, then two YAML paths:

- `experiments/data/coco_subset_20000_seed0.yaml`: the subset with the full 5000-image val set. Used for real training later.
- `experiments/data/coco_subset_20000_seed0_bench.yaml`: the same subset with a 64-image val set. Used for all benchmarks below.

The total train image count may differ slightly from 118287. Record the actual numbers.

## Step 3: Check the evaluation pipeline

Run:

```bash
python experiments/eval_teachers.py --data coco.yaml --models yolo11n.pt yolo11s.pt yolo11m.pt yolo11x.pt --batch 16
```

The weights download automatically. Each model is validated on the full COCO val2017 (5000 images). Results go to `experiments/results/eval_teachers.csv`.

Compare `map50_95` with these published values:

| Model | Published mAP50-95 |
| --- | --- |
| yolo11n.pt | 0.395 |
| yolo11s.pt | 0.470 |
| yolo11m.pt | 0.515 |
| yolo11x.pt | 0.547 |

A difference of up to 0.005 is normal. If any model differs by more than 0.010, stop and report it, because the evaluation setup would then be wrong.

If `yolo11x.pt` runs out of memory, run it alone again with `--batch 4`.

Also record `val_seconds` for `yolo11n.pt`. It is about how long the per-epoch validation will take during real training.

## Step 4: Find the best data-loading settings

The GPU can only train as fast as the CPU prepares images. Run the baseline with different worker counts:

```bash
python experiments/benchmark_speed.py --data experiments/data/coco_subset_20000_seed0_bench.yaml --configs baseline --workers 2 --out experiments/results/loader.csv
python experiments/benchmark_speed.py --data experiments/data/coco_subset_20000_seed0_bench.yaml --configs baseline --workers 4 --out experiments/results/loader.csv
python experiments/benchmark_speed.py --data experiments/data/coco_subset_20000_seed0_bench.yaml --configs baseline --workers 8 --out experiments/results/loader.csv
```

Then, only if the machine has at least 32 GB of RAM, also run:

```bash
python experiments/benchmark_speed.py --data experiments/data/coco_subset_20000_seed0_bench.yaml --configs baseline --workers 8 --cache ram --out experiments/results/loader.csv
```

If Ultralytics prints that there is not enough RAM to cache the images, the run continues without the cache. Note that in the report.

Pick the setting with the highest `images_per_sec`. If two settings are within 5% of each other, pick the one with fewer workers and no cache. Use the chosen `--workers` (and `--cache`, if chosen) in every command from Step 5 onwards. In the commands below, replace `W` with the chosen worker count.

If a run fails with a `BrokenPipeError` or another multiprocessing error, record it and continue with the next worker count. If every count fails, try `--workers 0`.

## Step 5: Speed and memory for all configurations

Run all ten configurations at batch size 16:

```bash
python experiments/benchmark_speed.py --data experiments/data/coco_subset_20000_seed0_bench.yaml --workers W --batch 16 --out experiments/results/speed_b16.csv
```

This takes roughly 30 to 90 minutes. Each configuration trains for 30 warm-up batches plus 250 timed batches.

When it finishes, check every row of `speed_b16.csv`:

- `status` should be `ok`.
- `batch_used` should equal `batch_requested` (16). If it is smaller, Ultralytics ran out of GPU memory and halved the batch automatically. That row is then not comparable with the others.
- `peak_mem_reserved_gb` must not be close to the GPU's total memory. Note any row above 7.5 GB.

## Step 6: Rerun at a smaller batch if needed

Do this step only if any row in Step 5 has `batch_used` below 16 or a status other than `ok`.

Let `B` be the smallest `batch_used` among the failed rows, or 8 if a row has no `batch_used`. Run every configuration again at that batch, so all configurations have a comparable result at the same batch size:

```bash
python experiments/benchmark_speed.py --data experiments/data/coco_subset_20000_seed0_bench.yaml --workers W --batch B --out experiments/results/speed_bB.csv
```

Replace both `B`s with the number, for example `--batch 8 --out experiments/results/speed_b8.csv`. Then check the rows again as in Step 5. If configurations still fail at batch 8, run only the failing ones at batch 4, into a third file.

## Step 7: Check for thermal slowdown

A laptop GPU can slow down when it gets hot. Run the baseline again now that the machine has been busy for a while:

```bash
python experiments/benchmark_speed.py --data experiments/data/coco_subset_20000_seed0_bench.yaml --configs baseline --workers W --batch 16 --out experiments/results/thermal.csv
nvidia-smi --query-gpu=temperature.gpu,clocks.sm,clocks.max.sm,power.draw --format=csv
```

Compare `images_per_sec` with the baseline row from `speed_b16.csv`. If it is more than 10% lower, write in the report that the machine slows down under sustained load, and give both numbers.

## Step 8: Loss scale over the first 1000 batches

This shows how large the distillation losses are compared with the normal losses early in training. Redon needs it to choose the loss weights.

Use the YOLO11s and YOLO11m teachers. Skip a teacher here if its `crosskd_feature` configuration failed at every batch size in Steps 5 and 6.

```bash
python experiments/benchmark_speed.py --data experiments/data/coco_subset_20000_seed0_bench.yaml --configs crosskd_feature_s crosskd_feature_m --workers W --batch 16 --iters 1000 --log-every 50 --out experiments/results/losses_b16.csv
```

If batch 16 did not work for these configurations in Step 5, use the batch size that did work, and change the file name to match.

This writes one file per configuration, `experiments/results/losses_b16_losses_<config>.csv`, with the mean of each loss column for every 50 batches. Each file has the columns `box_loss`, `cls_loss`, `dfl_loss`, `kdcls_loss`, `kdbox_loss` and `dis_loss`.

## Step 9: Write the report

Create `experiments/results/BENCHMARK_REPORT.md` using the template below. Compute every derived number with a short Python script that reads the CSV files. Do not do arithmetic by hand. Save that script as `experiments/results/make_report_tables.py`, so the numbers can be checked.

**Budget formula.** For each configuration, at the batch size used in the report:

```text
hours_per_run = (subset_size * epochs / images_per_sec + epochs * val_seconds_yolo11n) / 3600
```

- `images_per_sec` comes from the speed CSV.
- `val_seconds_yolo11n` comes from `eval_teachers.csv`. It is the time for one full validation pass, which real training does once per epoch.

Compute it for subset sizes 10000, 20000 and 40000, and for 30, 50 and 100 epochs.

**Main-plan total.** Real training needs, per teacher: 1 `feature` run, 1 `crosskd` run and 1 `crosskd_feature` run, plus 3 `baseline` runs (3 seeds, shared by all teachers). For each teacher (s, m, x) compute:

```text
total_hours = 3 * hours(baseline) + hours(feature_T) + hours(crosskd_T) + hours(crosskd_feature_T)
```

Show it for every subset size and epoch combination, and also as nights of 10 hours.

**Loss-scale summary.** From each `*_losses_<config>.csv`, take the last 5 rows (the final 250 batches). Report the mean of each column. Then report these ratios: `kdcls_loss / cls_loss`, `kdbox_loss / dfl_loss`, and `dis_loss / (box_loss + cls_loss + dfl_loss)`. These ratios use the logged values, which already include each loss's weight.

### Report template

```markdown
# Benchmark report

Run by: <agent or person>, <start date and time> to <end date and time>

## Environment
| Item | Value |
| --- | --- |
| GPU | |
| VRAM | |
| Driver | |
| torch / CUDA | |
| OS | |
| CPU | |
| System RAM | |
| Repository commit | (output of `git rev-parse --short HEAD`) |
| Distillation tests | passed / failed |
| COCO path | |
| Subset | 20000 of N train images, seed 0 |

## Evaluation check (full val2017)
| Model | mAP50-95 | Published | Difference | mAP50 | Validation time (s) |
| --- | --- | --- | --- | --- | --- |

## Data loading (baseline, batch 16)
| Workers | Cache | Images/s |
| --- | --- | --- |
Chosen setting: workers=W, cache=...

## Speed and memory
One table per batch size that was run. Slowdown = baseline images/s divided by this configuration's images/s.
| Config | Status | Batch used | Images/s | Seconds per batch | Peak memory reserved (GB) | Slowdown vs baseline |
| --- | --- | --- | --- | --- | --- | --- |

## Thermal check
Baseline images/s at the start: ..., at the end: ..., change: ...%. GPU temperature and clock at the end: ...

## Budget estimate
One table per configuration and batch size: hours per run for each subset size (rows) and epoch count (columns).
Then one table per teacher with the main-plan total in hours and in 10-hour nights.

## Loss scale (mean of batches 751 to 1000)
| Config | box | cls | dfl | kdcls | kdbox | dis | kdcls/cls | kdbox/dfl | dis/(box+cls+dfl) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

## Problems
Every failure, warning, retry or deviation from these instructions, with the exact command and error message.
If there were none, write "None".
```

## If something goes wrong

| Symptom | What to do |
| --- | --- |
| `CUDA out of memory` and the run stops | Rerun that configuration alone with half the batch size, into a separate CSV. Record it. |
| Console shows "Reducing to batch=..." | Ultralytics halved the batch on its own. The row records `batch_used`. Handle it in Step 6. |
| `status` is `too_few_batches` | The subset is too small for the number of batches. This should not happen with 20000 images. Check that the correct YAML was used. |
| `status` is `crashed` or `error` | Read the `error` column and the console output above the `===` line for that configuration. Record both. Continue with the remaining steps if they do not depend on that configuration. |
| Download fails or stops | Run the Step 1 command again. It resumes or restarts the missing parts. |
| `BrokenPipeError` or a DataLoader worker error on Windows | Use fewer workers (Step 4), down to `--workers 0`. |
| Speed changes a lot between identical runs | Check that nothing else is using the GPU, the laptop is plugged in, and the power mode is "Best performance". Rerun once and report both numbers. |

## When you are done

Reply with:

1. The path to `experiments/results/BENCHMARK_REPORT.md`.
2. One sentence on whether every step completed.
3. The largest batch size at which all ten configurations ran with `status` `ok`.

Do not recommend a teacher, subset size, epoch count or loss weights. Those decisions belong to the owner.

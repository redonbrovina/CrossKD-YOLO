# Benchmark report

Run by: Claude Code (Sonnet 5.5), 2026-11-22 14:45 (+01:00) to 2026-11-24 01:30 (system clock; the earlier header time 18:30 was wrong). **Status: COMPLETE. Steps 0 to 9 are done. Step 5 ran at workers=1 (deviation from the chosen W=2, see Problems 14 to 18). The `feature_s` rerun and the `crosskd_feature_m` loss run were done by the agent on 2026-11-24 (Problems 19, 21). All tables below come from `experiments/results/make_report_tables.py`; its full output is in `experiments/results/report_tables_output.txt`.**

## Environment
| Item | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU, capability (12, 0) |
| VRAM | 8151 MiB |
| Driver | 610.91 (CUDA UMD 13.3) |
| torch / CUDA | 2.15.0+cu132 / 13.2, `cuda.is_available()` = True |
| OS | Microsoft Windows 11 Home 10.0.26300 |
| CPU | 13th Gen Intel Core i5-13420H |
| System RAM | 15.6 GB (below 32 GB, so the `--cache ram` run in Step 4 would be skipped) |
| Repository commit | effbce203 |
| Distillation tests | `test_engine.py`: 4 passed. `test_cli.py`: cannot run here (Application Control blocks `yolo.exe`), 6 failed with `WinError 4551`. Step 0 passed on the owner's substitute check (3 `entrypoint` commands, see Problems 5) |
| COCO path | `C:\Users\Victus\Desktop\Redoni\UBT\Tema\datasets\coco` (118287 train images, 5000 val images; 117266 train and 4952 val label files) |
| Subset | 20000 of 118287 train images, seed 0, val 5000, tiny val 64 (15:37:27 to 15:37:54) |
| Free disk (C:) | 192.7 GB at the start, 141.1 GB after the download and unpacking |
| `ultralytics.__file__` | inside the repository (`ultralytics\__init__.py`), as required |
| Power plan | Balanced at Step 0 (not changed by the agent). Owner's answer before Step 4: power mode is now "Best performance". Owner confirmed: laptop is plugged in, sleep is off while plugged in; the owner will keep it locked during the runs |
| CUDA Sysmem Fallback Policy | Before Step 4 the owner kept the default. Afterwards (before the manual reruns) the owner set "Prefer No Sysmem Fallback" for the kd-od `python.exe` (reported by the owner, not read by the agent). All Step 5 rows peaked at or below 5.9 GB reserved (max 5.859 GB, `crosskd_feature_x`), so they were not affected by the setting. The Step 3 anomaly (Problems 11) ran before the change |
| Heavy apps | Owner's answer before Step 4: Firefox, Steam and other heavy apps are closed; only Claude and the terminal are open |

Step 0 checks 1 to 4 passed, except that the power mode, being plugged in and sleep settings could not be verified or changed by the agent. Steam was listed as a graphics-process entry in `nvidia-smi` (0 MiB GPU memory used).

## Evaluation check (full val2017)
Source: `experiments/results/eval_teachers.csv`. Step 3 ran 15:38 to 16:19 (first run) and 16:24 to 16:26 (reruns).
| Model | Batch | mAP50-95 | Published | Difference | mAP50 | Validation time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| yolo11n.pt | 16 | 0.3888 | 0.395 | -0.0062 | 0.5461 | 114.4 (rerun); 1535.5 (first run) |
| yolo11s.pt | 16 | 0.4637 | 0.470 | -0.0063 | 0.6319 | 110.3 |
| yolo11m.pt | 16 | 0.5099 | 0.515 | -0.0051 | 0.6778 | 234.1 |
| yolo11x.pt | 4 | 0.5414 | 0.547 | -0.0056 | 0.7098 | 227.7 |

All differences are slightly beyond the "normal" 0.005 but below the 0.010 stop limit. The `yolo11n` validation time for the budget is the rerun value, 114.4 s. The first value (1535.5 s) was probably inflated by one-time first-run work such as caching; this was not confirmed. The CSV keeps both rows.

## Data loading (baseline, batch 16)
Source: `experiments/results/loader.csv`. Step 4 ran 18:14 to 18:18, started by the agent at the owner's request (see Problems 13). Command: `$env:PYTHONUTF8=1; $env:PYTHONIOENCODING="utf-8"; python experiments/benchmark_speed.py --data experiments/data/coco_subset_20000_seed0_bench.yaml --configs baseline --workers N --out experiments/results/loader.csv`. The `--cache ram` run was skipped because system RAM (15.6 GB) is below 32 GB.

| Workers | Cache | Status | Batch used | Images/s | Seconds per batch | Peak memory reserved (GB) | Run time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | none | ok | 16 | 89.77 | 0.1782 | 2.63 | 18:14:08 to 18:15:19 |
| 4 | none | ok | 16 | 88.88 | 0.18 | 2.63 | 18:15:26 to 18:16:44 |
| 8 | none | ok | 16 | 85.02 | 0.1882 | 2.63 | 18:16:48 to 18:18:21 |

Chosen setting: workers=2, cache=none. Workers=2 has the highest images/s. Workers=4 is 1.0% lower and workers=8 is 5.3% lower (computed from the CSV). No run was stopped for RAM. One RAM reading, taken during the workers=2 run, was 69.7% used.

## Speed and memory
Source: `speed_b16_w1.csv` (all 10 configs at workers=1, batch 16, 30 warm-up + 250 timed batches), with the `feature_s` row replaced by the rerun in `speed_b16_w1_rerun.csv`. Slowdown = workers=1 baseline images/s (63.28) divided by this configuration's images/s. Rows from `loader.csv`, `ramcheck.csv` and `speed_b16.csv` (workers=2 baseline, 93.25 images/s) are not mixed in, because they used a different worker count. Step 6 was not needed (all `batch_used` = 16, all `status` ok), so the largest batch with all ten configs ok is 16.

| Config | Status | Batch used | Images/s | Seconds per batch | Peak memory reserved (GB) | Slowdown vs baseline |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | ok | 16 | 63.28 | 0.2529 | 2.63 | 1.00x |
| feature_s | ok | 16 | 56.71 | 0.2821 | 2.993 | 1.12x |
| feature_m | ok | 16 | 47.72 | 0.3353 | 3.492 | 1.33x |
| feature_x | ok | 16 | 29.36 | 0.545 | 4.087 | 2.16x |
| crosskd_s | ok | 16 | 57.82 | 0.2767 | 3.746 | 1.09x |
| crosskd_m | ok | 16 | 41.47 | 0.3859 | 4.236 | 1.53x |
| crosskd_x | ok | 16 | 25.9 | 0.6179 | 4.972 | 2.44x |
| crosskd_feature_s | ok | 16 | 54.79 | 0.292 | 4.01 | 1.15x |
| crosskd_feature_m | ok | 16 | 38.83 | 0.412 | 4.786 | 1.63x |
| crosskd_feature_x | ok | 16 | 23.96 | 0.6679 | 5.859 | 2.64x |

**`feature_s` note:** the table uses the rerun, 56.71 images/s (2026-11-24, Problems 19). The original value in `speed_b16_w1.csv` was 41.52 images/s (slowdown 1.52x); it is not used. The rerun is 36.6% higher (computed by the script). The original ran with about 600 MB of available RAM, so paging is the likely reason (inferred, not confirmed).

**Extra checks (script output):**
- Rows with `peak_mem_reserved_gb` above 7.9: none. Highest is `crosskd_feature_x` at 5.859 GB (VRAM is 8151 MiB). No row is above 7.5 GB.
- Rows more than 2x slower than another config with the same teacher (by seconds per batch): none. Largest ratio within a teacher: s 1.06x, m 1.23x (`crosskd_feature_m` vs `feature_m`), x 1.23x (`crosskd_feature_x` vs `feature_x`).

## Thermal check
Source: `thermal.csv` vs the workers=1 baseline in `speed_b16_w1.csv`. Baseline images/s at the start: 63.28, at the end: 64.99, change: +2.7% (no slowdown; the limit in the instructions is -10%). GPU temperature and clock at the end: 68 C and 0 MHz current SM clock (max 3090 MHz), 14.08 W; the reading was taken after the run ended, so it shows an idle GPU (Problems 18).

## Budget estimate
Formula: `hours_per_run = (subset_size * epochs / images_per_sec + epochs * val_seconds_yolo11n) / 3600`, with images/s from the speed table above (batch 16, workers=1) and `val_seconds_yolo11n` = 114.4 s. The 1535.5 s row of `eval_teachers.csv` is excluded: it is the first run, probably inflated by one-time work such as caching (not confirmed), and the rerun measured 114.4 s with identical mAP. One night = 10 hours.

**Note:** the budget assumes workers=1. A workers=2 baseline was faster (93.25 vs 63.28 images/s, `speed_b16.csv` vs `speed_b16_w1.csv`, ratio 1.47x), so these are upper bounds if RAM allows more workers in real training.

#### baseline (hours per run)
| Subset \ Epochs | 30 | 50 | 100 |
| --- | --- | --- | --- |
| 10000 | 2.3 | 3.8 | 7.6 |
| 20000 | 3.6 | 6.0 | 12.0 |
| 40000 | 6.2 | 10.4 | 20.7 |

#### feature_s (hours per run)
| Subset \ Epochs | 30 | 50 | 100 |
| --- | --- | --- | --- |
| 10000 | 2.4 | 4.0 | 8.1 |
| 20000 | 3.9 | 6.5 | 13.0 |
| 40000 | 6.8 | 11.4 | 22.8 |

#### feature_m (hours per run)
| Subset \ Epochs | 30 | 50 | 100 |
| --- | --- | --- | --- |
| 10000 | 2.7 | 4.5 | 9.0 |
| 20000 | 4.4 | 7.4 | 14.8 |
| 40000 | 7.9 | 13.2 | 26.5 |

#### feature_x (hours per run)
| Subset \ Epochs | 30 | 50 | 100 |
| --- | --- | --- | --- |
| 10000 | 3.8 | 6.3 | 12.6 |
| 20000 | 6.6 | 11.0 | 22.1 |
| 40000 | 12.3 | 20.5 | 41.0 |

#### crosskd_s (hours per run)
| Subset \ Epochs | 30 | 50 | 100 |
| --- | --- | --- | --- |
| 10000 | 2.4 | 4.0 | 8.0 |
| 20000 | 3.8 | 6.4 | 12.8 |
| 40000 | 6.7 | 11.2 | 22.4 |

#### crosskd_m (hours per run)
| Subset \ Epochs | 30 | 50 | 100 |
| --- | --- | --- | --- |
| 10000 | 3.0 | 4.9 | 9.9 |
| 20000 | 5.0 | 8.3 | 16.6 |
| 40000 | 9.0 | 15.0 | 30.0 |

#### crosskd_x (hours per run)
| Subset \ Epochs | 30 | 50 | 100 |
| --- | --- | --- | --- |
| 10000 | 4.2 | 7.0 | 13.9 |
| 20000 | 7.4 | 12.3 | 24.6 |
| 40000 | 13.8 | 23.0 | 46.1 |

#### crosskd_feature_s (hours per run)
| Subset \ Epochs | 30 | 50 | 100 |
| --- | --- | --- | --- |
| 10000 | 2.5 | 4.1 | 8.2 |
| 20000 | 4.0 | 6.7 | 13.3 |
| 40000 | 7.0 | 11.7 | 23.5 |

#### crosskd_feature_m (hours per run)
| Subset \ Epochs | 30 | 50 | 100 |
| --- | --- | --- | --- |
| 10000 | 3.1 | 5.2 | 10.3 |
| 20000 | 5.2 | 8.7 | 17.5 |
| 40000 | 9.5 | 15.9 | 31.8 |

#### crosskd_feature_x (hours per run)
| Subset \ Epochs | 30 | 50 | 100 |
| --- | --- | --- | --- |
| 10000 | 4.4 | 7.4 | 14.8 |
| 20000 | 7.9 | 13.2 | 26.4 |
| 40000 | 14.9 | 24.8 | 49.6 |

#### Main-plan total, teacher s: 3*baseline + feature_s + crosskd_s + crosskd_feature_s
| Subset \ Epochs | 30 (h / nights) | 50 (h / nights) | 100 (h / nights) |
| --- | --- | --- | --- |
| 10000 | 14.1 h / 1.4 | 23.5 h / 2.4 | 47.0 h / 4.7 |
| 20000 | 22.5 h / 2.2 | 37.5 h / 3.7 | 74.9 h / 7.5 |
| 40000 | 39.2 h / 3.9 | 65.4 h / 6.5 | 130.8 h / 13.1 |

#### Main-plan total, teacher m: 3*baseline + feature_m + crosskd_m + crosskd_feature_m
| Subset \ Epochs | 30 (h / nights) | 50 (h / nights) | 100 (h / nights) |
| --- | --- | --- | --- |
| 10000 | 15.6 h / 1.6 | 26.0 h / 2.6 | 51.9 h / 5.2 |
| 20000 | 25.4 h / 2.5 | 42.4 h / 4.2 | 84.8 h / 8.5 |
| 40000 | 45.1 h / 4.5 | 75.2 h / 7.5 | 150.4 h / 15.0 |

#### Main-plan total, teacher x: 3*baseline + feature_x + crosskd_x + crosskd_feature_x
| Subset \ Epochs | 30 (h / nights) | 50 (h / nights) | 100 (h / nights) |
| --- | --- | --- | --- |
| 10000 | 19.2 h / 1.9 | 32.0 h / 3.2 | 64.0 h / 6.4 |
| 20000 | 32.7 h / 3.3 | 54.5 h / 5.4 | 109.0 h / 10.9 |
| 40000 | 59.7 h / 6.0 | 99.4 h / 9.9 | 198.9 h / 19.9 |

Note: the budget assumes workers=1. A workers=2 baseline was faster (93.25 vs 63.28 images/s, speed_b16.csv vs speed_b16_w1.csv), ratio 1.47x, so these are upper bounds if RAM allows more workers in real training.

## Loss scale (mean of the last 5 rows of each losses file)
Sources: `losses_b16_losses_crosskd_feature_s.csv` (owner/agent run, 01:07) and `losses_b16_m_losses_crosskd_feature_m.csv` (agent run, 01:21 to 01:29, Problems 21). The last 5 rows of both files have `iter` = 830, 880, 930, 980, 1030 as written by the script (the `iter` column runs past 1000; not investigated, so the template label "batches 751 to 1000" is approximate). Logged values already include each loss's weight.

| Config | box | cls | dfl | kdcls | kdbox | dis | kdcls/cls | kdbox/dfl | dis/(box+cls+dfl) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| crosskd_feature_s | 3.462 | 5.458 | 3.783 | 3.820 | 4.562 | 8.755 | 0.700 | 1.206 | 0.689 |
| crosskd_feature_m | 3.460 | 5.476 | 3.771 | 3.912 | 4.889 | 7.548 | 0.714 | 1.297 | 0.594 |

## Problems

1. **`pytest` was missing** from the `kd-od` conda environment (`pytest : The term 'pytest' is not recognized`, then `No module named pytest`). Deviation from the instructions: the agent ran `python -m pip install pytest`, which installed pytest 9.2.0 (plus pluggy, iniconfig, colorama, pygments). No repository files were changed.

2. **`pytest tests/test_engine.py -k "distill or crosskd"`** (run as `python -m pytest ...`): **4 passed**, 29 deselected, 53.97 s.

3. **`pytest tests/test_cli.py -k distill`** (run as `python -m pytest ...`): **4 passed, 2 failed**, 40 deselected, 135.80 s.
   - Failed: `tests/test_cli.py::test_distill_crosskd[crosskd]`
   - Failed: `tests/test_cli.py::test_distill_crosskd[crosskd_feature]`
   - Error: `subprocess.CalledProcessError: Command '['yolo', 'train', 'detect', 'model=yolo11n.yaml', 'distill_model=C:\\Users\\Victus\\Desktop\\Redoni\\UBT\\Tema\\Knowledge-Distillation-OD\\weights\\yolo11s.pt', 'distill_method=crosskd_feature', 'data=coco8.yaml', 'imgsz=32', 'epochs=1']' returned non-zero exit status 1.`
   - The `yolo` CLI printed its usage text ("Arguments received: ['yolo', 'train', 'detect', ...]. Ultralytics 'yolo' commands use the following syntax: yolo TASK MODE ARGS"). So it rejected the command line the test builds. The agent did not find the root cause. I did not try the command by hand, and I did not check whether the `weights\yolo11s.pt` path exists.
   - Possible cause (not verified): the `yolo` executable that the test finds on PATH may not belong to this repository's code. The command order `train detect` may also be what the CLI rejects. The usage text also shows `yolo26n` examples.

4. **Follow-up investigation (owner's instructions, 14:52 to 14:55):**
   - `where yolo` -> `C:\Users\Victus\miniconda3\envs\kd-od\Scripts\yolo.exe` (this env).
   - `python -c "import ultralytics; print(ultralytics.__file__)"` from the repo root -> the repo's `ultralytics\__init__.py`. This is misleading: the working directory is on `sys.path`.
   - `python -m pip show ultralytics` showed **8.4.216 in site-packages, not editable**. So `yolo.exe` ran the stock PyPI package, which has no `distill_model` / `distill_method` arguments. The CLI prints its generic usage text ("Arguments received: ...") for unknown arguments. That is the real cause of the 2 failures in item 3.
   - `yolo train detect model=yolo11n.yaml distill_model=yolo11s.pt distill_method=crosskd data=coco8.yaml imgsz=32 epochs=1` gave the same usage text (first 30 lines shown to the owner). `yolo detect train ...` gave the same usage text too.
   - Ran `python -m pip install -e .` from the repo root (14:53). It uninstalled ultralytics 8.4.216 and installed 8.4.99 as editable, pointing at the repo. `python -I -c "import ultralytics"` from a different directory now resolves to the repo.
   - Note: Step 0 check 4 only passed because of the working directory. The package was not actually installed from the repo until this step.
   - Reran `python -m pytest tests/test_engine.py -k "distill or crosskd"`: **4 passed** (32.29 s).
   - Reran `python -m pytest tests/test_cli.py -k distill`: **6 failed in 3.78 s**, including the 4 that passed before. Every failure is `OSError: [WinError 4551] An Application Control policy has blocked this file`.
   - Cause (checked): the `pip install -e .` regenerated `C:\Users\Victus\miniconda3\envs\kd-od\Scripts\yolo.exe` (LastWriteTime 2026-11-22 14:53:54, 108358 bytes). `Get-AuthenticodeSignature` reports **NotSigned**. Windows Application Control blocks it. The previous stock launcher was allowed.
   - Not done: the agent did not try to bypass or change the Application Control policy, and did not try to run tests another way.

5. **`test_cli.py` cannot run on this machine.** Application Control blocks the regenerated, unsigned `yolo.exe` (see item 4). By the owner's instruction, the same CLI path was tested through Python with `ultralytics.cfg.entrypoint` as a substitute check. `python -I -c "import ultralytics; print(ultralytics.__file__)"` run from `C:\` prints the repo path, and `weights/yolo11s.pt` exists.
   - `entrypoint('train detect model=yolo11n.yaml distill_model=weights/yolo11s.pt distill_method=crosskd data=coco8.yaml imgsz=32 epochs=1')`: exit 0, "1 epochs completed" (15:01:52).
   - Same with `distill_method=crosskd_feature`: exit 0, "1 epochs completed" (15:02:10).
   - Same with no `distill_method`: first attempt exit 1, `SyntaxError: '' is not a valid YOLO argument`. This was the agent's mistake: the command string had a double space, which produced an empty argument. Rerun with the exact command as given: exit 0, "1 epochs completed" (15:05:33 to 15:06:01).
   - Together with the engine tests (4 passed), Step 0 is treated as passed on the owner's criteria. The original `test_cli.py` result is still 6 failed, all `WinError 4551`.
   - These runs wrote `runs/detect/train`, `train-2`, `train-3` in the repo root, outside the allowed output folders. They don't show in `git status` and were not deleted.

6. **Step 1 (COCO download), first launch failed silently.** The scratchpad folder for the log file did not exist, so the redirect failed and no download started. The agent told the owner it was running before checking; this was wrong and was corrected. Relaunched at about 15:06 after creating the folder. It finished with exit 0 (1814.0 s for the dataset step) and printed the path above.

7. **Step 3: `yolo11x.pt` ran out of memory at batch 16** (`torch.AcceleratorError: CUDA error: out of memory`; the first command exited 1 after about 42 minutes, with the n, s and m rows already written). Handled as the instructions say: reran `yolo11x.pt` alone with `--batch 4`, which worked. Deviation: the agent also reran `yolo11n.pt` alone (batch 16) to get a clean validation time, because the first value, 1535.5 s, looked inflated. This rerun is not a step in the instructions.

8. **Step 4, first attempt (workers 2, 4, 8) crashed.** Each run exited 1 after about 2 minutes and wrote no CSV. Error: `UnicodeEncodeError: 'charmap' codec can't encode character '�'` at `experiments/benchmark_speed.py` line 203 (`print(line, end="", flush=True)`). Cause: stdout was redirected to a log file, so Python used cp1252. Fix, without editing the script: set `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8` for the process.

9. **Step 4, second attempt was killed by Claude Code** at about 16:32 during the first run (workers=2), with the notice "the system was critically low on memory". No `loader.csv` was written, and the agent has not restarted it. The notice does not say which memory. At 17:16 the machine had 6.6 GB of 15.6 GB RAM free, 141.1 GB of disk free, and 0 of 8151 MiB VRAM used, so system RAM is the likely cause (inferred, not confirmed). Firefox, Steam's web helper and Windows Defender were among the larger processes. Waiting for the owner's decision.

10. **RESOLVED.** Earlier: power mode was Balanced and plugged-in/sleep settings could not be verified by the agent. The owner has since confirmed: Best performance mode, plugged in, sleep off, heavy apps closed.

11. **Step 3 speed anomaly:** yolo11m `ms_per_image_inference` (30.36) is about 6x yolo11s (5.11), against about 3x the FLOPs, and yolo11x at batch 4 (27.41) was faster than m. Suspected cause: NVIDIA CUDA Sysmem Fallback (VRAM silently spilling to system RAM). Not confirmed. Source: `experiments/results/eval_teachers.csv` (yolo11n 2.67 and 2.7, yolo11s 5.11, yolo11m 30.36, yolo11x 27.41 ms per image; `val_seconds` 110.3 for s, 234.1 for m, 227.7 for x).

12. **Change of working method:** from Step 4 on, the owner runs the benchmark commands in a separate terminal because of the memory kill (Problems 9). The agent only prepares the commands and reads the outputs.

13. **Step 4 rerun by the agent:** after the owner's go-ahead ("No you do it"), the agent ran the three Step 4 commands itself, one after another, as background processes with output going to log files. This reverses the earlier rule in Problems 12 (owner runs the commands). All three finished with exit 0 and no memory kill. RAM was only sampled once, so the agent does not know the peak RAM use.

14. **Step 5 stopped by the agent for RAM (21:00:06 to 21:01:16).** Command: `$env:PYTHONUTF8=1; $env:PYTHONIOENCODING="utf-8"; python experiments/benchmark_speed.py --data experiments/data/coco_subset_20000_seed0_bench.yaml --workers 2 --batch 16 --out experiments/results/speed_b16.csv`. About 1 minute after the start, while the first configuration (`baseline`) was running, the RAM watcher reported 95%, and a check showed 96% used with 0.6 GB free. Following the owner's 90% rule, the agent killed the benchmark processes (`taskkill`). RAM then dropped to 61% (6.2 GB free). No `speed_b16.csv` was written, so Step 5 has no data. The cause of the high RAM is not known: the same `baseline` run at workers=2 in Step 4 ran with 69.7% RAM at the one sample taken. Largest processes at the check: python 2.59 GB and four more python processes (0.6 to 0.8 GB each), plus vmmem 0.74 GB. Not investigated further. Note: the system clock showed 21:0x, not the 18:30 written in the header, so the header time is wrong.

15. **RAM check before Step 5 (2026-11-23 00:21:30 to 00:22:50).** New stop rule from the owner (replaces the 90% rule): stop only if available RAM stays below 1000 MB for 60 s in a row. Sampling by a wrapper script (RAM every 15 s, GPU every 60 s). Command: `python experiments/benchmark_speed.py --data experiments/data/coco_subset_20000_seed0_bench.yaml --configs baseline --workers 2 --batch 16 --out experiments/results/ramcheck.csv`. Result (`ramcheck.csv`): status ok, 93.04 images/s, peak reserved 2.63 GB. Lowest available RAM sampled: **1072 MB** (00:22:03), then 1530 MB; stop rule not triggered. GPU sample at 00:22:35: 2740 MiB used, 78% util, 74 C. Decision: since the minimum was 1000 MB or more, workers=2 is kept (no deviation). The margin is small (1072 MB vs the 1000 MB limit), and the 15 s sampling can miss shorter dips. Step 4 gave 89.77 images/s for the same command, so the two baseline runs differ by about 3.6%.

16. **Step 5 stopped twice by the RAM stop rule; work stopped here (not covered by the instructions).** Both runs used the wrapper with RAM sampling every 15 s and the rule "available RAM below 1000 MB for 60 s in a row".
   - Attempt 1, 00:22:59 to 00:25:26. Command: `python experiments/benchmark_speed.py --data experiments/data/coco_subset_20000_seed0_bench.yaml --workers 2 --batch 16 --out experiments/results/speed_b16.csv`. `baseline` finished (ok, 93.25 images/s, 2.63 GB reserved; available RAM dipped to 920 MB for samples 00:23:34 and 00:23:50 only, then recovered). The next config, `feature_s`, was stopped at 00:25:26 after 4 samples below 1000 MB (798, 762, 746, 730 MB). Lowest available RAM: 730 MB. The log shows it was at batch 244 of 1250 (Ultralytics' training bar, warm-up included); GPU sample at 00:25:10: 3086 MiB, 95% util, 82 C.
   - Attempt 2, 00:25:40 to 00:27:03 (the rerun of the nine remaining configs, `--configs feature_s feature_m feature_x crosskd_s crosskd_m crosskd_x crosskd_feature_s crosskd_feature_m crosskd_feature_x`, same other arguments, same CSV). `feature_s` was stopped again at 00:27:03 after 806, 785, 761, 739 MB (samples 00:26:14 to 00:27:02). Lowest available RAM: 739 MB. GPU sample at 00:26:46: 3086 MiB, 94% util, 82 C. No row was written.
   - Both stops happened in the same config at about the same point, so this is reproducible and not a short spike. Available RAM was about 7 GB at the start of each run and fell to about 1 GB within 20 s of the start (the teacher is loaded then). The agent did not investigate which process holds the memory.
   - After each stop, no python process was left and VRAM used was 0 MiB.
   - The instructions only cover rerunning the remaining configurations after a stop. A second stop of the same config is not covered, and the owner's fallback to fewer workers was given only for the baseline RAM check (where workers=2 passed). So the agent did not try other worker counts, did not skip `feature_s`, and did not start Step 6. Open question for the owner: whether to use `--workers 1` or `--workers 0` for the distillation configs, or to loosen the stop rule.
   - Extra checks (Step 5 CSV): rows above 7.9 GB reserved: none (only one row). Rows more than 2x slower than another config with the same teacher: not applicable (only the baseline row exists).

17. **Reruns with fewer workers (owner's instruction), then stopped by the owner.**
   - workers=1, 00:38:15 to 00:41:29, `--configs feature_s ... crosskd_feature_x` (9 configs), `--out experiments/results/speed_b16_w1.csv`: `feature_s` ok (41.52 images/s, batch 16, 2.993 GB reserved). `feature_m` was then stopped by the stop rule (lowest available RAM 582 MB over the run).
   - workers=1 rerun of the remaining 8 configs, 00:41:41 to 00:42:47, same CSV: `feature_m` stopped again by the stop rule (lowest 663 MB). No new row.
   - workers=0, started about 00:43 for the same 8 configs, `--out experiments/results/speed_b16_w0.csv`: the owner said "stop for now" and the agent stopped it. Whether it would have passed is unknown; any partial rows in `speed_b16_w0.csv` (if the file exists) were not read. No python process was left and VRAM was 0 MiB.
   - Note for later: `feature_s` at workers=1 (41.52 images/s) is less than half of the baseline at workers=2 (93.25), so rows from different worker counts are not comparable. The baseline would need a rerun at the same worker count. Not done.

18. **Step 5 completed at workers=1; Steps 7 and 8 partly done (2026-11-23).**
   - Step 5 at workers=1 (deviation from the chosen W=2, because workers=2 hit the RAM stop rule; see Problems 14, 16, 17). `feature_m` through `crosskd_feature_x` ran 00:45:04 to 01:03:47 with the stop rule not triggered (lowest available RAM 2085 MB). All nine distillation rows plus `feature_s` are `ok` at batch 16 in `speed_b16_w1.csv`. The workers=1 baseline was run separately (01:03:56 to 01:05:33, lowest RAM 2574 MB): 63.28 images/s. So `batch_used` = 16 for every row and Step 6 is not needed. The commands were `--workers 1 --batch 16 --out experiments/results/speed_b16_w1.csv` with `--configs` for the remaining configs (the first attempt wrote `feature_s`).
   - Step 7 (01:05:37 to 01:07:15, workers=1, `thermal.csv`): 64.99 images/s vs 63.28 in `speed_b16_w1.csv` (+2.7%), so no slowdown. The `nvidia-smi` reading was taken after the run ended, so it shows an idle GPU (68 C, 0 MHz current SM clock, 14.08 W; max 3090 MHz) and does not show the clock under load.
   - Step 8 (`--configs crosskd_feature_s crosskd_feature_m --workers 1 --batch 16 --iters 1000 --log-every 50 --out experiments/results/losses_b16.csv`, started 01:07:22): `crosskd_feature_s` finished (`losses_b16_losses_crosskd_feature_s.csv`). `crosskd_feature_m` was killed at about 01:15:41, while it was at batch 391 of 1250 (4.46 GB reserved), by Claude Code ("system is running low on memory"), not by the stop rule (available RAM was about 2.5 GB at the last sample at 01:15:41). It was not restarted, as the notice says. No python process remained, VRAM was 0 MiB. `losses_b16_losses_crosskd_feature_m.csv` does not exist.
   - Step 9 (`make_report_tables.py` and the remaining report sections) has not been done.

19. **Owner's manual-run plan, NVIDIA setting change, and change of plan (2026-11-24).**
   - Reported by the owner (not read by the agent): the NVIDIA "CUDA - Sysmem Fallback Policy" was set to "Prefer No Sysmem Fallback" for the kd-od `python.exe`. All Step 5 rows peaked at or below 5.9 GB reserved (max 5.859 GB), so they were not affected by the setting.
   - The owner first said they had run the `feature_s` rerun and the Step 8 `crosskd_feature_m` run by hand. The agent checked at the start of this session: `speed_b16_w1_rerun.csv`, `losses_b16_m.csv` and `losses_b16_m_losses_crosskd_feature_m.csv` did not exist, and the first version of this report said so. The owner then changed the plan: the agent runs both itself as detached processes (Problems 21). The reason the owner's runs left no files is not known.
   - `feature_s` rerun, 56.71 images/s, versus the original 41.52 (+36.6%). The speed table uses the rerun.

20. **Observation, not a decision:** the `iter` column of `losses_b16_losses_crosskd_feature_s.csv` ends at 1030, although 1000 iterations were requested (probably warm-up batches are counted; not checked). In that file `kdcls_loss` and `kdbox_loss` fall steadily (8.00 to 3.59 and 6.46 to 4.47), so the loss ratios depend on which rows are averaged.

21. **Agent-run `feature_s` rerun and `crosskd_feature_m` loss run (2026-11-24, owner's instruction).** Both were started as detached `Start-Process` processes with `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8`, one after the other, from the repo root. A separate watcher script sampled available RAM every 15 s and applied the owner's rule: every 8th sample (about 2 minutes) is a check, and the run is killed if 3 checks in a row are below 500 MB. (The watcher polled the process because the shell tool does not allow sleeping between checks; it is not exactly "Get-Process every 2 minutes" but samples more often.)
   - Run 1, `feature_s`: 01:18:36 to about 01:21:05. Args: `experiments/benchmark_speed.py --data experiments/data/coco_subset_20000_seed0_bench.yaml --configs feature_s --workers 1 --batch 16 --out experiments/results/speed_b16_w1_rerun.csv`, logs `rerun_feature_s.log` and `.err.log`. Result: status ok, batch 16, 56.71 images/s, 2.993 GB reserved. Lowest available RAM sampled: **282 MB**. Checks below 500 MB: 1 in a row at most (of 1 checks), so the stop rule did not trigger and the run was not killed. Starting RAM was 5378 MB.
   - Run 2, `crosskd_feature_m`, first launch (01:21:29): **not a real run.** The agent started it while the shell's working directory was `experiments/results` (the working directory had changed), so the relative log paths were wrong. The process exited at once, and no CSV or log was written. This was the agent's mistake, not a failure of the benchmark, so the `--workers 0` retry from the instructions was not used.
   - Run 2, relaunched 01:21:54 from the repo root with absolute log paths, to about 01:29:16. Args: same as run 1 with `--configs crosskd_feature_m --iters 1000 --log-every 50 --out experiments/results/losses_b16_m.csv`, logs `losses_m.log` and `losses_m.err.log`. Result: status ok, batch 16, 1000 timed iterations, 39.49 images/s, 4.788 GB reserved; it wrote `losses_b16_m.csv` and `losses_b16_m_losses_crosskd_feature_m.csv`. Lowest available RAM sampled: **349 MB**. Highest consecutive checks below 500 MB: 0 (of 3 checks); not killed.
   - The `workers=0` fallback was not needed.

Files changed by the agent: this report, `experiments/data/*` (Step 2), `experiments/results/eval_teachers.csv` (Step 3), `experiments/results/loader.csv` (Step 4), `ramcheck.csv`, `speed_b16.csv` (baseline row only), `speed_b16_w1.csv`, `thermal.csv`, `speed_b16_w1_rerun.csv`, `losses_b16*.csv`, `losses_b16_m*.csv`, `rerun_feature_s*.log`, `losses_m*.log`, possibly `speed_b16_w0.csv`, `make_report_tables.py`, `report_tables_output.txt`, plus the untracked `runs/detect/train*` folders. Environment changes: `pip install pytest` and `pip install -e .` (ultralytics now editable, 8.4.99). Nothing under `ultralytics/` or `tests/` was edited, and nothing was committed.

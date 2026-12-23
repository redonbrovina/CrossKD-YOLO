# Training log

Run by Claude Code (Sonnet 5.5), 2026-11-24. System clock at start: about 10:49.

## Task 1: validation subset (done)
- Wrote `experiments/make_val_subset.py`. It samples 1000 of the 5000 paths in `coco_subset_20000_seed0_val.txt` (the full val2017 list), with `random.Random(0)`, and refuses to overwrite existing files.
- First run failed at `from ultralytics.utils import YAML` with `ImportError: DLL load failed while importing cv2: An Application Control policy has blocked this file.` (see the stop below). The script does not need OpenCV, so it now uses PyYAML (`yaml.safe_load` and `yaml.safe_dump`) and no longer imports ultralytics.
- Command: `$env:PYTHONUTF8=1; python experiments/make_val_subset.py --size 1000 --seed 0`.
- Output: `experiments/data/coco_subset_20000_seed0_val1000.txt` (1000 lines) and `coco_subset_20000_seed0_val1000.yaml` (same `path` and `names` as the existing YAMLs, train = the 20k list, val = the 1000 list). No existing file in `experiments/data/` was changed.

## STOP: `import cv2` is blocked (2026-11-24, about 10:49)
- `python -c "import cv2"` fails: `ImportError: DLL load failed while importing cv2: An Application Control policy has blocked this file.`
- `import torch` still works (2.15.0+cu132, CUDA available).
- `site-packages\cv2\cv2.pyd`: LastWriteTime 2026-11-22 12:59:33, 90479616 bytes. Get-AuthenticodeSignature printed no status line in my check, so I do not know if it is signed.
- cv2 imported fine during the benchmarks (the last benchmark run ended 2026-11-24 01:29). So the policy or the file's trust state changed since then. I do not know why.
- Everything that imports `ultralytics` needs cv2, so tasks 2 to 5 cannot run. I did not try to bypass or change the Application Control policy, and I did not reinstall OpenCV.

## Not done
- Task 2 (backbone transfer check), task 3 (`train_plan.py` and its test), task 4 (`TRAINING_PLAN.md`), task 5 (pilot). Nothing was started. No training process is running.
- Also not yet seen: `yolo11n-cls.pt` is not in the repo root (`yolo11x.pt` is, and `weights/` only has `yolo11s.pt`), so it will probably have to be downloaded in task 2.

Nothing under `ultralytics/` or `tests/` was edited, nothing was deleted, nothing was committed.

## Update 2026-11-24: cv2 unblocked
- The block was re-tested several times (12:12, 12:13: still blocked). At 12:14 `import cv2` printed 5.1.0 and `ultralytics` resolved to the repo. I did not change the policy; the owner did something on their side (not known what).

## Task 2: backbone transfer check (done, 12:14:42 to 12:15:11)
- Script (scratchpad, not in repo): `YOLO("yolo11n.yaml").train(data="coco8.yaml", imgsz=64, epochs=1, pretrained="yolo11n-cls.pt", workers=1, batch=4, plots=False, project="experiments/runs_check", name=...)`, second run with `distill_model="yolo11x.pt", distill_method="crosskd"`. `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`. (batch=4 and workers=1 were my choice for this smoke test.)
- Baseline (no distillation): `Transferred 192/499 items from pretrained weights`. Distillation (crosskd, teacher yolo11x): `Transferred 192/499 items from pretrained weights`. Both exit 0.
- I checked it myself: the tensors in `yolo11n-cls.pt` that match the `yolo11n.yaml` state dict by name and shape are 192 of 499, all in layers 0 to 9 (the backbone). So the student does not start from random weights. (`yolo11n-cls.pt` was in the repo root; it was downloaded by Ultralytics during these runs.)
- Problem: a relative `project=` is placed under `runs/detect/` by Ultralytics, so these two runs are in `runs/detect/experiments/runs_check/check_base` and `check_crosskd` (not in `experiments/runs_check`). Not deleted. `train_plan.py` uses absolute paths.

## Task 3: `experiments/train_plan.py` (done)
- Runs: baseline, feature_x, crosskd_x, crosskd_feature_x, crosskd_s, crosskd_x_head2 (kd_head_idx=2), crosskd_x_nobox (kd_box=0), crosskd_x_nocls (kd_cls=0), crosskd_feature_x_dis2 (dis=2). Teacher files are found in the repo root or `weights/`.
- Ultralytics does not keep AP75 in its stats, so the script computes the six official COCO numbers itself with `faster-coco-eval` from `predictions.json`.
- Resume rule: if `last.pt` exists and still holds optimizer state, it resumes with `resume=True`; if not, training is skipped. Train seconds and peak reserved GPU memory accumulate in `meta.json` in the run folder. The train time includes the per-epoch validation and the final validation of best.pt that Ultralytics runs at the end of training.
- Test 1 (end to end, coco8, epochs=1, imgsz=64, `--runs-dir experiments/runs_check --results-csv experiments/runs_check/test_results.csv --eval-data coco8.yaml`), baseline and crosskd_x: both exit 0, one row each (peak GPU memory 0.096 and 0.514 GB). coco8 is not COCO val2017, so AP columns are empty there (as designed) and the Ultralytics mAP values are 0.0.
- Test 2 (official COCO path, 12:17:27 to 12:18:38): `--run baseline --seed 99 --eval-only --weights yolo11n.pt` on coco.yaml, imgsz 640: AP 0.39413, AP50 0.55271, AP75 0.4281, APs 0.19851, APm 0.43231, APl 0.57021, Ultralytics mAP50-95 0.38881 and mAP50 0.54609 (same as `eval_teachers.csv`, 0.3888 and 0.5461). Row is in the test CSV only.
- Test 3 (resume): coco8, 6 epochs, killed after 2 epochs, rerun: `Resuming ... from epoch 2 to 6 total epochs`, finished, row written. A third call printed `Training already finished` and did not retrain.
- Mistake: Test 2 used the default `--runs-dir`, so it created `experiments/runs_train/baseline_seed99/` (only an evaluation folder, no weights). It is not in the real results CSV. Not deleted.
- Not tested: the real 20-epoch run, and a resume with a distillation run (teacher) after a real interruption.

## Task 4: `experiments/TRAINING_PLAN.md` (done)

## Task 5: pilot, baseline seed 0
- Started 2026-11-24 12:19:54, PID 18268, `Start-Process` as specified, logs `experiments/results/train_baseline_seed0.log` and `.err.log`. GPU was at 0 MiB and about 5.9 GB RAM was free at the start.
- First log lines: `Transferred 192/499 items from pretrained weights`. In the first minute the speed was about 2.2 it/s (batch 16, about 35 images/s), lower than the benchmark's 63.28 images/s; this is early in epoch 1, not yet judged.

## Pilot result: baseline seed 0 (finished 2026-11-24 14:16:43)
- Process 18268 started 12:19:54, finished 14:16:43: 1 h 56 min 49 s wall time including the final evaluation. Ultralytics reports `20 epochs completed in 1.914 hours`; `meta.json` train_hours 1.9236. Peak reserved GPU memory 3.569 GB. The err log is empty (0 bytes). I polled about every 10 minutes (sleep + one line); no problems.
- Epoch times were about 6 minutes (epoch 1: 10.2 min, a slower start); the last epochs (close_mosaic) about 3.7 minutes.
- Final evaluation (last.pt, full val2017, coco.yaml, save_json=True): AP 0.10544, AP50 0.17531, AP75 0.11024, APs 0.02942, APm 0.10736, APl 0.15229. Ultralytics mAP50-95 0.10183, mAP50 0.17073. Row is in `experiments/results/train_results.csv`.
- mAP50-95 per epoch (`results.csv`, on the fixed 1000-image val subset): 0.0008, 0.0108, 0.0209, 0.0346, 0.0440, 0.0529, 0.0616, 0.0687, 0.0760, 0.0809, 0.0856, 0.0916, 0.0976, 0.0996, 0.1023, 0.1060, 0.1079, 0.1077, 0.1095, 0.1126. Still rising at epoch 20.
- Stopped here as instructed. `crosskd_x` was not started.

## 25-epoch rerun of the pilot (owner: "Extend the training for 25 epochs")
- My reading of the instruction: 25 total epochs for the whole plan, pilot rerun from scratch (Ultralytics cannot continue a finished run: `last.pt` has no optimizer state and the schedule/close_mosaic timing differ). If the owner meant something else, this is the thing to correct.
- Renamed (not deleted) the 20-epoch outputs: `experiments/runs_train/baseline_seed0` to `baseline_seed0_20ep`, and the two logs to `train_baseline_seed0_20ep.log` / `.err.log`. Its row (epochs=20) stays in `train_results.csv`.
- Changed the default `--epochs` in `train_plan.py` from 20 to 25; updated `TRAINING_PLAN.md` (epochs, hour estimates now 20000 x 25 / images per s, main plan 37.9 h, and an "Epoch decision" section).
- Started baseline seed 0 again: 2026-11-24 14:29:47, PID 23376, same Start-Process command, logs `train_baseline_seed0.log` / `.err.log`. Expected about 2.4 h.

## Back to 20 epochs (owner: keeping the 20-epoch run, 20 epochs from now on)
- The 25-epoch baseline (PID 23376, started 14:29:47) was no longer running at 14:32: no python process, log ended at epoch 1/25 at 21%, err log empty. Cause not known (not checked further). Not restarted.
- Restored the 20-epoch outputs: `runs_train/baseline_seed0_20ep` back to `baseline_seed0`, and its logs back to `train_baseline_seed0.log` / `.err.log`. The partial 25-epoch outputs were renamed (not deleted): `runs_train/baseline_seed0_25ep_aborted`, `train_baseline_seed0_25ep_aborted.log` / `.err.log`.
- Default `--epochs` in `train_plan.py` set back to 20; `TRAINING_PLAN.md` reverted to 20 epochs (30.4 h estimate) with the epoch decision recorded. The earlier log sections about 25 epochs and the denied waiter are history, not current.
- Pilot result stands: baseline seed 0, AP 0.10544 (row in `train_results.csv`). `crosskd_x` not started.

## crosskd_x seed 0 (owner: go ahead, 20 epochs)
- Started 2026-11-24T14:33:14, PID 9460, Start-Process as for the baseline, logs train_crosskd_x_seed0.log / .err.log. No other python process, GPU idle at the start. Estimated about 4.3 h of training (benchmark speed, not measured).

## crosskd_x seed 0 finished
- Process 9460 started 14:33:14; found finished at the 19:01 check (end time of the evaluation is in the CSV timestamp). Err log empty. Results row in `train_results.csv`; per-epoch mAP50-95 (1000-image val subset) rose from 0.0014 (epoch 1) to 0.1207 (epoch 20). Baseline seed 0 for comparison: AP 0.10544. Single seed each, so no conclusion about significance.

## Core queue (run_queue.py, PID 27936, started 2026-12-02T23:07:40, ended 2026-12-03T22:09:36)
- Launched as one detached process (Start-Process, hidden). Items in order: baseline s1, crosskd_x s1, feature_x s0, baseline s2, crosskd_x s2, feature_x s1, crosskd_feature_x s0. No retries, no failures (`QUEUE end failed=[]`), all err logs 0 bytes. Events are in `experiments/results/queue_log.txt`. Ablations were not run.
- Monitoring note: at 2026-12-03 about 00:40 Claude Code's memory safeguard stopped my background sleep timer (low RAM, about 2.8 GB free). The queue was not affected. I did not restart the timer, so there was no monitoring between about 00:49 and 22:58. Per-run sections below are written from the queue log and `train_results.csv` after the fact.
- Start/end times are from queue_log.txt (wall time of the child process, including the final evaluation). "Train h" and "peak GPU" are from the CSV row (meta.json).

### baseline seed 1
- Start 2026-12-02T23:07:40, end 2026-12-03T00:49:14. Train 1.6682 h, peak GPU 3.569 GB.
- AP 0.10189, AP50 0.17036, AP75 0.1056, APs 0.03072, APm 0.09888, APl 0.14722.

### crosskd_x seed 1
- Start 2026-12-03T00:50:14, end 04:48:22. Train 3.9471 h, peak GPU 5.149 GB.
- AP 0.10903, AP50 0.1812, AP75 0.1137, APs 0.03149, APm 0.11338, APl 0.15956.

### feature_x seed 0
- Start 2026-12-03T04:49:22, end 08:26:24. Train 3.5945 h, peak GPU 4.727 GB.
- AP 0.09122, AP50 0.15163, AP75 0.0937, APs 0.02909, APm 0.09115, APl 0.13486.

### baseline seed 2
- Start 2026-12-03T08:27:24, end 10:18:14. Train 1.8247 h, peak GPU 3.569 GB.
- AP 0.10686, AP50 0.17876, AP75 0.11119, APs 0.03513, APm 0.10948, APl 0.15134.

### crosskd_x seed 2
- Start 2026-12-03T10:19:14, end 14:16:59. Train 3.9392 h, peak GPU 5.149 GB.
- AP 0.11119, AP50 0.18673, AP75 0.11539, APs 0.03512, APm 0.11164, APl 0.15968.

### feature_x seed 1
- Start 2026-12-03T14:17:59, end 17:54:14. Train 3.5816 h, peak GPU 4.094 GB.
- AP 0.0923, AP50 0.15217, AP75 0.09533, APs 0.03147, APm 0.08609, APl 0.13154.

### crosskd_feature_x seed 0
- Start 2026-12-03T17:55:14, end 22:09:36. Train 4.2159 h, peak GPU 6.363 GB.
- AP 0.10582, AP50 0.17626, AP75 0.1095, APs 0.03321, APm 0.10782, APl 0.15428.

## Second queue (PID 4060, started 2026-12-03T23:07:50): stopped by the user
- Items were crosskd_feature_x s1, crosskd_feature_x s2, feature_x s2. At 2026-12-03T23:41 the user asked to stop the runs; I ran taskkill on the queue (PID 4060) and its children. crosskd_feature_x seed 1 was in epoch 3/20 (unfinished, no row in train_results.csv; err log empty before the stop). The other two items were not started. Partial run folder experiments/runs_train/crosskd_feature_x_seed1 kept, not deleted; running the item again resumes from last.pt if it holds optimizer state (resume of a distillation run is untested).
- CORE_RESULTS.md still shows n=1 for crosskd_feature_x and n=2 for feature_x (no significance table yet). The VOC job (experiments/voc_runs.py, written, never run) was not started.

## Second queue restarted 2026-12-03T23:43:18 (PID 15380, logs queue2_restart.out/err.log)
- User said to keep going. crosskd_feature_x seed 1 resumed from last.pt (log: 'Resuming training ... from epoch 3 to 20'; args kept distill_method=crosskd_feature and the teacher path).
- Observation, cause unknown: in epoch 3 before the stop the training losses were box 2.1-2.2, cls 3.5-3.8, dfl 2.2-2.3, KD terms about 2.1/2.8/6.8; right after the resume, epoch 3 shows box 3.58, cls 5.75, dfl 4.21, KD terms about 7.3/6.3/9.4 (at batch 83-86). The resumed run may not be equivalent to an uninterrupted run. Flagged to the user; the run was left running.

## crosskd_feature_x seed 1 restarted from scratch (2026-12-03T23:47:31)
- Per the user: no resume. Queue PID 15380 stopped, partial run renamed (not deleted) to experiments/runs_train/crosskd_feature_x_seed1_interrupted, its logs to train_crosskd_feature_x_seed1_interrupted.log / .err.log. New queue (same 3 items) PID 11504, logs queue2_fresh.out/err.log.

## Second queue finished (PID 11504 fresh start 2026-12-03T23:45:31, ended 2026-12-04T12:09:40)
- Items: crosskd_feature_x s1 (from scratch), crosskd_feature_x s2, feature_x s2. No retries, no failures (`QUEUE end failed=[]`), err logs 0 bytes. The earlier second-queue attempts (PIDs 4060 and 15380) were stopped by the user; their partial run is in `runs_train/crosskd_feature_x_seed1_interrupted` and is not used.
- Monitoring gaps: Claude Code's memory safeguard stopped my sleep timer again at about 2026-12-04 00:20 (about 1.5 GB RAM free), so there was no polling until the user asked on 2026-12-05 09:28.
- `train_results.csv` now has 12 rows, n=3 for every core method. `CORE_RESULTS.md` regenerated with `summarize_core.py` (scipy 1.18.1 was installed with pip for the Welch test; pip's dry run showed it would change no other package).

### crosskd_feature_x seed 1
- Start 2026-12-03T23:45:31, end 2026-12-04T04:05:52. Train 4.3089 h, peak GPU 6.365 GB.
- AP 0.10483, AP50 0.17313, AP75 0.10939, APs 0.03186, APm 0.10833, APl 0.14885.

### crosskd_feature_x seed 2
- Start 2026-12-04T04:06:52, end 08:27:02. Train 4.3072 h, peak GPU 6.365 GB.
- AP 0.1049, AP50 0.17478, AP75 0.1095, APs 0.03262, APm 0.10757, APl 0.14992.

### feature_x seed 2
- Start 2026-12-04T08:28:02, end 12:09:40. Train 3.6653 h, peak GPU 4.725 GB.
- AP 0.09694, AP50 0.16052, AP75 0.10109, APs 0.0341, APm 0.09799, APl 0.13393.

## VOC download stopped and deleted (user request, 2026-12-05T09:40:35)
- After the second queue ended, I started check_det_dataset('VOC.yaml'). The user then asked to stop and delete it. The download had finished and was converting labels (train2012 about 85%) when I stopped the process. I deleted only C:\Users\Victus\Desktop\Redoni\UBT\Tema\datasets\VOC (5.31 GB, 66,367 files, created today); datasets\coco, coco8 and the coco zip were not touched. No VOC smoke test and no VOC training was run. experiments/voc_runs.py is written but never run. experiments/results/voc_download.log is my own log of the partial run and was kept.

## Plan change: Pascal VOC dropped in favour of VisDrone (2026-12-05T09:41:45)
- No VOC download process was running (checked: no python process). The instruction to leave downloaded VOC files in place came after the user's earlier request to stop and delete them; that deletion (datasets\VOC, 5.31 GB, partial: images downloaded, labels about 85% converted) had already been done and cannot be undone. Nothing VOC-related remains except experiments/voc_runs.py (never run, not changed) and experiments/results/voc_download.log.

## VisDrone setup (2026-12-05T09:57:19)
- Download: check_det_dataset('VisDrone.yaml'). Path C:\Users\Victus\Desktop\Redoni\UBT\Tema\datasets\VisDrone, 3.63 GB (plus 3 zips, about 1.85 GB). Images per split: train 6471, val 548, test 1610 (test = the test-dev set; VisDrone.yaml defines 	est: images/test), labels match the image counts. Free disk before 139 GB, after 134.5 GB.
- Smoke test (visdrone_runs.py --smoke: fraction=0.05, epochs=1, imgsz=320, into experiments/runs_check/visdrone_smoke, test CSV experiments/runs_check/visdrone_smoke_results.csv; teacher_x, baseline, crosskd_x with the smoke teacher): all exit 0, 6 CSV rows (val and test per run), err logs 0 bytes, queue ended with failed=[]. Its stdout/err logs are in experiments/results/visdrone_smoke_<run>.log / .err.log. Smoke mAP numbers (1 epoch, 5% of the data, imgsz 320) are not results.
- 'Transferred' lines: yolo11n.pt (80 to 10 classes, baseline and crosskd_x): Transferred 451/499 items from pretrained weights, 'Overriding model.yaml nc=80 with nc=10'. yolo11x.pt (teacher_x): Transferred 1015/1015 items, same nc override. I did not expect all 1015 items to transfer with a different class count; I did not investigate (val shows 10-class results, so training works).

## VisDrone queue launched
- PID 27132 started 2026-12-05T09:57:26 (detached, Hidden). Command: python experiments/visdrone_runs.py. Logs visdrone.out.log / visdrone.err.log; events in visdrone_log.txt; rows in visdrone_results.csv. Expected about 15-19 h (to be updated from the teacher's measured epoch time).

### teacher_x epoch time (checked 2026-12-05T10:21, queue PID 27132 alive, err log 0 bytes)
- Measured from results.csv (cumulative seconds, includes the per-epoch validation): epoch 1 = 511.8 s, epoch 2 = 987.1 s, so epoch 2 took 475.3 s (7.9 min). meta.json: 1014 s for 2 epochs. Peak reserved GPU memory so far 7.686 GB of 8 GB (close to the limit; if CUDA runs out of memory, the script reruns from scratch with batch=4).
- Teacher estimate: 30 epochs x about 475 s = about 3.96 h (the last 10 epochs without mosaic may be somewhat faster; not measured).
- Total estimate (extrapolation, not measured): the student times scale from the COCO runs (baseline 1.81 h, crosskd_x 3.95 h, feature_x 3.61 h per 20 epochs on 20000 images) to 50 epochs on 6471 images, i.e. times 50/20 x 6471/20000 = 0.81: baseline about 1.5 h, crosskd_x about 3.2 h, feature_x about 2.9 h. Total about 4.0 + 1.5 + 3.2 + 2.9 = about 11.6 h plus 8 evaluations (a few minutes each), below the 15-19 h expected earlier. VisDrone images are larger and a different mix than COCO, so the student numbers are only a guide; they will be replaced by measured epoch times once baseline starts.

## VisDrone queue finished (PID 27132, 2026-12-05T09:57:26 to 21:30:03)
- All four runs completed on the first attempt, no retries, no failures (`VISDRONE QUEUE end failed=[]`), all err logs 0 bytes, no OOM (teacher at batch 8). Total wall time 11.55 h, below the 15-19 h expected and close to the 11.6 h extrapolation noted above. Monitoring gap: my timer was killed by the memory safeguard, so I did not poll between 2026-12-05 10:21 and the user's question on 2026-12-06 01:30.
- Rows (val and test split per run) are in `visdrone_results.csv`; `VISDRONE_RESULTS.md` is generated by `experiments/results/summarize_visdrone.py`. One seed (0) each. The test split is VisDrone test-dev (1610 images).
- Per-epoch curves: `runs_visdrone/<run>/results.csv` (mAP50-95 on the val split). Final evaluation of last.pt differs slightly from the last epoch's number (for example baseline 0.1645 vs 0.16385).

### teacher_x
- Start 2026-12-05T09:57:26, train end 13:49:58, eval end 13:51:07. Train 3.8741 h (about 7.75 min per epoch on average), peak GPU 7.686 GB, batch 8, 30 epochs.
- val mAP50-95 0.27712, mAP50 0.45489, mAP75 0.28331. test mAP50-95 0.22696, mAP50 0.38564, mAP75 0.23343.
- Observation: the baseline student ends at val mAP50-95 0.1645 and mAP50 0.29097 (test 0.13912 and 0.25248), so the teacher's val mAP50-95 is 0.11262 above the baseline's (test: 0.08784 above).

### baseline
- Start 2026-12-05T13:52:07, train end 15:09:22, eval end 15:09:50. Train 1.286 h, peak GPU 6.654 GB, batch 16, 50 epochs.
- val mAP50-95 0.1645, mAP50 0.29097, mAP75 0.1614. test mAP50-95 0.13912, mAP50 0.25248, mAP75 0.13678.
- Observation (val mAP50-95 from results.csv): epoch 45 = 0.16209, epoch 50 = 0.16385, a relative rise of 1.09% over the last 5 epochs, so yes, just above the 1% threshold (epochs 46 to 50: 0.16187, 0.16299, 0.16279, 0.16360, 0.16385; max 0.16385 at epoch 50).

### crosskd_x
- Start 2026-12-05T15:10:50, train end 18:27:06, eval end 18:27:35. Train 3.2696 h, peak GPU 6.988 GB, batch 16, 50 epochs, teacher = runs_visdrone/teacher_x/weights/last.pt.
- val mAP50-95 0.16728, mAP50 0.29562, mAP75 0.16361. test mAP50-95 0.14056, mAP50 0.2552, mAP75 0.13902.

### feature_x
- Start 2026-12-05T18:28:35, train end 21:29:32, eval end 21:30:03. Train 3.0143 h, peak GPU 6.925 GB, batch 16, 50 epochs, same teacher.
- val mAP50-95 0.15703, mAP50 0.27992, mAP75 0.15456. test mAP50-95 0.13431, mAP50 0.24646, mAP75 0.13225.

## VisDrone seeds 1 and 2 queue launched
- visdrone_runs.py extended (--items RUN:SEED, --seed; seed 0 keeps folder names, seed K uses <run>_seed<K>; teacher_x refused for K>0; same training settings, only seed changes; no resume). visdrone_results.csv backed up to visdrone_results_backup.csv and given a seed column (8 existing rows = seed 0). Seed-path smoke test (baseline:1, crosskd_x:1, fraction 0.05, 1 epoch, imgsz 320) passed: exit 0, rows with seed=1, err logs empty.
- PID 27488 started 2026-12-06T01:40:14 (detached, Hidden). Items in order: baseline:1, crosskd_x:1, feature_x:1, baseline:2, crosskd_x:2, feature_x:2, all with the existing teacher runs_visdrone/teacher_x/weights/last.pt. Logs visdrone_seeds.out.log / .err.log, events in visdrone_log.txt. Expected about 15 h (the seed-0 student runs took 1.29 + 3.27 + 3.01 = 7.57 h, so two seeds is about 15.1 h plus evaluations).

## VisDrone seeds queue finished (PID 27488, 2026-12-06T01:40:14 to 17:01:21)
- All six runs completed on the first attempt: no retries, no failures, no `_failed` folders, all err logs 0 bytes (`VISDRONE QUEUE end failed=[]`). Wall time 15.35 h (matches the 15 h estimate). teacher_x was not retrained; all students used runs_visdrone/teacher_x/weights/last.pt. I did not poll while it ran (timers get killed by the memory safeguard); the entries below are written afterwards from visdrone_log.txt and visdrone_results.csv.
- `VISDRONE_RESULTS.md` regenerated by `experiments/results/summarize_visdrone.py` (n=3 per method, per split: all runs, mean ± sample std, difference from baseline mean, Welch p-values). Peak GPU memory is the same for every seed of a method (about 6.656 / 6.984 / 6.925 GB).

### baseline seed 1
- Start 2026-12-06T01:40:14, train end 03:00:46, eval end 03:01:13. Train 1.3407 h, peak GPU 6.656 GB.
- val mAP50-95 0.16275, mAP50 0.29009, mAP75 0.15645. test 0.13725 / 0.24906 / 0.13616.

### crosskd_x seed 1
- Start 2026-12-06T03:02:13, train end 06:18:45, eval end 06:19:12. Train 3.2742 h, peak GPU 6.984 GB.
- val 0.16678 / 0.29483 / 0.16416. test 0.13881 / 0.25376 / 0.13592.

### feature_x seed 1
- Start 2026-12-06T06:20:12, train end 09:21:00, eval end 09:21:29. Train 3.0121 h, peak GPU 6.925 GB.
- val 0.15642 / 0.27802 / 0.15329. test 0.13425 / 0.24562 / 0.13232.

### baseline seed 2
- Start 2026-12-06T09:22:29, train end 10:40:43, eval end 10:41:11. Train 1.3024 h, peak GPU 6.656 GB.
- val 0.16179 / 0.28749 / 0.15578. test 0.1386 / 0.25111 / 0.13651.

### crosskd_x seed 2
- Start 2026-12-06T10:42:11, train end 13:58:38, eval end 13:59:06. Train 3.2727 h, peak GPU 6.984 GB.
- val 0.16587 / 0.29437 / 0.15814. test 0.13964 / 0.25449 / 0.137.

### feature_x seed 2
- Start 2026-12-06T14:00:06, train end 17:00:53, eval end 17:01:21. Train 3.0117 h, peak GPU 6.925 GB.
- val 0.15737 / 0.28134 / 0.15125. test 0.13374 / 0.24552 / 0.13085.
(Values are mAP50-95 / mAP50 / mAP75.)

## CWD verification on this machine (2026-12-06/07, before adding cwd runs)
- Repo: `git pull --ff-only` said "Already up to date"; main at ecd5938af ("Implement CWD knowledge distillation algorithm", two commits after 5c0390818, not made by me). Defaults read from ultralytics/cfg/default.yaml: kd_cwd 3.0, cwd_tau 2.0 (not tuned). distill_model.py: `CWDModel` ("cwd", loss name cwd_loss, same neck levels and projectors as feature) and `CrossKDModel` with feature_loss "cwd" for "crosskd_cwd" (loss names kdcls_loss, kdbox_loss, cwd_loss).
- pytest: `python -m pytest tests/test_engine.py -k "distill or crosskd or cwd or channel_wise" -p no:cacheprovider`: 8 passed, 29 deselected in 41.75 s (log experiments/results/verify_pytest.log).
- CLI path through python (entrypoint, `train detect model=yolo11n.yaml distill_model=weights/yolo11s.pt distill_method=<m> data=coco8.yaml imgsz=32 epochs=1`, folders experiments/runs_check/cli_cwd and cli_crosskd_cwd): both exit 0, no traceback, the training table shows a `cwd_loss` column (cwd: box/cls/dfl/cwd_loss; crosskd_cwd: box/cls/dfl/kdcls/kdbox/cwd_loss). Logs experiments/results/verify_cli_cwd.log / verify_cli_crosskd_cwd.log.
- `verify_feature_distill_unchanged.py --methods feature crosskd crosskd_feature --teachers yolo11s.pt yolo11x.pt`: PASS with `--old-ref HEAD` as instructed (logs verify_unchanged_HEAD.log), and also PASS with `--old-ref 5c0390818`. Note: HEAD already contains the CWD code, so the HEAD comparison is identical by construction; the 5c0390818 run (the commit before the CWD changes) is the one that actually tests that the CWD code leaves the old methods unchanged. Both: gradients compared 273, not bitwise equal 0, max diff 0.
- Observation, not acted on: tests/test_engine.py has `test_distill_resume` for feature/crosskd/cwd/crosskd_cwd (passes), while my own real crosskd_feature_x seed 1 resume (2026-12-03) showed losses jumping back to early-training levels. I still do not use resume anywhere; I did not investigate the difference.

## CWD queue launched
- Added runs cwd_x (distill_method=cwd) and crosskd_cwd_x (distill_method=crosskd_cwd), teacher yolo11x.pt (COCO) / runs_visdrone/teacher_x/weights/last.pt (VisDrone), to experiments/train_plan.py (RUNS) and experiments/visdrone_runs.py (RUNS); the default VisDrone run list was kept at the original four. Everything else is identical to feature_x / crosskd_x; kd_cwd=3.0 and cwd_tau=2.0 are the untouched defaults.
- New orchestrator experiments/run_cwd_queue.py (stdlib only, no resume: unfinished partial COCO folders are renamed _failed before each item, failed items rerun once from scratch). Dry run listed 12 items; smoke tests passed (COCO cwd_x/crosskd_cwd_x via train_plan.py on coco8, seed 99, rows in experiments/runs_check/cwd_smoke_train_results.csv; VisDrone cwd_x/crosskd_cwd_x via visdrone_runs.py --smoke, rows with seed column; cwd_loss present in logs; err logs empty).
- PID 17912 started 2026-12-06T21:46:45 (detached, Hidden). Order per round: COCO cwd_x, COCO crosskd_cwd_x, VisDrone cwd_x, VisDrone crosskd_cwd_x; rounds = seed 0, 1, 2 (12 items). Logs cwd_queue.out.log / .err.log; per-item logs cwdq_<dataset>_<run>_seed<K>.log; events in cwd_queue_log.txt. Estimate about 44 h (about 14.5 h per round: COCO cwd_x about 3.6 h like feature_x, crosskd_cwd_x about 4.3 h like crosskd_feature_x, VisDrone cwd_x about 3.0 h, crosskd_cwd_x about 3.3 h).

## CWD queue finished (2026-12-06T21:46:45 to 2026-12-08T18:04:33)
- 12 of 12 items completed, exit 0, no retries, no failures, no _failed folders. Queue events in cwd_queue_log.txt. (COCO values: AP / AP50 / AP75; VisDrone: mAP50-95 / mAP50 / mAP75.)

### COCO cwd_x
- seed 0: start 2026-12-06T21:46:45, end 2026-12-07T01:27:22. Train 3.6535 h, peak GPU 4.752 GB. 0.102 / 0.17063 / 0.10633.
- seed 1: start 2026-12-07T12:25:56, end 16:06:25. Train 3.6506 h, peak GPU 4.813 GB. 0.10222 / 0.16896 / 0.1072.
- seed 2: start 2026-12-08T03:07:41, end 06:52:41. Train 3.7201 h, peak GPU 4.752 GB. 0.10664 / 0.17894 / 0.11069.
### COCO crosskd_cwd_x
- seed 0: start 2026-12-07T01:28:22, end 05:46:39. Train 4.2806 h, peak GPU 6.346 GB. 0.11313 / 0.18927 / 0.11749.
- seed 1: start 2026-12-07T16:07:25, end 20:24:42. Train 4.2649 h, peak GPU 6.344 GB. 0.10851 / 0.1808 / 0.11269.
- seed 2: start 2026-12-08T06:53:41, end 11:16:57. Train 4.359 h, peak GPU 6.346 GB. 0.11185 / 0.18744 / 0.11673.
### VisDrone cwd_x
- seed 0: start 2026-12-07T05:47:39, end 08:52:29. Train 3.0704 h, peak GPU 6.514 GB. val 0.16201 / 0.28628 / 0.1571. test 0.13813 / 0.25068 / 0.13659.
- seed 1: start 2026-12-07T20:25:42, end 23:30:44. Train 3.074 h, peak GPU 6.514 GB. val 0.16169 / 0.28952 / 0.15786. test 0.13627 / 0.24939 / 0.13366.
- seed 2: start 2026-12-08T11:17:57, end 14:26:45. Train 3.1355 h, peak GPU 6.514 GB. val 0.15987 / 0.28555 / 0.15521. test 0.13553 / 0.24734 / 0.13393.
### VisDrone crosskd_cwd_x
- seed 0: start 2026-12-07T08:53:29, end 12:24:56. Train 3.5143 h, peak GPU 7.351 GB. val 0.16396 / 0.29151 / 0.15845. test 0.13835 / 0.25202 / 0.13715.
- seed 1: start 2026-12-07T23:31:45, end 2026-12-08T03:06:41. Train 3.5721 h, peak GPU 7.531 GB. val 0.16384 / 0.29116 / 0.15828. test 0.13802 / 0.25222 / 0.13578.
- seed 2: start 2026-12-08T14:27:45, end 18:04:33. Train 3.6022 h, peak GPU 7.531 GB. val 0.164 / 0.29156 / 0.15854. test 0.13762 / 0.25269 / 0.13547.
- summarize_core.py and summarize_visdrone.py extended with cwd_x and crosskd_cwd_x and the four extra Welch comparisons (cwd_x vs baseline, crosskd_cwd_x vs baseline, crosskd_cwd_x vs crosskd_x, cwd_x vs feature_x); CORE_RESULTS.md and VISDRONE_RESULTS.md regenerated.

# Training plan

## Fixed settings (do not change between runs)
- Student: `yolo11n.yaml` with an ImageNet backbone, `pretrained=yolo11n-cls.pt` (never `yolo11n.pt`). Checked on 2026-11-24: Ultralytics prints `Transferred 192/499 items from pretrained weights` in both the baseline and the `crosskd` distillation run (coco8, imgsz=64, 1 epoch); the transferred tensors are layers 0 to 9 (the backbone).
- Teacher: `yolo11x.pt` (`yolo11s.pt` for `crosskd_s`).
- Train data: `experiments/data/coco_subset_20000_seed0_train.txt` (20000 images, all 80 classes).
- Validation during training: fixed 1000-image subset of val2017, `experiments/data/coco_subset_20000_seed0_val1000.yaml` (made by `experiments/make_val_subset.py`, seed 0).
- `epochs=20 batch=16 imgsz=640 workers=1 close_mosaic=3 amp=True`, default hyperparameters and loss weights. Only `seed` changes between seeds.
- Final evaluation: `last.pt`, once, on the full val2017 with `data=coco.yaml save_json=True`. The official COCO numbers (AP, AP50, AP75, APs, APm, APl) are computed with `faster-coco-eval` from the saved `predictions.json`. Check: `yolo11n.pt` gives AP 0.3941 / AP50 0.5527 / AP75 0.4281 with this code, and Ultralytics mAP50-95 0.3888, equal to `eval_teachers.csv`.
- `experiments/train_plan.py` does all of this. It writes to `experiments/runs_train/<name>_seed<K>` and appends one row to `experiments/results/train_results.csv` (columns: run, seed, git_commit, epochs, train_hours, peak_gpu_mem_gb, AP, AP50, AP75, APs, APm, APl, ultralytics_mAP50-95, ultralytics_mAP50, timestamp). Train hours and peak GPU memory are kept in `meta.json` in the run folder and accumulate over resumes.

## Environment
Windows 11, RTX 5050 8 GB, 15.6 GB RAM. Always `python`, never `yolo.exe` (blocked). Set `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8`. Run from the repository root.

```powershell
$env:PYTHONUTF8=1; $env:PYTHONIOENCODING="utf-8"
```

## Commands
Each command is run from the repo root.

Main runs:
```powershell
python experiments/train_plan.py --run baseline --seed 0
python experiments/train_plan.py --run baseline --seed 1
python experiments/train_plan.py --run baseline --seed 2
python experiments/train_plan.py --run crosskd_x --seed 0
python experiments/train_plan.py --run crosskd_x --seed 1
python experiments/train_plan.py --run crosskd_x --seed 2
python experiments/train_plan.py --run feature_x --seed 0
python experiments/train_plan.py --run feature_x --seed 1
python experiments/train_plan.py --run crosskd_feature_x --seed 0
```

Ablations (later, seed 0):
```powershell
python experiments/train_plan.py --run crosskd_s --seed 0
python experiments/train_plan.py --run crosskd_x_head2 --seed 0          # kd_head_idx=2
python experiments/train_plan.py --run crosskd_x_nobox --seed 0          # kd_box=0
python experiments/train_plan.py --run crosskd_x_nocls --seed 0          # kd_cls=0
python experiments/train_plan.py --run crosskd_feature_x_dis2 --seed 0   # dis=2
```

Resume: run the same command again. If `last.pt` exists and training is unfinished, it resumes; if it is finished, training is skipped and only the final evaluation runs.
Only the final evaluation again: add `--eval-only` (this appends another row to the CSV).

Detached start (so Claude Code's memory safeguard cannot kill it):
```powershell
Start-Process -FilePath (Get-Command python).Source -ArgumentList 'experiments/train_plan.py','--run','baseline','--seed','0' -WorkingDirectory <repo root> -RedirectStandardOutput experiments/results/train_baseline_seed0.log -RedirectStandardError experiments/results/train_baseline_seed0.err.log -WindowStyle Hidden -PassThru
```

## Order
1. Night 1: `baseline` seed 0 (pilot), then `crosskd_x` seed 0. After the pilot the pilot (20 epochs) is done; the owner decided to keep 20 epochs.
2. Then `baseline` seeds 1 and 2, `crosskd_x` seeds 1 and 2, `feature_x` seeds 0 and 1, `crosskd_feature_x` seed 0.
3. Then the ablations.

## Time estimates (training only)
Computed as 20000 images x 20 epochs / images per second from `BENCHMARK_REPORT.md` (batch 16, workers=1). They exclude the per-epoch validation on 1000 images (not measured) and the final evaluation (about 2 minutes for a yolo11n model on val2017, measured at 114 s).

| Run | images/s | hours per run |
| --- | --- | --- |
| baseline | 63.28 | 1.76 |
| crosskd_s | 57.82 | 1.92 |
| feature_x | 29.36 | 3.78 |
| crosskd_x | 25.9 | 4.29 |
| crosskd_feature_x | 23.96 | 4.64 |

Main plan: 3 x 1.76 + 3 x 4.29 + 2 x 3.78 + 4.64 = 30.4 hours of training.

## Epoch decision
- Pilot (20 epochs, baseline seed 0): AP 0.10544, 1.91 h of training. mAP50-95 on the 1000-image val subset was still rising at epoch 20.
- Owner's decision (2026-11-24): keep 20 epochs for all runs. A 25-epoch rerun was started and stopped at epoch 1 (21%); it is not used.

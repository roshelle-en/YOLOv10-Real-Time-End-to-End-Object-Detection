"""Train YOLOv10-N (notebook modules).

usage: python train_v10.py [--variant full|o2o_only|o2m_only|no_psa] [--batch N] [--workers N] [--smoke] [--resume]
  no --variant : the main run (runs/yolov10n_5k_500ep_3090), unchanged
  --variant    : ablation run (runs/ablations/<variant>)
"""
import argparse, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("WANDB_MODE", "disabled")

import yolov10_repro
yolov10_repro.register()
from ultralytics.models.yolov10.train import YOLOv10DetectionTrainer

RUNS = "/home/nithira/nethmi/aberdeen/runs"

p = argparse.ArgumentParser()
p.add_argument("--variant", choices=sorted(yolov10_repro.VARIANTS), help="ablation variant")
p.add_argument("--batch", type=int, default=64,
               help="batch size; nbs=64 keeps the effective batch at 64 via gradient accumulation (32 -> 2 steps)")
p.add_argument("--workers", type=int, default=8, help="dataloader workers (RAM: ~0.85 GB each)")
p.add_argument("--smoke", action="store_true", help="1 epoch on 20%% of the data (pipeline/timing test)")
p.add_argument("--resume", action="store_true", help="resume from last.pt")
a = p.parse_args()

if a.variant:
    yolov10_repro.AblationTrainer.variant = yolov10_repro.VARIANTS[a.variant]
    Trainer, model_yaml = yolov10_repro.AblationTrainer, f"{HERE}/{yolov10_repro.VARIANTS[a.variant]['yaml']}"
    project, name = f"{RUNS}/ablations", a.variant
else:
    Trainer, model_yaml = YOLOv10DetectionTrainer, f"{HERE}/yolov10n_custom.yaml"
    project, name = RUNS, "yolov10n_5k_500ep_3090"

overrides = dict(
    model=model_yaml, data=f"{HERE}/coco_5k.yaml",
    epochs=500, patience=500, batch=a.batch, nbs=64, imgsz=640, device=0, workers=a.workers,
    optimizer="SGD", lr0=0.01, lrf=0.01, momentum=0.9, weight_decay=0.0005,
    warmup_epochs=3, warmup_momentum=0.8, warmup_bias_lr=0.0, close_mosaic=10,
    amp=True, cache=False, seed=0, deterministic=True,
    save=True, save_period=25, plots=True,
    project=project, name=name, exist_ok=True,
)
if a.smoke:
    overrides.update(epochs=1, fraction=0.2, save_period=-1, plots=False, name=name + "_smoke")
if a.resume:
    overrides = dict(resume=f"{project}/{name}/weights/last.pt")

trainer = Trainer(overrides=overrides)
if a.resume:
    trainer.args.workers = a.workers  # resume restores all args from the checkpoint; allow fewer workers (RAM)
for event in trainer.callbacks:  # drop optional integrations (Ray Tune / W&B)
    trainer.callbacks[event] = [cb for cb in trainer.callbacks[event]
                                if getattr(cb, "__module__", "") not in ("ultralytics.utils.callbacks.raytune",
                                                                          "ultralytics.utils.callbacks.wb")]
trainer.train()

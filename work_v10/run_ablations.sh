#!/bin/bash
cd /home/nithira/nethmi/work_v10
for v in o2o_only o2m_only no_psa; do
  csv=/home/nithira/nethmi/aberdeen/runs/ablations/$v/results.csv; last=/home/nithira/nethmi/aberdeen/runs/ablations/$v/weights/last.pt
  if [ -f $csv ] && [ $(( $(wc -l < $csv) - 1 )) -ge 500 ]; then echo "$v already finished"; continue; fi
  echo "=== $v start $(date)"
  if [ -f $last ]; then /home/nithira/miniconda3/envs/yolov10/bin/python train_v10.py --variant $v --workers 4 --resume; else /home/nithira/miniconda3/envs/yolov10/bin/python train_v10.py --variant $v --batch 64 --workers 4; fi
  echo "=== $v exit code $? $(date)"
done

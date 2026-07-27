#!/bin/bash
WORK_DIR=../work_dirs/mavsd_90deg_lr1e4
cd ~/VMamba/segmentation
mkdir -p $WORK_DIR
PYTHONPATH=. nohup python -u tools/train.py configs/vssm/upernet_vssm_mavsd_90deg_lr1e4.py --work-dir $WORK_DIR --launcher none > $WORK_DIR/train.log 2>&1 &
echo "E3 已启动，日志: $WORK_DIR/train.log"

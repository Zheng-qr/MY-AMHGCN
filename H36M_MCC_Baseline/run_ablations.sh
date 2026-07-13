#!/bin/bash

# 确保脚本遇到错误时停止
set -e

# 定义要测试的所有模式 (先不包含 original，因为你可能已经单独测过了)
MODES=("baseline" "mirror" "cross" "centric")

echo "=================================================="
echo "Starting H36M_MCC_Baseline Ablation Studies"
echo "=================================================="

for mode in "${MODES[@]}"
do
    echo ">>> Current Training Mode: $mode"
    
    # 运行训练脚本，并将日志重定向输出，防止终端断开
    # nohup 可以保证即使 ssh 断开也能继续跑
    python train_H36M.py --ablation-mode $mode 
    
    echo ">>> Finished Mode: $mode"
    echo "--------------------------------------------------"
    
    # 可选：如果 GPU 显存释放较慢，可以强制暂停 10 秒
    sleep 10
done

echo "All ablation experiments completed successfully!"
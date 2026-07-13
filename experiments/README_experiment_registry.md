# MY-AMHGCN 实验记录使用说明

## 文件结构

- `experiment_registry.xlsx`：本地查看和筛选用的 Excel 主表。
- `experiment_registry.csv`：服务器上脚本自动更新的主表源文件。
- `update_experiment_registry.py`：半自动登记脚本，只依赖 Python 标准库。
- `notes/实验ID.md`：每次重要实验的文字复盘。

## 训练前

先确定实验 ID，推荐使用模型参数命名：

```bash
h36m_original_num64_rw0_iter40000
h36m_mirror_num64_rw0_iter40000
h36m_centric_num64_rw0_iter40000
```

训练前可以先在 `experiment_registry.csv` 里登记一行，至少填写：

- `experiment_id`
- `purpose`
- `ablation_mode`
- `num_layers`
- `reverse_weight`
- `iter_total`
- `train_command`

## 训练后自动更新

把整个 `experiments/` 目录放到服务器家目录或项目根目录。训练结束后运行：

```bash
python experiments/update_experiment_registry.py \
  --experiment-id h36m_original_num64_rw0_iter40000 \
  --train-cmd "python train_H36M.py --ablation-mode original --num 64 --reverse_weight 0 --iter 40000" \
  --job-id 作业号 \
  --out-log train.作业号.out \
  --err-log train.作业号.err \
  --checkpoint-dir ~/MY-AMHGCN/H36M_MCC_Baseline/checkpoint \
  --test-csv ~/MY-AMHGCN/H36M_MCC_Baseline/test_results_detailed_original.csv
```

脚本会自动提取：

- 作业状态、队列、开始/结束时间
- checkpoint 路径
- best iter
- Average Error 的 8 个时间点

## 手动填写字段

以下字段建议人工判断，脚本不会替你做科研结论：

- `purpose`
- `code_change_summary`
- `assumptions`
- `exception_notes`
- `valid_for_comparison`
- `paper_candidate`
- `conclusion`
- `next_action`

## 结果 CSV 的关系

`test_H36M.py` 导出的 `test_results_detailed_*.csv` 是动作级详细结果。主表只记录它的路径和 Average 摘要，避免主表过宽。

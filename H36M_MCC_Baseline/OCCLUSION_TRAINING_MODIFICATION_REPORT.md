# H36M 22点位四肢遮挡训练 Smoke 修改说明

> Archive note (2026-07-11): the smoke scripts and their generated artifacts
> were removed after validation. Formal training now uses
> `scripts/hpc_h36m_occlusion_train.sh`, which runs
> `baseline + original` across the four limb-occlusion conditions for 40000
> iterations per combination and then performs full evaluation. See
> `scripts/README_h36m_occlusion_train.md` for release and submission steps.

本次修改只实现并验证遮挡训练流程，没有进行完整训练，也没有进行完整测试。验证目标是确认遮挡数据正确、模型能完成前向/反向、loss 可计算、少量 batch 验证能跑通，并且 smoke 输出文件可以正常生成。

## 1. 修改文件概览

| 文件 | 修改类型 | 作用 |
|---|---|---|
| `datasets_setting/occlusion.py` | 新增 | 集中定义 H36M 22点位遮挡部位和置零函数 |
| `datasets_setting/h36m.py` | 修改 | 训练集读取时只对历史输入帧执行遮挡，目标帧保持完整 |
| `test_H36M.py` | 修改 | 测试函数支持 clean / occluded 输入评估，并支持限制验证 batch 数 |
| `train_H36M.py` | 修改 | 新增遮挡训练参数、smoke eval 参数、遮挡日志命名、smoke checkpoint/CSV 输出 |
| `smoke_h36m_occlusion.py` | 新增 | 单独检查四个遮挡部位的数据是否正确置零 |
| `run_h36m_occlusion_smoke_all.py` | 新增 | 自动连续运行四类遮挡 smoke 任务 |
| `run_h36m_occlusion_smoke_all.sh` | 新增 | Linux 服务器上的 bash 包装脚本，自动进入脚本目录并调用当前环境的 Python |

## 2. 具体修改说明

### 2.1 `datasets_setting/occlusion.py`

新增统一遮挡配置：

| 遮挡名称 | 22点位编号 | 含义 |
|---|---|---|
| `right_leg` | `[0, 1, 2, 3]` | 右腿链 |
| `left_leg` | `[4, 5, 6, 7]` | 左腿链 |
| `left_hand` | `[13, 14, 15, 16]` | 左前臂到左手端点 |
| `right_hand` | `[18, 19, 20, 21]` | 右前臂到右手端点 |
| `none` | `[]` | 不遮挡，保持原流程 |

新增函数：

- `validate_occlusion_part(part)`：检查遮挡名称是否合法。
- `occlusion_nodes(part)`：返回遮挡部位对应的 22点位编号。
- `apply_h36m_22_input_occlusion(motion, part, value=0.0)`：对 `[T, 66]` 或 `[B, T, 66]` 的 22点位数据执行置零遮挡。

### 2.2 `datasets_setting/h36m.py`

训练数据集新增 `occlusion_part` 参数，并从 `config.occlusion_part` 读取默认值。

遮挡位置在 `__getitem__` 中：

1. 先从原始 32点位数据中选出当前项目训练用的 22点位。
2. 再切分为历史输入 `human_motion_input` 和预测目标 `human_motion_target`。
3. 只对 `human_motion_input` 的指定节点执行置零。
4. `human_motion_target` 完全不变。

这样保证训练目标仍是完整未来姿态，符合“从缺失历史输入预测完整未来”的设定。

### 2.3 `test_H36M.py`

测试流程新增两个能力：

- `occlusion_part`：评估时可选择对输入历史帧做同样遮挡。
- `max_batches`：只跑少量 batch，用于 smoke 验证。

具体行为：

- clean eval 使用 `occlusion_part='none'`。
- occluded eval 使用训练对应的遮挡部位，例如 `left_hand`。
- 遮挡发生在测试函数把 32点位输入转成 22点位之后，模型输入维度仍是 66，不修改模型结构。
- 返回结果被转换为普通 Python `float`，避免输出里出现 `np.float64(...)`。

命令行测试脚本新增参数：

```powershell
--occlusion-part {none,left_hand,right_hand,left_leg,right_leg}
--max-eval-batches N
```

CSV 文件名改为：

```text
test_results_detailed_<ablation_mode>_occ_<occlusion_part>.csv
```

### 2.4 `train_H36M.py`

新增训练参数：

```powershell
--occlusion-part {none,left_hand,right_hand,left_leg,right_leg}
--smoke-eval-batches N
```

新增行为：

- `config.occlusion_part` 会写入配置并进入日志。
- checkpoint 目录名加入 `occ_<part>`，例如：

```text
train_H36M_baseline_occ_left_hand_bs8_num64_reverseweight0.0_<timestamp>
```

- 训练循环现在按 `--iter` 精确执行指定步数。之前 `--iter 2` 实际只会跑 1 步，现在会跑满 2 步。
- 每个 batch 前显式调用 `model.train()`，避免上一步验证切到 eval 后影响下一步训练。
- 当传入 `--smoke-eval-batches` 时，训练结束后立刻执行：
  - clean eval：`occlusion_part='none'`
  - occluded eval：使用当前训练的 `--occlusion-part`
- smoke 输出包括：
  - `smoke_eval_results_occ_<part>.csv`
  - `smoke-final-iter<iter>.pth`

### 2.5 `smoke_h36m_occlusion.py`

新增一个只检查数据、不训练模型的脚本。

检查内容：

- 四个遮挡部位的输入节点是否全部为 0。
- 目标序列是否和 clean 数据完全一致。
- 未遮挡的输入维度是否和 clean 数据完全一致。

### 2.6 `run_h36m_occlusion_smoke_all.py`

新增一个连续运行脚本，用于自动执行四类遮挡 smoke 流程。

默认行为：

1. 先执行 `smoke_h36m_occlusion.py`，检查四类遮挡数据是否正确。
2. 再按顺序运行 `baseline/original × left_hand/right_hand/left_leg/right_leg` 共 8 个训练 smoke。
3. 每个训练 smoke 默认使用：
   - `--iter 2`
   - `--batch-size 8`
   - `--num 64`
   - `--reverse_weight 0.0`
   - `--smoke-eval-batches 1`
4. 任意任务失败时默认立刻停止，避免后续输出掩盖错误。
5. 所有子命令输出会写入 `occlusion_smoke_runs/h36m_occlusion_smoke_all_<timestamp>.log`。

可用参数：

```text
--modes baseline original
--parts left_hand right_hand left_leg right_leg
--iter 2
--batch-size 8
--smoke-eval-batches 1
--dry-run
--continue-on-error
--skip-data-check
--python-exe <python路径>
```

脚本现在默认使用运行它时的当前 Python 解释器，也就是 `sys.executable`。这样更适合 Linux 服务器：先激活服务器上的 conda/venv 环境，再运行脚本，子任务会自动使用同一个环境。

如果需要手动指定解释器，可以使用 `--python-exe /path/to/python`、`--python-exe python` 或 `--python-exe python3`。

### 2.7 `run_h36m_occlusion_smoke_all.sh`

新增 Linux bash 包装脚本，方便服务器上直接运行：

1. 自动定位脚本所在目录并 `cd` 到 `H36M_MCC_Baseline`。
2. 优先使用环境变量 `PYTHON_EXE` 指定的 Python。
3. 如果没有指定 `PYTHON_EXE`，则依次尝试 `python`、`python3`。
4. 其余参数会原样传给 `run_h36m_occlusion_smoke_all.py`。

## 3. 使用方式

### 3.1 Linux 服务器推荐用法

进入项目并激活训练环境：

```bash
cd /path/to/MY-AMHGCN/H36M_MCC_Baseline
conda activate <your_env>
```

数据遮挡检查：

```bash
python smoke_h36m_occlusion.py
```

baseline 模式 smoke 训练：

```bash
python train_H36M.py --ablation-mode baseline --iter 2 --batch-size 8 --occlusion-part left_hand --smoke-eval-batches 1
```

original 模式 smoke 训练：

```bash
python train_H36M.py --ablation-mode original --iter 2 --batch-size 8 --occlusion-part left_hand --smoke-eval-batches 1
```

连续运行四类遮挡 smoke：

```bash
python run_h36m_occlusion_smoke_all.py
```

也可以用 Linux 包装脚本：

```bash
bash run_h36m_occlusion_smoke_all.sh
```

只预览命令、不执行：

```bash
python run_h36m_occlusion_smoke_all.py --dry-run
```

包装脚本的 dry-run 写法：

```bash
bash run_h36m_occlusion_smoke_all.sh --dry-run
```

如果服务器环境只提供 `python3` 命令：

```bash
python3 run_h36m_occlusion_smoke_all.py --python-exe python3
```

或使用环境变量指定：

```bash
PYTHON_EXE=python3 bash run_h36m_occlusion_smoke_all.sh
```

如果要指定 conda 环境里的 Python：

```bash
python run_h36m_occlusion_smoke_all.py --python-exe /path/to/miniconda3/envs/<your_env>/bin/python
```

### 3.2 Windows 本地参考用法

数据遮挡检查：

```powershell
C:\Users\dell\.conda\envs\yolo\python.exe smoke_h36m_occlusion.py
```

baseline 模式 smoke 训练：

```powershell
C:\Users\dell\.conda\envs\yolo\python.exe train_H36M.py --ablation-mode baseline --iter 2 --batch-size 8 --occlusion-part left_hand --smoke-eval-batches 1
```

original 模式 smoke 训练：

```powershell
C:\Users\dell\.conda\envs\yolo\python.exe train_H36M.py --ablation-mode original --iter 2 --batch-size 8 --occlusion-part left_hand --smoke-eval-batches 1
```

连续运行四类遮挡 smoke：

只预览命令、不执行：

```powershell
C:\Users\dell\.conda\envs\yolo\python.exe run_h36m_occlusion_smoke_all.py --dry-run
```

实际连续运行：

```powershell
C:\Users\dell\.conda\envs\yolo\python.exe run_h36m_occlusion_smoke_all.py
```

只跑 `baseline` 的四类遮挡：

```powershell
C:\Users\dell\.conda\envs\yolo\python.exe run_h36m_occlusion_smoke_all.py --modes baseline
```

只跑四类遮挡中的腿部：

```powershell
C:\Users\dell\.conda\envs\yolo\python.exe run_h36m_occlusion_smoke_all.py --parts left_leg right_leg
```

## 4. 本次 Smoke 验证结果

### 4.1 语法检查

命令：

```powershell
C:\Users\dell\.conda\envs\yolo\python.exe -m py_compile datasets_setting\occlusion.py datasets_setting\h36m.py test_H36M.py train_H36M.py smoke_h36m_occlusion.py run_h36m_occlusion_smoke_all.py
```

结果：通过。连续运行脚本改成 Linux 友好版本后，又使用当前 Python 对 `run_h36m_occlusion_smoke_all.py` 做了一次语法检查，结果通过。

### 4.2 四个部位数据遮挡检查

命令：

```powershell
C:\Users\dell\.conda\envs\yolo\python.exe smoke_h36m_occlusion.py
```

结果：

```text
PASS right_leg: nodes=[0, 1, 2, 3] masked_input_zero=True target_unchanged=True unmasked_input_unchanged=True
PASS left_leg: nodes=[4, 5, 6, 7] masked_input_zero=True target_unchanged=True unmasked_input_unchanged=True
PASS left_hand: nodes=[13, 14, 15, 16] masked_input_zero=True target_unchanged=True unmasked_input_unchanged=True
PASS right_hand: nodes=[18, 19, 20, 21] masked_input_zero=True target_unchanged=True unmasked_input_unchanged=True
All H36M occlusion data smoke checks passed.
```

### 4.3 baseline + left_hand 训练 smoke

命令：

```powershell
C:\Users\dell\.conda\envs\yolo\python.exe train_H36M.py --ablation-mode baseline --iter 2 --batch-size 8 --occlusion-part left_hand --smoke-eval-batches 1
```

结果：完成 2 步训练、clean eval 和 occluded eval。

输出文件：

```text
checkpoint/train_H36M_baseline_occ_left_hand_bs8_num64_reverseweight0.0_2026_07_10_14H_23M_42S/smoke_eval_results_occ_left_hand.csv
checkpoint/train_H36M_baseline_occ_left_hand_bs8_num64_reverseweight0.0_2026_07_10_14H_23M_42S/smoke-final-iter2.pth
```

CSV 内容：

```text
eval_type,occlusion_part,#2,#4,#8,#10,#14,#18,#22,#25
clean,none,38.012,72.166,121.042,138.635,154.858,160.982,160.82,148.556
occluded,left_hand,84.687,109.4,148.7,166.333,180.141,186.536,188.563,176.187
```

### 4.4 original + left_hand 训练 smoke

命令：

```powershell
C:\Users\dell\.conda\envs\yolo\python.exe train_H36M.py --ablation-mode original --iter 2 --batch-size 8 --occlusion-part left_hand --smoke-eval-batches 1
```

结果：完成 2 步训练、clean eval 和 occluded eval。

输出文件：

```text
checkpoint/train_H36M_original_occ_left_hand_bs8_num64_reverseweight0.0_2026_07_10_14H_25M_51S/smoke_eval_results_occ_left_hand.csv
checkpoint/train_H36M_original_occ_left_hand_bs8_num64_reverseweight0.0_2026_07_10_14H_25M_51S/smoke-final-iter2.pth
```

CSV 内容：

```text
eval_type,occlusion_part,#2,#4,#8,#10,#14,#18,#22,#25
clean,none,65.369,211.458,176.819,143.258,238.74,187.266,160.546,310.979
occluded,left_hand,116.102,262.95,221.3,157.165,281.481,224.843,180.82,268.718
```

### 4.5 连续运行脚本 dry-run 检查

命令：

```powershell
python run_h36m_occlusion_smoke_all.py --dry-run
```

结果：通过。脚本使用当前 Python 解释器列出 8 个默认 smoke job：

```text
baseline/left_hand
baseline/right_hand
baseline/left_leg
baseline/right_leg
original/left_hand
original/right_hand
original/left_leg
original/right_leg
```

本次只做了 dry-run 验证，没有实际连续跑完全部 8 个 smoke job。

## 5. 注意事项

- 本次没有进行完整 40000 iter 训练。
- 本次没有跑完整 8 组遮挡实验。
- smoke 数值只用于确认流程可运行，不用于论文指标比较。
- 训练 smoke 使用 `C:\Users\dell\.conda\envs\yolo\python.exe` 完成；连续运行脚本跨平台更新后，已改为默认使用当前激活环境的 Python，方便迁移到 Linux 服务器。
- `hisrep` 环境本轮检测到缺少 `easydict`，因此没有用于 smoke。
- 没有向 E 盘写入任何输出。

# MY-AMHGCN 景行作业脚本与日志说明

本文档记录当前已经验证过的景行作业写法、日志查看方式和服务器目录组织方式。适用目标项目为：

```bash
~/MY-AMHGCN/H36M_MCC_Baseline
```

当前默认训练任务是 Human3.6M，入口脚本是：

```bash
train_H36M.py
```

## 1. 推荐服务器目录结构

建议把环境、项目、脚本和实验记录分开保存：

```bash
~
|-- envs/
|   `-- amhgcn38/
|-- MY-AMHGCN/
|   `-- H36M_MCC_Baseline/
|-- amhgcn38-linux64-offline-pkgs.tar.gz
|-- amhgcn38-linux64-pkgs/
|-- env_amhgcn.sh
|-- submit_h36m_smoke.sh
|-- submit_h36m_train.sh
`-- experiments/
    |-- experiment_registry.csv
    |-- update_experiment_registry.py
    `-- notes/
```

说明：

- `~/envs/amhgcn38/` 是最终可用的离线 Python 环境。
- `~/MY-AMHGCN/H36M_MCC_Baseline/` 是项目代码目录。
- `~/amhgcn38-linux64-pkgs/` 是离线包解压后的包缓存目录，可以保留，方便重装。
- `env_amhgcn.sh` 只在作业脚本里 `source`，不要写进 `~/.bashrc`。
- `experiments/` 用于实验记录，不要和 checkpoint、训练日志混在一起。

## 2. 环境加载脚本

所有训练作业都通过 `env_amhgcn.sh` 加载环境：

```bash
source "${HOME}/env_amhgcn.sh"
cd "${AMHGCN_PROJECT}"
```

这个脚本会设置：

- `AMHGCN_ENV=${HOME}/envs/amhgcn38`
- `AMHGCN_PROJECT=${HOME}/MY-AMHGCN/H36M_MCC_Baseline`
- `PATH`
- `LD_LIBRARY_PATH`
- `PYTHONPATH`
- `MPLBACKEND=Agg`
- `OMP_NUM_THREADS=4`
- `MKL_NUM_THREADS=4`

手动检查环境时可以运行：

```bash
source ~/env_amhgcn.sh
python -c "import torch,numpy,h5py,scipy,einops,easydict,pandas,six; print(torch.__version__, torch.version.cuda)"
```

成功时应看到类似：

```text
1.7.0 11.0
```

## 3. 冒烟测试作业

冒烟测试只跑很小规模，用于确认 CUDA、依赖、数据路径和训练入口是否正常。

文件：`submit_h36m_smoke.sh`

```bash
#!/bin/bash
#JSUB -q gpu3
#JSUB -gpgpu 1
#JSUB -n 4
#JSUB -J amhgcn_smoke
#JSUB -o smoke.%J.out
#JSUB -e smoke.%J.err

set -euo pipefail

source "${HOME}/env_amhgcn.sh"
cd "${AMHGCN_PROJECT}"

python -c "import torch; print('torch:', torch.__version__); print('torch cuda:', torch.version.cuda); print('cuda available:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"

python train_H36M.py --ablation-mode baseline --num 1 --iter 2
```

提交：

```bash
jsub < submit_h36m_smoke.sh
```

查看队列：

```bash
jjobs
```

实时查看最新 20 行：

```bash
watch -n 2 "jctrl peek 作业号 | tail -n 20"
```

作业结束后查看日志文件：

```bash
tail -n 120 smoke.作业号.out
tail -n 120 smoke.作业号.err
```

## 4. 正式训练作业

文件：`submit_h36m_train.sh`

```bash
#!/bin/bash
#JSUB -q gpu3
#JSUB -gpgpu 1
#JSUB -n 4
#JSUB -J amhgcn_h36m_original
#JSUB -o train.%J.out
#JSUB -e train.%J.err

source "${HOME}/env_amhgcn.sh"
cd "${AMHGCN_PROJECT}"

python train_H36M.py --ablation-mode original --num 64 --reverse_weight 0 --iter 40000
```

提交：

```bash
jsub < submit_h36m_train.sh
```

实时查看：

```bash
watch -n 2 "jctrl peek 作业号 | tail -n 20"
```

作业完成后查看：

```bash
tail -n 120 train.作业号.out
tail -n 120 train.作业号.err
```

## 5. JSUB 头部字段说明

```bash
#JSUB -q gpu3
#JSUB -gpgpu 1
#JSUB -n 4
#JSUB -J amhgcn_h36m_original
#JSUB -o train.%J.out
#JSUB -e train.%J.err
```

含义：

- `#JSUB -q gpu3`：提交到 `gpu3` 队列。当前默认使用 `gpu3`，通常对应 A100。
- `#JSUB -gpgpu 1`：申请 1 张 GPU。
- `#JSUB -n 4`：申请 4 个 CPU 核。
- `#JSUB -J ...`：作业名，方便 `jjobs` 识别。
- `#JSUB -o train.%J.out`：标准输出日志，`%J` 会替换为作业号。
- `#JSUB -e train.%J.err`：错误输出日志，`%J` 会替换为作业号。

当前代码默认按单卡训练处理，因为训练代码没有确认过多卡并行逻辑。

## 6. 如何看作业状态

提交成功时会显示：

```text
Job <23802> is submitted to queue <gpu3> and default application <default>
```

这表示作业已经提交，不等于训练已经成功。

查看当前作业：

```bash
jjobs
```

常见字段：

- `JOBID`：作业号。
- `STAT`：状态，例如 `RUN` 表示正在运行。
- `QUEUE`：队列，例如 `gpu3`。
- `EXEC_HOST`：实际运行节点，例如 `4*gpu07`。
- `JOB_NAME`：脚本里 `#JSUB -J` 写的作业名。

如果 `jctrl peek 作业号` 显示：

```text
Job <作业号>: Job has already finished
```

说明实时 peek 已经看不到了，需要看落盘日志：

```bash
tail -n 120 train.作业号.out
tail -n 120 train.作业号.err
```

## 7. 如何判断成功或失败

成功特征：

```text
Subject: Job ... Done
Successfully completed.
```

训练脚本成功时还应看到训练输出、checkpoint 或测试结果。

失败特征：

```text
Subject: Job ... Exited
Exited with exit code 1
Exited with exit code 127
Traceback
ModuleNotFoundError
RuntimeError
CUDA error
No such file or directory
```

注意：

- `.err` 为空是最理想情况。
- `.err` 非空不一定失败，例如 `Fontconfig error: Cannot load default config file` 通常只是 matplotlib 字体配置警告。
- 如果 `.out` 显示 `Successfully completed`，但 `.err` 有 Python Traceback，仍然要以错误栈为准，不能直接当作成功。

## 8. 实验记录表配套用法

训练前登记计划：

```bash
python experiments/update_experiment_registry.py \
  --experiment-id h36m_original_num64_rw0_iter40000 \
  --status planned \
  --purpose "正式训练 original 模式作为 H36M 主实验候选" \
  --train-command "python train_H36M.py --ablation-mode original --num 64 --reverse_weight 0 --iter 40000"
```

提交作业后补作业号：

```bash
python experiments/update_experiment_registry.py \
  --experiment-id h36m_original_num64_rw0_iter40000 \
  --job-id 作业号 \
  --queue gpu3 \
  --out-log train.作业号.out \
  --err-log train.作业号.err
```

训练完成后自动提取 checkpoint 和 Average Error：

```bash
python experiments/update_experiment_registry.py \
  --experiment-id h36m_original_num64_rw0_iter40000 \
  --train-command "python train_H36M.py --ablation-mode original --num 64 --reverse_weight 0 --iter 40000" \
  --job-id 作业号 \
  --queue gpu3 \
  --out-log train.作业号.out \
  --err-log train.作业号.err \
  --checkpoint-dir checkpoint \
  --test-csv test_results_detailed_original.csv
```

脚本会自动解析：

- 作业号
- 队列
- GPU 类型
- 开始时间
- 结束时间
- 运行时长
- 成功、警告或失败状态
- best iter
- 8 个 Average Error
- Average Error 均值
- checkpoint 路径
- test CSV 路径

## 9. 建议的正式实验流程

1. 修改或确认训练脚本参数。
2. 在 `experiments/experiment_registry.csv` 登记计划。
3. 提交 `submit_h36m_smoke.sh`。
4. 冒烟测试通过后提交 `submit_h36m_train.sh`。
5. 用 `jjobs` 和 `jctrl peek` 观察作业。
6. 作业结束后查看 `.out` 和 `.err`。
7. 运行 `update_experiment_registry.py` 自动补结果。
8. 在 `experiments/notes/实验ID.md` 写结论和下一步。


## 10. 第一轮四组消融实验自动化作业

本节记录本次新增的第一轮 H36M 四组消融复现实验自动化流程。该流程只新增脚本和说明，不修改训练、模型或数据读取代码。

### 10.1 集群登录信息

当前集群配置：

- 登录节点数量：1 台。
- SSH 登录端口：`22`。
- 登录节点 IP：`172.19.248.151`。
- 服务器操作系统：`RHEL7.6`。
- 用户名：`202403080130`。

登录命令：

```bash
ssh -p 22 202403080130@172.19.248.151
```

安全要求：密码不要写入项目文档、脚本、README 或实验登记表。登录或提交时如果需要密码，在终端提示符里手动输入。

### 10.2 新增自动化脚本

新增文件：

- `scripts/hpc_first_round_ablation.sh`：超算端 JSUB 总作业脚本。
- `scripts/deploy_first_round_ablation.ps1`：Windows 本机上传并可直接提交作业的 PowerShell 脚本。
- `scripts/README_first_round_ablation.md`：第一轮自动化复现实验使用说明。

四组实验模式：

```text
baseline
mirror
cross
centric
```

每组默认训练命令模板：

```bash
python -u train_H36M.py --ablation-mode MODE --num 64 --reverse_weight 0 --iter 40000
```

### 10.3 Windows 本机一键上传并提交

在项目根目录运行：

```powershell
.\scripts\deploy_first_round_ablation.ps1 -Remote 202403080130@172.19.248.151 -Submit
```

这个命令会上传：

- `scripts/hpc_first_round_ablation.sh`
- `experiments/update_experiment_registry.py`
- `experiments/experiment_registry.csv`

然后在超算端执行：

```bash
cd ~/MY-AMHGCN/H36M_MCC_Baseline
jsub < ../scripts/hpc_first_round_ablation.sh
```

### 10.4 超算端手动提交

如果已经把脚本放到服务器，也可以登录后手动提交：

```bash
cd ~/MY-AMHGCN/H36M_MCC_Baseline
jsub < ../scripts/hpc_first_round_ablation.sh
```

查看队列：

```bash
jjobs
```

实时查看最新输出：

```bash
watch -n 2 "jctrl peek 作业号 | tail -n 20"
```

### 10.5 输出文件

作业会在项目目录下创建：

```text
~/MY-AMHGCN/H36M_MCC_Baseline/first_round_runs/RUN_ID/
```

重点查看：

- `baseline.train.log`、`mirror.train.log`、`cross.train.log`、`centric.train.log`
- `baseline.eval.log`、`mirror.eval.log`、`cross.eval.log`、`centric.eval.log`
- `first_round_summary_RUN_ID.csv`
- 调度器日志：`first_round.作业号.out` 和 `first_round.作业号.err`
- 每组测试 CSV：`test_results_detailed_baseline.csv`、`test_results_detailed_mirror.csv`、`test_results_detailed_cross.csv`、`test_results_detailed_centric.csv`

如果 `experiments/update_experiment_registry.py` 存在，脚本还会自动更新：

```text
~/MY-AMHGCN/experiments/experiment_registry.csv
```

### 10.6 验证记录和注意事项

本地已完成的脚本检查：

- `deploy_first_round_ablation.ps1` 已通过 PowerShell 语法解析检查。
- `hpc_first_round_ablation.sh` 已通过 Git Bash 的 `bash -n` 静态语法检查。
- `hpc_first_round_ablation.sh` 文件头确认无 BOM，开头字节为 `23 21 2F 62 69 6E 2F 62`，对应 `#!/bin/b`。

注意事项：

- 完整训练不要直接在登录节点运行，必须通过 `jsub` 进入 GPU 作业。
- 单个模式失败时，总脚本会继续尝试后续模式，并在 summary CSV 中记录失败状态。
- `Done` 只代表调度系统认为脚本结束，最终仍要检查 `.out`、`.err`、checkpoint、测试 CSV 和实验登记表。
- 第一轮结果是否能用于论文对比，需要人工检查 `valid_for_comparison` 和 `paper_candidate`。
### 10.7 IndentationError：环境检查阶段缩进错误

如果第一轮自动化作业很快退出，先看错误日志：

```bash
tail -n 80 first_round.作业号.err
```

如果看到：

```text
File "<stdin>", line 6
  print("[ENV] Missing modules:", ", ".join(missing))
  ^
IndentationError: expected an indented block
```

说明作业失败在 `hpc_first_round_ablation.sh` 的环境检查阶段，训练还没有开始。这不是模型、数据集或 `train_H36M.py` 的错误。

原因通常是旧版脚本里的内嵌 Python heredoc 缩进被上传工具、网页编辑器或复制粘贴破坏。Python 看到 `if missing:` 后没有缩进块，于是报错。

处理方式：

1. 用本地新版脚本覆盖服务器旧脚本：

```text
本地：C:\Users\dell\Desktop\论文相关\MY-AMHGCN\scripts\hpc_first_round_ablation.sh
服务器：~/MY-AMHGCN/scripts/hpc_first_round_ablation.sh
```

2. 在服务器上先做 Bash 语法检查：

```bash
cd ~/MY-AMHGCN/H36M_MCC_Baseline
bash -n ../scripts/hpc_first_round_ablation.sh
```

没有输出表示语法通过。

3. 重新提交：

```bash
jsub < ../scripts/hpc_first_round_ablation.sh
```

4. 重新查看新作业号的日志：

```bash
tail -n 80 first_round.新作业号.out
tail -n 80 first_round.新作业号.err
```

修复后的脚本已经把环境检查改成 shell 循环加 `python -c`，不再依赖这段易损的内嵌 Python 缩进。若之后仍失败，应根据新的 `.out` 和 `.err` 判断是缺包、路径错误、CUDA 问题还是训练阶段错误。
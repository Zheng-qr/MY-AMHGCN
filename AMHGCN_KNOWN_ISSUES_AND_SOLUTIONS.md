# MY-AMHGCN 已知问题与解决方案记录

本文档记录截至 2026-06-30 已经探明的问题、原因和当前解决方案。后续如果出现新错误，优先把它补到这里，避免重复踩坑。

## 1. Windows 路径直接粘到 Linux 终端

现象：

```text
bash: C:\Users\dell\Documents\...: command not found
```

原因：

Windows 路径不能直接作为 Linux 命令执行。服务器只认识 Linux 路径，例如 `~/xxx`、`/public/home/用户名/xxx`。

解决方案：

- 上传文件用 MobaXterm 左侧文件栏、Xftp、WinSCP 或 `scp`。
- 在服务器里运行脚本时使用 Linux 路径：

```bash
cd ~
bash server_create_env_manual_unpack.sh
```

## 2. 进入目录时少写空格

现象：

```text
-bash: cd/public/home/202403080130/: No such file or directory
```

原因：

`cd` 和路径之间缺少空格。

正确写法：

```bash
cd /public/home/202403080130/
```

如果已经在家目录，直接：

```bash
cd ~
```

## 3. 把目录当命令执行

现象：

```text
-bash: /public/home/202403080130/: Is a directory
```

原因：

输入了一个目录路径，但没有写 `cd`。

正确写法：

```bash
cd /public/home/202403080130/
```

## 4. 直接输入脚本名提示 command not found

现象：

```text
bash: server_create_env_offline.sh: command not found
```

原因：

当前目录通常不在 Linux 的 `PATH` 里，所以直接输入脚本名不会执行当前目录脚本。

解决方案：

```bash
bash server_create_env_offline.sh
```

或：

```bash
chmod +x server_create_env_offline.sh
./server_create_env_offline.sh
```

## 5. Permission denied

现象：

```text
/public/home/202403080130/server_create_env_offline.sh: Permission denied
```

原因：

脚本没有执行权限。

解决方案：

最简单方式是直接用 bash 执行：

```bash
bash server_create_env_offline.sh
```

如果希望用 `./脚本名` 执行，再加权限：

```bash
chmod +x server_create_env_offline.sh
./server_create_env_offline.sh
```

## 6. 脚本第一行报 `#!/bin/bash: No such file or directory`

现象：

```text
line 1: #!/bin/bash: No such file or directory
```

原因：

脚本可能带有 Windows BOM 或 CRLF 换行，Linux 解析第一行时会出错。

解决方案：

```bash
sed -i '1s/^\xEF\xBB\xBF//' 脚本名.sh
sed -i 's/\r$//' 脚本名.sh
bash 脚本名.sh
```

## 7. `conda create --subdir` 参数不被识别

现象：

```text
conda: error: unrecognized arguments: --subdir ...
```

原因：

服务器上的 conda 版本较旧，不支持这种写法。

当前方案：

不再依赖 `conda create --subdir`。最终采用手动解包离线 conda 包的方式创建环境。

主要脚本：

```bash
submit_create_env_manual.sh
server_create_env_manual_unpack.sh
```

## 8. conda 进程被 Killed

现象：

```text
Killed
```

原因：

不是你手动终止了程序，而是系统终止了 conda 进程。常见原因是登录节点或作业环境里 conda 解析、验证、解压时占用资源过高，或者触发平台限制。

当前方案：

- 不在登录节点完整创建环境。
- 环境创建任务用 `jsub` 提交到 GPU 队列。
- 如果 conda 事务仍然被杀，绕过 `conda create`，使用 `server_create_env_manual_unpack.sh` 手动解包。

## 9. tar 提示 Unexpected EOF

现象：

```text
tar: Unexpected EOF in archive
tar: Error is not recoverable: exiting now
```

可能原因：

- 上传文件不完整。
- 脚本解压的文件不是预期的 gzip/tar 文件。
- 之前残留的坏文件被重复使用。

检查方法：

```bash
wc -c amhgcn38-linux64-offline-pkgs.tar.gz
sha256sum amhgcn38-linux64-offline-pkgs.tar.gz
gzip -t amhgcn38-linux64-offline-pkgs.tar.gz && echo OK
```

当前确认过：

- `gzip -t ... && echo OK` 通过时，说明压缩包本身大概率没坏。
- 如果仍然失败，优先检查脚本是否解压到了正确目录、是否使用了旧残留文件。

## 10. 环境目录创建了但几乎是空的

现象：

```text
~/envs/amhgcn38
└── conda-meta
```

随后测试：

```text
ModuleNotFoundError: No module named 'torch'
```

原因：

环境创建过程半路失败，只创建了目录或少量元数据，没有真正装入 Python 包。

解决方案：

检查：

```bash
ls -R ~/envs
bash check_env_install_result.sh 作业号
```

如果确认环境为空或缺包，重新使用手动解包脚本：

```bash
jsub < submit_create_env_manual.sh
```

## 11. CondaVerificationError: cudatoolkit corrupted

现象：

```text
CondaVerificationError: The package for cudatoolkit ... appears to be corrupted.
The path 'lib/libnvvblas.so...' specified in the package manifest cannot be found.
```

原因：

conda 包缓存中存在残缺的 `cudatoolkit` 解压目录，导致 conda 验证失败。这个问题不一定说明上传的总压缩包坏了。

当前方案：

- 不再依赖 conda 的包验证事务。
- 使用 `server_create_env_manual_unpack.sh` 逐个解包 `.tar.bz2` 到 `~/envs/amhgcn38`。
- 脚本会把旧环境移动为：

```text
~/envs/amhgcn38.broken.时间戳
```

## 12. 作业运行很久但日志不再增长

现象：

- `jjobs` 显示作业仍然 `RUN`。
- `jctrl peek 作业号` 只有前几行。
- `tail create_env.作业号.out` 长时间没有新内容。
- `~/envs/amhgcn38` 没有新增有效文件。

判断：

这通常说明环境创建卡在 conda 事务、包验证或解压阶段。

当前方案：

如果 10 到 15 分钟没有文件增长，并且目录仍然几乎为空，停止继续等 conda 方案，改用手动解包方案。

## 13. `jctal` command not found

现象：

```text
bash: jctal: command not found
```

原因：

命令拼错了。

正确命令：

```bash
jctrl peek 作业号
```

## 14. `jctrl peek` 显示 Job has already finished

现象：

```text
Job <23802>: Job has already finished
```

含义：

作业已经结束，实时 peek 看不到内容了。

解决方案：

直接看日志文件：

```bash
tail -n 120 train.作业号.out
tail -n 120 train.作业号.err
```

环境创建作业则看：

```bash
tail -n 120 create_env_manual.作业号.out
tail -n 120 create_env_manual.作业号.err
```

## 15. `Exited with exit code 127`

现象：

```text
Exited with exit code 127
```

含义：

通常是命令找不到，例如脚本路径写错、脚本没有上传、文件名不一致。

解决方案：

先确认文件存在：

```bash
cd ~
ls
```

再用完整方式运行：

```bash
bash ~/脚本名.sh
```

## 16. `ModuleNotFoundError: No module named 'torch'`

现象：

```text
ModuleNotFoundError: No module named 'torch'
```

原因：

环境没有正确创建，或者当前 shell 没有加载 `env_amhgcn.sh`。

解决方案：

```bash
source ~/env_amhgcn.sh
python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

如果仍然报错，检查：

```bash
ls ~/envs/amhgcn38/bin/python
ls ~/envs/amhgcn38/lib/python3.8/site-packages/torch
```

没有这些文件就说明环境仍然不完整，需要重装环境。

## 17. `ModuleNotFoundError: No module named 'six'`

现象：

```text
ModuleNotFoundError: No module named 'six'
```

常见触发位置：

```text
h5py/_hl/compat.py
import six
```

原因：

手动解包 conda 包时，部分 noarch Python 包被放在了环境顶层的 `site-packages`，没有合并到：

```bash
~/envs/amhgcn38/lib/python3.8/site-packages
```

当前解决方案：

运行：

```bash
bash fix_manual_env_noarch.sh
```

后来这个修复已经整合进 `server_create_env_manual_unpack.sh`，新建环境时会自动合并 noarch 包。

验证：

```bash
source ~/env_amhgcn.sh
python -c "import torch,numpy,h5py,scipy,einops,easydict,pandas,six; print(torch.__version__, torch.version.cuda)"
```

成功输出：

```text
1.7.0 11.0
```

## 18. smoke 作业里出现 IndentationError

现象：

```text
IndentationError: expected an indented block
```

原因：

这是测试脚本里内联 Python 代码缩进写错，不是环境坏了。

解决方案：

使用当前版本的 `submit_h36m_smoke.sh`，其中 CUDA 检查写成单行表达式：

```bash
python -c "import torch; print('torch:', torch.__version__); print('torch cuda:', torch.version.cuda); print('cuda available:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
```

## 19. Fontconfig error

现象：

```text
Fontconfig error: Cannot load default config file: No such file: (null)
```

原因：

matplotlib 或系统字体配置缺失。这个通常不是训练失败的根本原因。

处理方式：

- 如果 `.out` 显示训练正常完成，且没有 Python Traceback，可以先记为 warning。
- 当前 `env_amhgcn.sh` 已设置：

```bash
export MPLBACKEND=Agg
```

这样可以避免服务器无图形界面时 matplotlib 尝试打开交互后端。

## 20. `Done` 不等于实验结果一定有效

现象：

景行日志显示：

```text
Subject: Job ... Done
Successfully completed.
```

说明：

这表示调度系统认为脚本正常结束，但实验是否有效还要继续检查：

- `.err` 是否为空或只有非致命 warning。
- 是否生成 checkpoint。
- 是否生成预期 CSV。
- 训练参数是否是本次计划参数。
- 数据路径是否正确。

实验记录表里的 `valid_for_comparison` 和 `paper_candidate` 必须人工判断。

## 21. 数据集目录不要改成 README 里的 h3.6m

问题：

README 里可能写 `h3.6m`，但当前代码实际使用的是：

```bash
./datasets/h36m/
```

解决方案：

保持项目里的数据目录：

```bash
H36M_MCC_Baseline/datasets/h36m
```

不要改成 `h3.6m`。

## 22. 不要在登录节点跑完整训练

原因：

当前代码依赖 `.cuda()`，完整训练必须在 GPU 作业里跑。

正确流程：

```bash
jsub < submit_h36m_smoke.sh
jsub < submit_h36m_train.sh
```

登录节点只做：

- 文件检查
- 日志查看
- 实验记录更新
- 很轻量的 import 检查

## 23. 当前最终可用方案

环境安装：

```bash
jsub < submit_create_env_manual.sh
```

环境检查：

```bash
source ~/env_amhgcn.sh
python -c "import torch,numpy,h5py,scipy,einops,easydict,pandas,six; print(torch.__version__, torch.version.cuda)"
```

冒烟测试：

```bash
jsub < submit_h36m_smoke.sh
```

正式训练：

```bash
jsub < submit_h36m_train.sh
```

看最新 20 行实时日志：

```bash
watch -n 2 "jctrl peek 作业号 | tail -n 20"
```

训练结束后补实验记录：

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


## 24. 第一轮四组消融实验自动化复现流程

任务：
把第一轮 H36M 四组对照实验包装成一次性自动化流程，尽量不改训练、模型、数据读取代码，只新增脚本和说明文档。

本次新增文件：
- `scripts/hpc_first_round_ablation.sh`：超算端 JSUB 总作业脚本。
- `scripts/deploy_first_round_ablation.ps1`：Windows 本机上传并可直接提交作业的 PowerShell 脚本。
- `scripts/README_first_round_ablation.md`：第一轮自动化复现实验使用说明。

四组实验：
```text
baseline
mirror
cross
centric
```

默认训练参数：
```bash
python -u train_H36M.py --ablation-mode MODE --num 64 --reverse_weight 0 --iter 40000
```

自动化流程：
1. 在 Windows 本机运行 `deploy_first_round_ablation.ps1`，把自动化脚本和实验登记脚本上传到超算。
2. 超算登录节点通过 `jsub` 提交 `hpc_first_round_ablation.sh`。
3. 作业内顺序运行 `baseline`、`mirror`、`cross`、`centric` 四组训练。
4. 每组训练结束后，脚本从最新匹配 checkpoint 目录里自动选择 Average Error 均值最低的 checkpoint。
5. 使用该 checkpoint 运行 `test_H36M.py`，生成 `test_results_detailed_MODE.csv`。
6. 在 `first_round_runs/RUN_ID/` 下保存每组训练日志、测试日志和总汇总表 `first_round_summary_RUN_ID.csv`。
7. 如果 `experiments/update_experiment_registry.py` 存在，自动补充 `experiments/experiment_registry.csv`。

推荐本机提交命令：
```powershell
.\scripts\deploy_first_round_ablation.ps1 -Remote 202403080130@172.19.248.151 -Submit
```

超算端手动提交命令：
```bash
cd ~/MY-AMHGCN/H36M_MCC_Baseline
jsub < ../scripts/hpc_first_round_ablation.sh
```

验证记录：
- `deploy_first_round_ablation.ps1` 已通过 PowerShell 语法解析检查。
- `hpc_first_round_ablation.sh` 已通过 Git Bash 的 `bash -n` 静态语法检查。
- `hpc_first_round_ablation.sh` 文件头确认无 BOM，开头字节为 `23 21 2F 62 69 6E 2F 62`，对应 `#!/bin/b`。

注意：
- 这个流程不会自动证明实验可用于论文；最终仍要检查 `.out`、`.err`、checkpoint、CSV 和实验登记表。
- 单个模式失败时，脚本会继续尝试后续模式，并在 summary CSV 中记录失败状态。
- 不要在登录节点直接运行完整训练，完整训练必须通过 `jsub` 进入 GPU 作业。

## 25. 当前集群登录节点与安全记录方式

当前集群信息：
- 登录节点数量：1 台。
- SSH 登录端口：`22`。
- 登录节点 IP：`172.19.248.151`。
- 服务器操作系统：`RHEL7.6`。
- 用户名：`202403080130`。

登录命令：
```bash
ssh -p 22 202403080130@172.19.248.151
```

Windows 本机上传并提交第一轮四组消融实验：
```powershell
.\scripts\deploy_first_round_ablation.ps1 -Remote 202403080130@172.19.248.151 -Submit
```

安全记录原则：
- 项目文档只记录 IP、端口、用户名和命令。
- 密码不写入 `AMHGCN_KNOWN_ISSUES_AND_SOLUTIONS.md`，也不写入脚本、README、实验登记表或任何仓库文件。
- 登录或提交时如果需要密码，在终端提示符里手动输入。
- 如果后续改用 SSH key，优先在本机 `~/.ssh/config` 或命令参数中配置私钥路径，不要把私钥或密码提交到项目目录。
## 26. 第一轮自动化脚本环境检查阶段出现 IndentationError

现象：
提交 `hpc_first_round_ablation.sh` 后，作业很快结束，查看错误日志：

```bash
tail -n 80 first_round.作业号.err
```

看到类似输出：

```text
File "<stdin>", line 6
  print("[ENV] Missing modules:", ", ".join(missing))
  ^
IndentationError: expected an indented block
```

含义：
这个错误发生在自动化脚本最前面的环境检查阶段，训练还没有真正开始。它不是 `train_H36M.py`、模型结构或数据集的问题。

原因：
旧版 `hpc_first_round_ablation.sh` 使用了内嵌 Python heredoc 做环境检查：

```bash
python - <<'PY'
...
if missing:
    print(...)
PY
```

如果网页上传、复制粘贴或平台编辑器破坏了缩进，服务器实际读到的 Python 就会变成：

```python
if missing:
print(...)
```

Python 要求 `if missing:` 后面必须有缩进，所以直接报 `IndentationError`。

当前修复方案：
本地脚本 `scripts/hpc_first_round_ablation.sh` 已经把环境检查改成更稳的 shell 循环加 `python -c`，不再依赖这段易被缩进破坏的内嵌 Python。

修复后需要做：
1. 重新上传本地新版脚本，覆盖服务器旧脚本：

```text
本地：C:\Users\dell\Desktop\论文相关\MY-AMHGCN\scripts\hpc_first_round_ablation.sh
服务器：~/MY-AMHGCN/scripts/hpc_first_round_ablation.sh
```

2. 在服务器上检查脚本语法：

```bash
cd ~/MY-AMHGCN/H36M_MCC_Baseline
bash -n ../scripts/hpc_first_round_ablation.sh
```

如果没有输出，说明 Bash 语法正常。

3. 重新提交作业：

```bash
jsub < ../scripts/hpc_first_round_ablation.sh
```

4. 再次查看日志，确认能打印环境信息并进入训练：

```bash
tail -n 80 first_round.新作业号.out
tail -n 80 first_round.新作业号.err
```

补充判断：
- 旧作业已经因为脚本语法问题失败，不需要继续等。
- 重新提交后会生成新的作业号，后续以新作业号为准。
- 如果 `.err` 不再出现 `IndentationError`，但 `.out` 显示 `[ENV] Missing modules: ...`，那才是 Python 环境缺包问题，需要回到环境安装检查。
## 27. A100 40GB 显存只显示占用 5GiB 且训练速度异常慢

现象：
第一轮自动化作业 `23930` 跑在 `gpu3` 队列和 `gpu07` 节点，日志确认显卡为：

```text
[ENV] gpu: NVIDIA A100-PCIE-40GB
NVIDIA A100-PCIE-40GB ... 40960MiB
```

但平台资源监控里显示：

```text
GPU 利用率大多约 20% 到 50%
显存使用量约 5.17 GiB
```

同时训练速度明显异常：本机 16G RTX 3060 曾经约 4 小时跑完一组 40000 iter，而当前 A100 约 4 小时只跑到 10000 iter 左右。

重要判断：
`5.17 GiB` 是当前程序实际使用的 GPU 显存，不是平台只分配了 5GiB。A100 的总显存已经由日志确认是 40GB。显存占用稳定通常说明模型、batch size 和 PyTorch 缓存规模稳定，不代表显卡被限制。

已经排除的点：
- 作业确实运行在 A100 上，不是 CPU 作业。
- `torch.cuda.is_available()` 为 `True`。
- 远端核心代码和本地代码 md5 一致，暂时排除上传错版本：

```text
train_H36M.py                 4e5a34c2457e07f99534fe181244da24
models/config.py              a97b15c38d4e231ea9a2a9e8ec81bb07
models/HypergraphModel.py     64a5fa866fe08793b443ae1e8e261166
datasets_setting/h36m.py      3da156a8023fae2f424922b9da967b3d
datasets_setting/h36m_eval.py 8fa4a512222bfbd831231338d66c5f17
```

当前最可能原因：
- A100 GPU 利用率低，程序没有把 A100 喂满。
- 当前模型维度较小，`hidden_dim=66`、`seq_len=50`、`batch_size=256`，可能产生大量小 kernel，A100 对这种小任务不一定比 3060 有明显优势。
- 当前环境是 `torch 1.7.0 + cuda 11.0`，对 A100 可运行，但版本较老，性能可能不理想。
- 训练中每 500 iter 做一次完整验证并打印 `Mean Error`，验证阶段可能由 CPU、DataLoader 或评估循环拖慢。
- 作业只申请了少量 CPU 核，监控里 CPU 利用率长期较高时，可能存在 CPU/验证/数据处理瓶颈。

容易误判的点：
登录节点当前 `(base)` 环境执行：

```bash
python -c "import torch"
```

可能报：

```text
ModuleNotFoundError: No module named 'torch'
```

这不代表作业环境没有 torch。作业脚本会 `source ~/env_amhgcn.sh`，日志已经证明作业环境中 torch 可用。登录节点手动检查时也应先执行：

```bash
source ~/env_amhgcn.sh
python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

诊断方案：
新增专用平台诊断脚本：

```text
scripts/hpc_platform_probe.sh
```

同时 `train_H36M.py` 新增可选参数：

```bash
--batch-size
```

注意：`--batch-size` 默认为 `None`，不传时仍然使用原始 `config.py` 中的 `batch_size=256`，所以正式实验默认行为不变。该参数只用于平台测速和 A100 利用率诊断，不应把不同 batch size 的结果直接混入论文对照。

诊断脚本默认短跑：

```text
batch_size = 256, 512, 1024
iter = 600
mode = baseline
```

并在 GPU 作业内部记录：

```bash
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu --format=csv -l 10
```

这样不需要从登录节点 `ssh gpu07`，也能获得训练期间真实 GPU 利用率、显存和功耗。

使用方法：
1. 上传或覆盖：

```text
H36M_MCC_Baseline/train_H36M.py
scripts/hpc_platform_probe.sh
```

2. 提交诊断作业：

```bash
cd ~/MY-AMHGCN/H36M_MCC_Baseline
jsub < ../scripts/hpc_platform_probe.sh
```

3. 查看诊断结果：

```bash
tail -n 80 probe.作业号.out
ls platform_probe_runs/
```

重点看：

```text
platform_probe_runs/RUN_ID/batch256.nvidia_smi.csv
platform_probe_runs/RUN_ID/batch512.nvidia_smi.csv
platform_probe_runs/RUN_ID/batch1024.nvidia_smi.csv
platform_probe_runs/RUN_ID/batch256.time.txt
platform_probe_runs/RUN_ID/batch512.time.txt
platform_probe_runs/RUN_ID/batch1024.time.txt
```

如何判断：
- 如果 batch size 增大后 GPU 利用率明显升高、单位 iter 时间下降，说明当前慢主要是小 batch/小模型没有喂满 A100。
- 如果 batch size 增大后 GPU 利用率仍低，继续排查 PyTorch/CUDA 版本、CPU/IO、验证循环或平台调度限制。
- 正式复现实验仍应使用 `batch_size=256`，除非明确决定重新定义实验设置并重新跑所有对照。
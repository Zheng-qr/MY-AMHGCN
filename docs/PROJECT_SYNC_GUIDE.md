# MY-AMHGCN 本机-服务器同步与实验记录方法

你的问题本质上不是“记不住”，而是缺少一套固定账本。建议以后把项目拆成三本账：

1. 文件快照账：每次上传前、上传后、下载结果后，都生成一份 manifest 清单。
2. 实验登记账：每次训练前后继续维护 `experiments/experiment_registry.csv`。
3. 结果位置账：每次实验的 checkpoint、日志、CSV、图像只在登记表和实验笔记里写一次，不靠聊天记录回忆。

## 1. 固定路径

| 内容 | 本机路径 | 服务器路径 |
| --- | --- | --- |
| 项目根目录 | `C:\Users\dell\Desktop\论文相关\MY-AMHGCN` | `~/MY-AMHGCN` |
| 训练代码 | `H36M_MCC_Baseline/` | `~/MY-AMHGCN/H36M_MCC_Baseline/` |
| 提交脚本 | `scripts/` | `~/MY-AMHGCN/scripts/` |
| 实验登记 | `experiments/` | `~/MY-AMHGCN/experiments/` |
| H36M 配置/数据说明 | `H36M_MCC_Baseline/datasets_setting/`、`H36M_MCC_Baseline/datasets/h36m/` | 同名目录 |
| 训练输出 | `local_archive/historical_outputs/cross/`、`local_archive/historical_outputs/mirror/`、`local_archive/historical_outputs/temp/check_points/`、`H36M_MCC_Baseline/results/` | 以服务器实际输出目录为准 |

原则：代码、脚本、实验登记表优先同步；checkpoint、TensorBoard、图片、临时日志只下载“论文需要或排错需要”的那部分。

## 2. 每次上传前做一份本机快照

在项目根目录运行：

```powershell
python scripts/build_file_manifest.py --profile source
```

它会在 `transfer_manifests/` 下面生成一份类似这样的文件：

```text
manifest_source_电脑名_20260711_153000.csv
```

这份清单记录了代码、脚本、配置、实验登记表、文档的路径、大小、修改时间和 SHA256。以后你不需要靠记忆判断“我到底改了哪几个文件”。

## 3. 上传后在服务器也生成一份快照

把本次要同步的代码、脚本和 `scripts/build_file_manifest.py` 上传到服务器后，在服务器项目根目录运行：

```bash
python scripts/build_file_manifest.py --profile source
```

然后把服务器生成的 `transfer_manifests/manifest_source_*.csv` 下载回本机。

## 4. 对比本机和服务器是否一致

在本机项目根目录运行：

```powershell
python scripts/compare_file_manifests.py transfer_manifests/本机清单.csv transfer_manifests/服务器清单.csv
```

结果会告诉你：

- `added`：服务器多出来的文件。
- `removed`：服务器缺少的文件。
- `modified`：同一路径但内容不一致。
- `maybe_modified`：大文件未计算哈希，只能根据大小或时间判断。

如果 `modified` 或 `removed` 不为 0，就先不要提交训练，先补传或确认是不是故意不同。

## 5. 每次训练前登记实验

继续使用现有登记表：

```text
experiments/experiment_registry.csv
```

每次训练前至少写清楚：

- `experiment_id`
- `purpose`
- `train_command`
- `code_change_summary`
- `assumptions`
- 本次使用的 manifest 文件名

manifest 文件名可以先写在 `code_change_summary` 或 `assumptions` 里，例如：

```text
source manifest: transfer_manifests/manifest_source_DESKTOP_20260711_153000.csv
```

这样以后看到一个 checkpoint，就能倒查它对应哪一版代码、哪一组参数、哪次上传。

## 6. 每次训练结束后只记录四件事

训练结束后，不要把结果散落在聊天记录里。固定补到 `experiment_registry.csv` 和 `experiments/notes/实验ID.md`：

1. 作业号和 `.out`、`.err` 路径。
2. 最优 checkpoint 路径。
3. 测试 CSV 路径。
4. 这次结果能不能用于论文对比，以及下一步做什么。

已有脚本 `experiments/update_experiment_registry.py` 可以辅助补日志、checkpoint 和 Average Error。

## 7. 建议的日常节奏

每次改代码：

```text
改代码 -> 生成本机 source manifest -> 上传 -> 服务器生成 source manifest -> 下载清单 -> 对比 -> 再训练
```

每次训练完：

```text
查看 .out/.err -> 下载关键结果 -> 生成 results manifest -> 更新实验登记表 -> 写实验笔记
```

这套流程的核心好处是：你不需要记“哪些文件在哪里”，只需要保留每次的 manifest 和实验登记表。

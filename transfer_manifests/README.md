# Transfer Manifests

这个目录用于保存本机和服务器生成的文件快照清单。

建议命名习惯：

- `manifest_source_*.csv`：代码、脚本、配置、实验登记表。
- `manifest_results_*.csv`：训练日志、结果 CSV、图像、实验笔记。
- `diff_*.csv`：两份清单的对比结果。

不要把大体积 checkpoint 全部当成日常同步对象。确实需要记录 checkpoint 时，优先记录路径、大小和最优指标；只有要归档论文关键模型时，再单独下载保存。

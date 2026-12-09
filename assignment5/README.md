# 作业五运行说明

所有命令默认从本目录执行，推荐 Python 3.12。课程数据保留在仓库根目录的 `data/BME1322-Assignment-5-2026F/assignment5-data/`。

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe main.py --stage all --smoke
.venv/Scripts/python.exe main.py --stage all
.venv/Scripts/python.exe status.py
```

`--smoke` 的两批一轮结果隔离到 `smoke/`，不能用于作业结论。正式运行默认 40 轮、四个 worker、八个 CPU 计算线程；GPU 可用时自动使用 GPU。

支持 `--stage train/infer/explain/ablations/report`、`--data PATH`、`--output PATH`、`--device cpu/cuda/auto`。全量为九次主实验和十三次新增对照，共 22 次训练。阶段顺序为训练→推理→消融→归因→报告。`--stage report` 不重新训练；`--stage infer` 需要本地已有检查点。

已完成运行通过 manifest 校验配置、数据、环境及训练相关源码后自动复用；身份变化时必须另选输出目录，不自动覆盖。中断的单次运行从第一轮重跑；完整运行可跳过。检查点、训练日志、数据和环境不提交，存档统计与预测提交。

正式训练耗时较长，可在另一终端运行 `status.py` 查看进度；它不会改写训练。不要同时启动两个指向同一输出目录的训练进程。

报告从 JSON 重建；`attribution_notes.json` 可按 `cnn_样本索引` / `vit_样本索引` 保存逐图审阅文字。没有人工审阅时报告明确显示待核查，不编造病灶定位结论。

推理契约和参考容差结果保存在 `preds/*.metrics.json`、`figures/results.json` 和 `figures/acceptance.json`。参考 `per_class_recall` 字段误用 F1，本实现以混淆矩阵计算真实召回率，不复制该错误。

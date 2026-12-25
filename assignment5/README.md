# 作业五 · 皮肤镜七分类与归因

[实验报告](report.md) · [四道讨论题](analysis.md) · [第 2.5 节复现核查](reproduction.md) · [验收结果](figures/acceptance.json)

所有模型都恢复到课程参考宽度。自写实现与直接调用课程原脚本的九次训练在本机得到相同的准确率、宏平均 F1 和混淆矩阵，360 轮损失与验证宏平均 F1 都在原脚本四位小数的打印精度下相同。按发布表验收，准确率 9/9 通过，宏平均 F1 5/9 通过。MLP 和 ViT 各自的种子 0、2 仍超差。

## 运行

从本目录执行。课程分发包放在仓库根目录的 data/BME1322-Assignment-5-2026F/assignment5-data/，保留文件名及划分。正式实验使用 Windows 11、Python 3.12.13、CPU、四个计算线程和四个数据加载进程。依赖版本见 [requirements.txt](requirements.txt)。

~~~powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe main.py --stage all
~~~

已有环境直接运行最后一行。自动选择设备，GPU 上启用混合精度。本机未检测到可用 CUDA。要在不覆盖正式结果的情况下重算，另加 --output .cache/fresh，使用一个未运行过的目录。只在配置、数据、软件环境、训练源码和处理器集合一致时复用本地已完成的实验。课程数据、检查点、逐轮日志和缓存不入库，克隆后需先全量运行。

~~~powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe main.py --stage infer
.venv/Scripts/python.exe infer.py --ckpt runs/cnn_s0/best.pt --split test --out preds/cnn_s0.csv --verify
.venv/Scripts/python.exe main.py --stage report
.venv/Scripts/python.exe audit.py
.venv/Scripts/python.exe status.py
~~~

训练、推理、消融、归因、报告分别使用 train、infer、ablations、explain、report 阶段。--smoke 隔离存放开发用结果。每份预测旁的 .metrics.json 包含原始指标、重复及换批核查、温度缩放和风险曲线。audit.py 重新读取原始标签、18 份 CSV、22 份检查点、逐轮日志和训练子集，检查正式结果。详见[逐次验收](figures/verification.json)。

CNN 采用 48/96/192 三段，末段维持 7×7，保留默认内存布局。Windows 混合核心处理器上临时选取当前可用的性能核，每个物理核使用一个逻辑核，训练结束恢复原设置。速度测试见 speed_test.py。原始训练、验证和测试划分顺序使用同一组常驻加载进程，每次迭代保留课程基种子消耗和训练批次的随机顺序。测试推理阶段独立从检查点重建，顺序读取，无随机增强。

## 复核发布表和课程脚本

[三方核对表及诊断结论](reproduction.md)给出逐组原始来源。九份独立输出保存在 figures/reference/，其中逐轮日志只保留课程脚本已打印的精度。正式训练 22 次，课程原脚本 9 次，八线程诊断另 9 次。共 40 次完整训练，后两类不参与正式模型选择和正式单次耗时验收。

若要从空目录重建全部独立对照，可在 CPU 环境运行下列命令。原版脚本在 Windows 上会多次创建数据加载进程，耗时数小时。

~~~powershell
.venv/Scripts/python.exe main.py --stage all --diagnostics --output .cache/independent
~~~

- check_loader.py 记录真实训练、验证和测试加载器跨轮数据摘要，sensitivity.py 记录首步数值差异。
- run_reference.py 用独立进程直接执行课程 baselines.py，每个模型和种子各跑 40 轮。已存档的原版输出会复用，要强制重跑请用全新输出目录。
- thread_study.py 只改变计算线程数，另存八线程结果。compare_runs.py 生成三方数值对照，evidence.py 生成核查文档与差值图。
- zero_control.py 在诊断副本上检查卷积边界和解析 CAM，不改变提交检查点。
- reporting.py 从正式结果生成报告和讨论。review.md 与 attribution_notes.json 是本批实验的文字判读，review_signature.txt 绑定正式指标、混淆矩阵和归因网格。重新训练后若输入发生变化，旧文字不会自动沿用，需针对新样本重新判读。无历史审阅资料的新目录不会自动附上旧图注。

课程数据限教学使用，不用于诊断。未使用预训练权重。数据与算法来源及 AI 使用说明见报告末尾。

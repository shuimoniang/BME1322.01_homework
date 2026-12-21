# SkinGuard：面向跨肤色公平性与防漏诊的皮肤病变单控制器复核智能体

SkinGuard（BME1322 人工智能课程 Final Project）面向皮肤恶性肿瘤基层初筛与复核场景，定位为**单控制器的确定性复核智能体**。系统在不微调冻结视觉编码器、推理期不使用真实肤色标注的前提下，结合外围皮肤 `ITA°` 估计、按估计肤色动态调整 `ResNet50` 与 `ViT-B/16` 权重、同折 2 良 2 恶相似病例参考分、FairCal 肤色校准以及 35%–65% 低置信区间渐进式闭环再取证，并实现自动报告 `v1` 与医生纠偏 `v2` 的强状态隔离。

## 1. 提交包目录结构

```text
project/
├── README.md          # 环境配置、复现命令、随机种子与预期输出说明
├── proposal.md        # 课程项目立项方案
├── 系统架构图.png      # 立项阶段系统架构参考图
├── report.md          # 正式书面报告（含附录表 A1–A3、典型病例表 B 与参考文献 C）
├── video.mp4          # 课程演示成片（1920×1080 MP4，2分58秒，约 47 MB）
├── data.md            # Stanford DDI 与 PAD-UFES-20 数据来源、许可与防泄漏说明
├── ai-usage.md        # AI 工具使用声明与核查纠错实例
├── figures/           # report.md 引用的 4 张 300 DPI 科研插图（fig1–fig4）
├── results/           # 汇总指标表（results.csv, scale_summary.csv, scale_groups.csv, ablation.csv, audit.json）及图表副本
└── src/
    ├── requirements.txt           # 锁定 Python 依赖清单
    ├── skinguard/                 # 核心后端、FairCal 校准、状态机与审计模块
    ├── film6/                     # V6 复核工作台后端、交互式前端与科研绘图脚本
    ├── film5/                     # 特征读取、外折检索与交接简报底层模块
    ├── knowledge_lab_20261217/    # 本地脱敏皮肤科形态资料库与检索接口
    ├── scripts/                   # DDI 五折评测、可控故障注入审计与复现入口脚本
    └── tests/                     # 离线单元测试与集成回归套件（33 个测试文件）
```

## 2. 环境依赖

- **操作系统 / Python**：Windows 10/11 或 Linux x86-64，Python `3.10` / `3.11`
- **核心包**：`torch==2.5.1`、`torchvision==0.20.1`、`scikit-learn==1.7.2`、`fastapi==0.128.0`、`uvicorn==0.40.0`、`pillow==10.4.0`、`numpy==1.24.4`、`scipy==1.10.1`、`matplotlib==3.7.0`、`pytest==9.0.2`
- 安装方式（在 `project/` 目录下执行）：

```bash
pip install -r src/requirements.txt
```

## 3. 核心复现命令与预期输出

> 说明：完整模型评测需在本地挂载只读原始影像数据（见 `data.md`）并配置预提取特征缓存；离线单元测试与汇总图表验证可在无原始图像时运行。

1. **运行离线单元测试与集成测试**（使用合成响应，约 10–25 秒）：
   ```powershell
   $env:PYTHONPATH = "src"
   pytest src/tests -q
   ```
   预期结果：自动化逻辑、状态隔离、`v1/v2` 哈希校验与审计恢复用例通过；依赖本地未分发私有缓存的历史阶段测试按预期跳过。

2. **重跑 DDI 五折纯视觉对照与可控缺陷审计**（需挂载本地只读 DDI 数据集，随机种子固定为 `42`，纯视觉对照与特征重放全流程约 3–8 分钟，取决于 GPU/CPU 环境）：
   ```powershell
   $env:PYTHONPATH = "src"
   $env:SKINGUARD_DDI_ROOT = "<本地只读 DDI 根目录>"
   python src/scripts/phase10_ddi_benchmark.py --mode local --stage all
   python src/scripts/phase11_pilot.py --stage decisions
   python src/scripts/phase11_pilot.py --stage report
   ```
   预期核心输出（与 `results/results.csv`、`results/scale_summary.csv`、`results/audit.json` 一致）：
   - **DDI 651 例五折**：按各折样本量加权的 AUROC **`0.7437`**（高于 `ResNet50` `0.7195`、`ViT-B/16` `0.7350` 及手工基线 `M1–M3b` `0.5849–0.6048`）；自动结案 609 例判对 481 例（**`79.0%`**）。
   - **闭环再取证**：116 例中有 74 例补查后退出灰区。这 74 例的准确率从 **55.4%（41/74）升至 75.7%（56/74），提高 20.3 个百分点**；固定预算 $K=98$ 下捕获 **`33/88` 例（`37.5%`）** 漏检。
   - **跨肤色表现**：651 例全队列初评灵敏度 **`48.8%`**，深肤色 `FST V–VI` 灵敏度达 **`45.8%`**（较 `ViT` 高 `+6.2%`）；609 例自动结案跨肤色准确率分别为 `82.4%` / `77.6%` / `77.3%`。
   - **可控缺陷审计（首折）**：5 类共 20 例注入缺陷检出率与修复率均达 **`100%`**（Precision/Recall `1.00`），20 例正常对照 **`0` 误报**，`v1` 覆写率 **`0%`**。

3. **启动交互式复核工作台后端**（需完整本地运行时特征包）：
   ```powershell
   $env:PYTHONPATH = "src;src/film6;src/film5;src/knowledge_lab_20261217"
   $env:SG6_DB = ".runtime/manual_demo.sqlite"
   python -m uvicorn station6:APP --app-dir src/film6 --host 127.0.0.1 --port 8766
   ```
   启动后访问 `http://127.0.0.1:8766/interactive` 即可体验 `DDI_315`、`DDI_140`、`DDI_479` 实时分步复核与 `v2` 签发。

## 结果与绘图入口

[正式报告](report.md)及 `figures/` 下的图 1–3 展示闭环评估，图 4 展示 FairCal 分组消融。[视觉消融与单图分析](results/visual_ablation/README.md)分别使用 651 例和 60 例，结果与脚本按实验分目录存放。运行 `python src/film6/plot_report_figures.py` 可用随附汇总表重绘正文图。

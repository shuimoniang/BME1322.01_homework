# SkinGuard：面向跨肤色公平性与防漏诊的皮肤病变单控制器复核智能体

SkinGuard（BME1322 人工智能课程 Final Project）面向皮肤恶性肿瘤基层初筛与复核场景，采用单控制器确定性复核架构。在不微调冻结视觉编码器、推理期不读取真实肤色标注的前提下，系统结合外围皮肤 `ITA°` 估计、按估计肤色动态调整 `ResNet50` 与 `ViT-B/16` 权重、同折 2 良 2 恶相似病例参考分、FairCal 肤色校准及 35%–65% 灰区两轮渐进补查，并隔离自动报告 `v1` 与医生纠偏 `v2`；同时提供数值消融与逐例配对重放脚本，用于核验 `Qwen3.5-9B` 五图知识检索（M2）迁移实验。

## 1. 提交包目录结构

```text
project/
├── README.md          # 环境配置、复现命令、随机种子、预期输出与实测耗时
├── proposal.md        # 课程项目立项方案
├── 系统架构图.png      # 立项阶段系统架构参考图
├── report.md          # 正式书面报告（含附录表 A1–A4、典型病例表 B 与参考文献 C）
├── video.mp4          # 课程演示成片（1920×1080 MP4，2分58秒，约 47 MB）
├── data.md            # Stanford DDI 与 PAD-UFES-20 数据来源、许可与防泄漏说明
├── ai-usage.md        # AI 工具使用声明与核查纠错实例
├── figures/           # report.md 引用的 5 张 300 DPI 科研插图（fig1_architecture_v2、fig2–fig5）
├── results/           # 汇总指标表（results.csv、scale_summary.csv、scale_groups.csv、ablation.csv、audit.json、report_update_bundle.json）
└── src/
    ├── requirements.txt           # 锁定 Python 依赖清单
    ├── skinguard/                 # 核心后端、FairCal 校准、状态机与审计模块
    ├── film6/                     # V6 复核工作台后端、交互式前端与科研绘图脚本
    ├── film5/                     # 特征读取、外折检索与交接简报底层模块
    ├── knowledge_lab_20261217/    # 本地脱敏皮肤科形态资料库与检索接口
    ├── scripts/                   # DDI 五折评测、可控故障注入审计、数值消融与配对回放脚本
    └── tests/                     # 离线单元测试与集成回归套件
```

## 2. 环境依赖

- 操作系统 / Python：Windows 10/11 或 Linux x86-64，Python `3.10`–`3.12`
- 核心包：[PyTorch](https://www.google.com/search?q=https%3A%2F%2Fpytorch.org%2F)（`>=2.5.1`）、`torchvision>=0.20.1`、[scikit-learn](https://www.google.com/search?q=https%3A%2F%2Fscikit-learn.org%2F)（`>=1.7.2`）、[FastAPI](https://www.google.com/search?q=https%3A%2F%2Ffastapi.tiangolo.com%2F)（`>=0.128.0`）、`uvicorn>=0.40.0`、`pillow>=10.4.0`、`numpy`、`scipy`、`matplotlib`、[pytest](https://www.google.com/search?q=https%3A%2F%2Fdocs.pytest.org%2F)（详见 `src/requirements.txt`；独立多卡 VLM 推理环境另需 `transformers 5.8.0` 及匹配 GPU 依赖）
- 安装方式（在 `project/` 目录下执行）：

```bash
pip install -r src/requirements.txt
```

## 3. 核心复现命令、实测耗时与预期输出

> 说明：完整模型评测需在本地挂载只读原始影像数据（见 `data.md`）并配置预提取特征缓存；离线单元测试、汇总图表与数值消融可在无原始图像时运行。

1. **运行离线单元测试与集成测试**（约 10–25 秒）：
   ```powershell
   $env:PYTHONPATH = "src"
   pytest src/tests -q
   ```
   预期结果：自动化逻辑、状态隔离、`v1/v2` 哈希校验与审计恢复用例通过；依赖本地未分发私有缓存的历史阶段测试按预期跳过。

2. **重跑 DDI 五折纯视觉对照与可控缺陷审计**（随机种子 `42`，需挂载本地只读 DDI 数据集）：
   ```powershell
   $env:PYTHONPATH = "src"
   $env:SKINGUARD_DDI_ROOT = "<本地只读 DDI 根目录>"
   python src/scripts/phase10_ddi_benchmark.py --mode local --stage all
   python src/scripts/phase11_pilot.py --stage decisions
   python src/scripts/phase11_pilot.py --stage report
   ```
   - 实测耗时与内存：在本地 CPU（Intel Core Ultra 9 285K，Windows 11，Python 3.12）上基于封存预提取特征重算全量 651 例（肤色调权、Platt、近邻映射、FairCal 与三级路由），首次批处理（含读取解析两份封存特征文件）耗时 24.4 ms，热运行中位耗时 2.38 ms（单例均值 0.0037 ms，P95 0.0041 ms），进程峰值内存 186.9 MB；完整纯视觉特征提取与对照约 3–8 分钟（取决于 GPU/CPU）。多卡 `Qwen3.5-9B` 推理耗时与显存未在本机单卡复测。
   - 预期核心输出（与 `results/results.csv`、`results/report_update_bundle.json`、`results/audit.json` 一致）：
     - DDI 651 例五折：合并五折 AUROC `0.7400`（各折样本加权均值 `0.7437`，高于 `ResNet50` `0.7195`、`ViT-B/16` `0.7350` 及手工基线 `M1–M3b` `0.5849–0.6048`）；自动结案 609 例判对 481 例（`79.0%`）。
     - 闭环再取证：116 例灰区样本中 74 例收敛退出，同分母准确率由初评 `41/74 (55.4%)` 升至退出后 `56/74 (75.7%)`（`+20.3` 个百分点，纠正 25 例、改错 10 例），余 `42` 例转交医生；固定预算 $K=98$ 下捕获 `33/88` 例（`37.5%`）漏检。
     - 跨肤色表现：651 例全队列初评灵敏度 `48.8%`，深肤色 `FST V–VI` 灵敏度 `45.8%`（高于 `ViT` 6.2 个百分点）；609 例自动结案跨肤色准确率依次为 `82.4%`、`77.6%`、`77.3%`。
     - 可控缺陷审计（首折）：5 类共 20 例注入缺陷检出率与修复率均为 `100%`（Precision/Recall `1.00`），20 例正常对照 `0` 误报，`v1` 覆写率 `0%`。

3. **五图知识检索（M2）数值消融与逐例配对审计**：
   ```powershell
   python -B -X utf8 weight_ablation.py <历史.runtime根目录>
   python -B -X utf8 paired_replay.py calibrated.csv <scale_private.json> <ddi_metadata.csv>
   ```
   预期结果：`weight_ablation.py` 复现仅换肤色权重 `0/0`（95% 区间 `[0, 0]`）及同步恢复 `C=1` 净增 `+1`（`[0, 3]`，490→491）；缺少原运行机私有 `calibrated.csv` 时，`paired_replay.py` 明确报缺并停止。

4. **启动交互式复核工作台后端**（需完整本地运行时特征包）：
   ```powershell
   $env:PYTHONPATH = "src;src/film6;src/film5;src/knowledge_lab_20261217"
   $env:SG6_DB = ".runtime/manual_demo.sqlite"
   python -m uvicorn station6:APP --app-dir src/film6 --host 127.0.0.1 --port 8766
   ```
   启动后访问 `http://127.0.0.1:8766/interactive`，可查看 `DDI_315`、`DDI_140`、`DDI_479` 分步复核与 `v2` 签发流程。

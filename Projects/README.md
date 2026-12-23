# SkinGuard：跨肤色皮肤病变初筛与分轮复核

SkinGuard 由戴梦瑶和姚侍成为 BME1322 人工智能课程开发。系统按确定性规则组织初评、补查和人工交接。

## 三分钟演示

下载[工作台 HTML](src/workbench/index.html)（GitHub 文件页点击 **Download raw file**），用 Chrome 或 Edge 打开。按照[演示讲稿和答辩提示](video_script.md)操作。公开版提供三例数值演示和全队列汇总，不含病例照片或原始模型回执。

按数字 **1、2、3** 选择直接结案、补查改判、转交医生三条路径。按 **空格** 逐步展示，按 **F** 完成初评。工作台读取已保存的实验输出，在浏览器中计算三路分数、映射和分流。补查调用已保存的当轮结果。签核记录仅存于当前浏览器，演示无需联网。

## 文件

- [proposal.md](proposal.md)：立项方案；其中架构图是立项阶段方案。
- [report.md](report.md)：最终报告、实验与参考文献。
- [data.md](data.md)：数据来源、使用条件及知识卡取用规则。
- [ai-usage.md](ai-usage.md)：AI 使用及核查纠错记录。
- `figures/` 和 `results/`：报告图表、汇总结果及部分分析脚本。
  `src/film6/` 为旧版演示程序，使用早期病例与参数；最终实验结果以报告和 `results/single_full/` 为准。
- `src/`：系统代码、知识库、脚本、依赖和测试。

## 环境与复现

测试及绘图耗时取决于计算机配置。仓库未提供完整重放的可核验耗时，运行前请确认本地缓存与依赖齐全。

在 `project/` 下使用 Python 3.10 安装依赖。下列命令安装实验与测试环境；完整重放还需要授权数据、模型权重和未公开缓存：

```powershell
pip install -r src/requirements.txt
pip install pandas
$env:PYTHONPATH = "src"
pytest src/tests -q --basetemp=.runtime\pytest_tmp
```

部分测试依赖本地影像和未公开的特征缓存。DDI 五折及内部划分使用 `src/skinguard/phase11_data.py` 中的种子 42。[主分析](results/workflow_comparison.csv)将各轮开发集分类线映射到 50%，决策分落在 42.5% 至 57.5% 时补查，满两轮仍在区间内则交接。全队列取每例最后一次模型判断，自动结案指标排除交接病例。详见[逐轮结果](results/single_full/round_metrics.csv)和[灰区扫描](results/single_full/gray_scan.csv)。[选权和消融说明](results/visual_ablation/README.md)提供依赖及命令。全量配对评估见报告附录 D 和[五折汇总](results/single_full/metrics.csv)。

访问 DDI 和 PAD-UFES-20 的方式见 [data.md](data.md)。原始病例图像及模型权重不在本项目目录中。

[旧版工作台服务](src/film6/station6.py)依赖原运行环境中的模型特征、判读回执及影像，仓库中的代码和缓存不足以单独启动该服务。最终实验结果以报告和五折汇总为准。以下命令重绘已提供汇总数据对应的报告图表，无需访问病例照片。命令会覆盖对应图表，建议先备份。

```powershell
python -B src/film6/plot_report_figures.py
python -B results/visual_ablation/figures/plot_subgroup_stages.py
python -B results/visual_ablation/figures/plot_weights.py
python -B results/visual_ablation/figures/plot_gray.py
```

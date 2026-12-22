# 视觉与知识卡权重实验

报告按三模块固定融合评估 651 例。`auc_fixed` 为视觉分 36.5%、近邻分 14.5%、图文分 49%，`fair=1` 开启初评分组校准。`visual_base/` 记录视觉分内部的调权扫描。

视觉实验在每折 F 集的内层折外预测上，以 logloss 选择融合权重。主分析用开发集工作点将各轮分类线映射到 50%，三轮共用闭区间 [42.5%, 57.5%]。D 集在特异度不低于 80% 的阈值中，先选择真阳性数最多者，再按真阴性数和阈值从大到小依次打破平局。E 集用于评估。

## 三模块五折扫描

附录图 D1 使用[开发集网格](../single_full/development_grid.csv)。近邻分和图文分各以 0.5 个百分点改变，视觉分占余量。每种校准状态各 20,301 个组合，颜色表示五折开发集平均 AUROC。图中只标出开启 FairCal 时平均 AUROC 最高的固定配比。五折共用这一配比，开发集病例在其他折参与评估，结果属于内部分析。扫描网格的分类指标按各组合的开发集工作点统计。用 `python -B figures/plot_weights.py` 重绘，添加 `--interactive` 可生成本地交互图。

## 配对消融

在本目录运行以下命令，EXPERIMENT_DIR 指向授权的实验缓存目录，需有 visual.csv、scores.csv、locked.json 和 oof.csv。VISUAL_OOF 为视觉模型逐例文件，RF_OOF 为随机森林折外结果，POOL_JSON 为共同初筛名单。REPLAY_DIR 指向含 numeric.csv、calibrated.csv 和 SHA256SUMS 的补查存档。逐例输出 centered15_oof.csv 仅写入私有实验目录。

```powershell
python -B figures/development_grid.py EXPERIMENT_DIR ../single_full/development_grid.csv
python -B figures/paired_weights.py EXPERIMENT_DIR
python -B figures/audit_rounds.py EXPERIMENT_DIR/centered15_oof.csv REPLAY_DIR
python -B figures/compare_workflow.py --oof EXPERIMENT_DIR/centered15_oof.csv --visual VISUAL_OOF --rf RF_OOF
python -B figures/paired_decisions.py EXPERIMENT_DIR VISUAL_OOF POOL_JSON
python -B figures/replay_cases.py RUNTIME_DIR DDI_METADATA_CSV --predictions EXPERIMENT_DIR/centered15_oof.csv
python -B figures/plot_main.py
python -B figures/plot_subgroup_stages.py
```

[配对分析](figures/paired_weights.py)先关闭初评 FairCal，再分别移除近邻分和图文分。每组均从固定配比单独出发，保留项按原比例归一化。移除近邻分仍使用训练参照选卡。各组按映射分达到 50% 判恶性，复用相同的补查分数。结果包括[五折指标](../single_full/metrics.csv)、[分组明细](../single_full/module_groups.csv)和[判对数差异](../single_full/paired_weights.csv)。pred 表示全队列初评，last 表示双方共同自动结案子集，net 的方向是 compared 减 reference。原始折号从 0 起，报告和 fold_errors.csv 从 1 起。

## 补查核验

[配对脚本](figures/paired_weights.py)同时输出[排序和误报分解](../single_full/review_diagnostics.json)。前者按一对良恶性病例中接受补查的数量统计排序变化，后者追踪仅完整模型初评误报的良性病例。

[审计脚本](figures/audit_rounds.py)验证 numeric.csv 的 SHA-256，再按 fold 和 id 核对两份存档中 651 例的 P1、P2 分数和阈值。两轮补查按各折训练集上的独立逻辑回归计分。P1 使用 Numeric_Stack、全图分类分和排除首轮四张图后的参照相似度差。P2 再加中央区域分类分、PAD 分类分和 PAD 近邻差。各轮独立估计组偏移，使用本轮开发集工作点映射决策分。B、Q、V 的组合决定哪些病例进入补查，补查分类器未读取初评组合分。

[每折阈值](../single_full/round_thresholds.csv)用概率表示，development_locks.csv 的 cut 也是概率，[原阈值对照](../single_full/spec80_supplement.csv)与映射分类等价。visual_fixed50.csv 单列视觉分直接按原概率 50% 分类的结果，附录 C 使用 visual_base/metrics.csv 的开发集工作点，auto 指 SkinGuard 的自动结案子集。[逐轮汇总](../single_full/round_metrics.csv)中 auto 始终以相同的自动结案病例为分母，entered 仅看进入该轮者，exit 仅看该轮退出者。provisional 包含待人工核查的暂定分类。每行 fn_added 和 fn_fixed 都相对上一轮计算。已结案者的判断不再更新。

## 对称灰区扫描

[扫描结果](../single_full/gray_scan.csv)和[补查率与准确率图](../single_full/gray_scan.png)比较按开发集分类线居中的分流方案。权重 B/Q/V 固定为 36.5% / 14.5% / 49%，开启 FairCal。每折、每轮用原概率 p 和该轮 Spec80 阈值 t 计算 `s = sigmoid(logit(p) - logit(t))`。s 为决策分，50% 表示该轮的分类线。三轮共 1,953 个潜在判定与原工作点逐一相符。

灰区以 50% 为中心，包含两个端点。总宽从 0 至 100 每次增加 5 个百分点，0 表示不补查。取总宽为 10 的倍数时，两端各移动 5 个百分点。初评进入灰区才调用第一次补查，仍在灰区才调用第二次，最后仍在区间内则转交。复用已保存的逐例分数。

- reported=1 标记报告选用的总宽 15 个百分点。按全队列末次模型准确率比较，总宽 15 和 20 均判对 523/651。前者少补查 80 例、少转交 21 例。区间按折外结果回顾性选择，尚待独立验证。
- dev_rate 统计 400 个开发位置中的初评补查率，nearest_dev_10 标记该比例最接近 10% 的档位。开发集缺少同一运行环境的逐例补查分数。
- p1、p2 分别为两轮补查人数，handoff 为交接数。auto_acc 只计算自动结案病例。漏诊、误报、分组敏感度、纠正和改错均使用该档自动结案子集。
- provisional_acc 按全部 651 例计算，交接病例取最后一次模型判断。报告档位中初评、第一次补查后、第二次补查后分别判对 498、515、523 例。医生签核结果不计入模型评估。分母为零时留空。

在本目录运行以下命令，使用配对消融生成的私有文件 `centered15_oof.csv` 中三列 cut、cut1、cut2 及各轮概率。实验目录还需包含 `visual.csv`、`scores.csv` 和 `locked.json`。

```powershell
python -B figures/scan_gray.py EXPERIMENT_DIR
python -B figures/plot_gray.py
```

## 环境与数据

Python 3.9+，依赖 [NumPy](https://numpy.org/)、[pandas](https://pandas.pydata.org/)、[SciPy](https://scipy.org/) 和 [scikit-learn](https://scikit-learn.org/)；绘图需要 [Matplotlib](https://matplotlib.org/) 和 [Plotly](https://plotly.com/python/)。

视觉脚本依赖项目 `src/skinguard/phase11_data.py` 和 `phase11_fit.py`，需要本地 DDI 数据、冻结特征及五折 vision 缓存。设置 `SKINGUARD_PROJECT` 为本仓库 `project` 目录，`SKINGUARD_DDI_ROOT` 为 DDI 数据目录，然后执行 `python -B visual_base/scan.py`。模型版本、元数据哈希和分折规则须与代码一致；脚本生成的逐例和阈值文件应留在本地。

附件提供汇总、脚本和静态图。病例照片、完整逐例预测、模型缓存和密钥留在本地。

# 数据说明

本项目不提供原始临床图像、患者级元数据表或模型权重。访问数据需遵循各来源的使用条件。

## DDI

[Stanford Diverse Dermatology Images](https://ddi-dataset.github.io/) 为病理确诊的多肤色临床照片数据集，使用前按其研究使用协议申请。原始 656 张中排除编号 291、292、293、297、546，保留 651 张：恶性 166、良性 485。按良恶性和肤色分层划分五折，种子为 42；每折区分训练 F、校准 C、开发 D 与评估 E，具体规则见 `src/skinguard/phase11_data.py`。推理时使用由图像估计的肤色信息，训练阶段使用标注肤色分层和平衡样本权重，评估阶段用它统计分组表现。

来源：DANESHJOU R, et al. *Science Advances*, 2022, 8(32): eabq6147. [DOI](https://doi.org/10.1126/sciadv.abq6147)。

## PAD-UFES-20

[PAD-UFES-20](https://data.mendeley.com/datasets/zr7vgbcyr2/1) 提供手机采集的临床照片，数据集页面列出 CC BY 4.0 许可。第二次补查使用其中 BCC、SCC、MEL、NEV、SEK 五类，按患者和病灶联合去重，每个病灶取一张，共 1,240 张；它是外部参照库，不参与 DDI 五折底座训练。

来源：PACHECO A G C, et al. *Data in Brief*, 2020, 32: 106221. [DOI](https://doi.org/10.1016/j.dib.2020.106221)。

## 医学知识库

[病种索引](src/knowledge_lab_20261217/conditions.psv)将训练参照中的 78 个标签映射为中文名称。工作台的 18 个对照主题用于浏览。全量图文实验从[扩展库](results/single_full/knowledge.json)的 41 张性状卡中选择与四张参照病种相关的两张，附上匹配的病种卡及可用的肤色说明。只发送目标照片和文字，不发送目标病名、真实肤色或参照照片。

[取卡与核验代码](results/visual_ablation/figures/audit_cards.py)按记录重建卡文并核对回执。[使用明细](results/single_full/card_usage.csv)列出三类资料在校准、开发及评估集的引用次数，含零命中项。来源见[本地登记](results/single_full/sources.json)。

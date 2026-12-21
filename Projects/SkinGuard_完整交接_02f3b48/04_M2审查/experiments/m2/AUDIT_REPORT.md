# 固定 M2 审查与换权重试验

审查对象为提交 68de5f87d2970158fc1cc9b1b44f6aafa40ffcaa 的本地快照。B 的公开汇总保存在 results/。C 使用原 V6 的数值基座及 B 的 15% Qwen 模型概率，两者的图文输入、分类和补查定义须一致。正式 report.md 保留，改稿建议见 REPORT_PLAN.md。

## 判定及分母

**未确认提升。** 在同一份本机特征上，只换肤色权重，651 例初评判别全部一致。图文融合后是否出现翻转仍需逐例模型概率。数据来自 DDI 651 张图像，恶性 166 张、良性 485 张。以下初评 AUROC 统一合并五折预测，A 的 0.743747 为各折 AUROC 加权值，不能与 B 的合并值直接相减。

|指标|A 原 V6 数值封存|B 修改前五图知识 M2|C 旧基座 + 同一 M2 概率|
|---|---:|---:|---:|
|初评正确、FN、FP|491、85、75|500、87、64|缺逐例读出|
|初评 AUROC（合并）|0.740020|0.746814|待验证|
|仅灰区：P1 / P2 / 转交|116 / 66 / 42|119 / 65 / 44|待验证|
|仅灰区：自动正确 / 自动数|481/609|482/607|待验证|
|灰区或跨界：P1 / P2 / 转交|数值基准相对自身无跨界|132 / 68 / 45|待验证|
|灰区或跨界：自动正确 / 自动数、FN / FP|481/609、92 / 36|481/606、91 / 34|待验证|
|知识覆盖|20例旧文字回执试点|651例共1302次卡片命中、17/18种|待输入指纹验证|
|实测推理耗时/峰值显存|该封存表无记录|公开表无记录|本次没有运行 GPU 推理|

A 的“两轮补查次数”由合计 182 减去首轮 116 得 66。A 的自动 FP 由 609−481−92 得 36。A 与 B 及 B 与 C 的共同自动病例纠正/改错、区间缺失。不能使用双方总体正确数之差代替配对。B 对同环境数值基准的记录为初评纠正12、改错3，净差9，95%区间[2,17]；灰区或跨界的共同自动病例605张，纠正4、改错2，净差2，区间[−3,7]。B 与同环境纯五图在该末轮共同605张上纠正2、改错2，区间[−4,4]。三项历史对照均未提供本次替换效果。

## 在本机完成的数值试验

运行 weight_ablation.py。使用本机五折原特征、原 F/C/D/E、原病例标签和训练折近邻映射。F 拟合视觉分标定，C 拟合肤色组偏移，D 锁定特异度工作点。更换权重后按同一规则重新拟合后两者。未在 E 上调整阈值或选择模型。只比较三个固定组合。保存逐折权重与全部汇总于 weight_ablation_results.json。下表为**数值基线**，没有插入模拟 LLM 概率。

|数值设置|正确/FN/FP|AUROC|AP|Brier|灰区|
|---|---:|---:|---:|---:|---:|
|M2 网格均方误差选权、Platt C=0.1|490/86/75|0.740405|0.516896|0.160071|122|
|仅换旧肤色权重，C=0.1|490/86/75|0.740268|0.517128|0.160124|122|
|旧肤色权重及旧 C=1|491/85/75|0.740020|0.516930|0.159419|116|

只有第三折的 ResNet50 三组权重从 50/45/55% 变为 45/50/55%。仅换权重的逐例平均绝对概率变化 0.0494 个百分点，纠正0、改错0，固定外折配对净差区间[0,0]。同时恢复 C=1 后平均变化1.605个百分点，纠正1、改错0，区间[0,3]。区间来自折内配对Bootstrap 5000次，seed 42，仅覆盖本次固定预测。最后一种重建的全651例概率与 V6 封存逐例核对通过。本机第一行与公开 B 数值对照（491/86/74）相差一例正确数；故使用同一本机特征只支持隔离两个数值因素，未复现原运行机器的全部输入。不能逐例归因 B/C，不能确认提升。

## 输入、证据与问题

- 高：原 numeric.py:52–55 的网格 Brier 选权及 C=0.1 与 V6 封存的训练内 log-loss 选范围、C=1 不同，影响 B、偏移、工作点与路由。参照 NUMERIC_AUDIT.md 及独立的 weight_ablation.py。历史 B 保留现有汇总及原提交，新协议产生的结果需单独命名。
- 高：运行机器私有文件未包含在快照，evaluate.py 按输入清单和正反方向回执生成 calibrated.csv。现有 aggregate CSV 无法还原模型概率与病例对应关系。高成本 GPU 当时的 6238 个唯一路径读出来自原汇报，没有本机实测耗时或峰值显存。nvidia-smi 显示本机 1 张 RTX 5060 Ti、显存总量 16311 MiB；历史启动脚本使用多卡。environment.txt 记录 CPU torch，独立 VLM 环境仍需实际锁文件。
- 中：原 evaluate.py 合并两个输入表及配对依赖行对齐，初评配对用 id>0 代表全量。统计修复、行号、检查结果见 EVALUATION_AUDIT.md。
- 中：推理缓存首次创建、无效分片、推理子进程退出及死 explain 路径与输入身份检查，见 INPUT_AUDIT.md。纯五图和完整知识提示同时改变核对指令，所以二者的差异含指令效应。比较两卡和完整检索时内容和选卡规则共同改变。
- 低：42 个核心同名 Python 文件中，36 个只有换行/BOM差异，2 个字节相同。4 个 AST 不同的文件是 api.py（工作台路由）、llm_client.py（配置/连接复用）、phase4_review.py（临时文件持久化）、retrieval.py（词项排序）。课程目录另有 19 个 Phase11 文件。这里比较的是目录版本差异，并非把上述变化归在该提交的 21 个文件中。记录见 review_inventory.py。
- model snapshot c202236235762e1c871ad0ccb60c8ee5ba337b9a。默认 Hugging Face 缓存未见指定 Qwen 目录。已找到课程资料库、DDI 元数据、旧 Phase11 五折特征、旧 V6 封存，散列验证通过。正式项目子目录未见按历史布局要求的 dmy_final 与 architecture-replay。快照自带 scripts/v6_mm_input.py，执行历史脚本还需匹配的运行布局和私有输入。原始病例数据只读。

## 复现命令

在实验目录使用 <本机路径已省略> python）。历史工程绝对路径为 <本机路径已省略>，以 PowerShell 变量 $hist 表示。下列命令中的 $scan 为 Join-Path $hist '.runtime/experiments/p0_neighbor_scan_20261217'。

~~~powershell
python -B -X utf8 review_inventory.py ..\..\..\project $scan
python -B -X utf8 weight_ablation.py $hist
python -B -m pytest -q --basetemp=.runtime\pytest_tmp
python -B -X utf8 paired_replay.py calibrated.csv "$scan/scale_private.json" "<本机路径已省略>"
~~~

最后一条在当前机器明确报缺 calibrated.csv。取得原运行机器的匹配回执、inputs.json、manifest.json、numeric.csv、calibrated.csv、SHA256SUMS 和运行环境后，可先核对指纹及 B 的全部公开初评和路由指标，再用同一份已校准 Qwen 分数重算 C。paired_replay.py 使用逐例外折 ID、真值、相同后续评分器和两种路由，输出 B/C 配对统计。若只有脱敏汇总，C 维持空白。完整源级再推理还需要历史 banks.json、原图与 PAD、BiomedCLIP 特征、相同模型快照及 GPU 运行环境。项目评估限于这些问题与验证条件。
## 最终验收记录

在上述 pytest 命令前设置 `$env:SKINGUARD_V6_RUNTIME = Join-Path $hist '.runtime'`。初次目录级 pytest 发现封存测试错误读取 pytest 参数，已改为测试函数使用指定的真实运行目录，并移除模拟包导入。重新运行实验目录全套：8 passed，1 条第三方弃用警告，pytest 报告 1.52 秒。包含 651 例真实封存复算、各折参照顺序扰动拒绝、融合、两种路由和公开汇总检查。真实模型推理与历史 GPU 用时待核验。单独的缺失输入试验运行 paired_replay.py，得到明确的 Missing M2 per-case calibrated output: calibrated.csv。
实际操作中仅当 numeric.py --mode archived-v6 --archive-root <历史.runtime目录> 已通过模型、参照、分折及预测匹配检查，且核对原运行的输入/读出指纹后，才解释 paired_replay.py 的 C。运行历史全流程请使用新建的实验运行目录，finish.sh/evaluate.py 按历史约定写入 m2/results。
原快照 scripts/v6_mm_input.py:40,61 在 G01/G02 中每例选择一张；“历史两卡”应表述为候选卡规则。原运行实际导入相邻工程的脚本，需核对原 SHA256SUMS 后确定其每例数量。C 的正式结果保留空白。

修复及新增文件按用途列出：
- 输入与启动：infer.py、protocol.py、run.sh、INPUT_AUDIT.md。
- 数值：numeric.py、numeric_v6.py、test_numeric_v6_replay.py、NUMERIC_AUDIT.md。
- 统计：evaluate.py、check.py、evaluation_validation.py、test_evaluation_validation.py、EVALUATION_AUDIT.md。
- 对照与报告：weight_ablation.py、weight_ablation_results.json、paired_replay.py、review_inventory.py、AUDIT_REPORT.md、REPORT_PLAN.md。

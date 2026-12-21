from pathlib import Path
import re,shutil,runpy
w=Path('SkinGuard_ablation/github_worktree/project')
local=Path('../BME1322-dmy/project')
def get(path):return (w/path).read_text(encoding='utf-8-sig')
def put(path,s):
 (w/path).write_text(s,encoding='utf8')
 shutil.copyfile(w/path,local/path)
old=get('report.md')
tail=old[old.index('## 6. 组内贡献声明'):]
tail=tail.replace('三轮冲突生成交接单','连续三轮处于灰区，生成交接单').replace('高置信直接放行正确','直接结案，判断正确').replace('初评对 41 → 退出对 56 (纠 25 / 错 10)','同一批病例初评 41/74（55.4%），退出 56/74（75.7%）')
tail=tail.replace('各列最优值已加粗','自动结案与全队列分母不同').replace('**50.0%**','50.0%').replace('**57.8%**','57.8%').replace('**45.2%**','45.2%')
tail=tail.replace('### 附录 B：','视觉消融的[逐项指标](results/visual_ablation/visual_base/metrics.csv)与[配对区间](results/visual_ablation/visual_base/paired.csv)另列。单图实验的[三元权重图](results/visual_ablation/figures/weights_triangle.png)和[固定视觉配比曲线](results/visual_ablation/figures/fixed_weights.png)供查阅。\n\n### 附录 B：')
body="# SkinGuard：皮肤病变初筛中的跨肤色评估与疑难病例复核\n\n## 1. 问题与目标\n\n皮肤科医生查看病灶照片时，需要判断哪些照片值得再看一次。光照、背景肤色和病灶边缘的对比度都会影响图像中的可见线索。DDI 和跨肤色人机协作研究提示，整体准确率可能掩盖不同肤色组的检出差异（Daneshjou 等，2022；Groh 等，2024）。\n\n我们把任务分成三个问题。第一，在相同的复核名额下，系统能把多少初筛漏掉的恶性病例送回医生视野？第二，当系统把握不足时，补充证据能纠正多少错误，又会引入多少新错误？第三，两个视觉模型按估计肤色调整权重后，恶性检出率最低的组有没有改善？\n\n全文以恶性为阳性，良性为阴性。漏诊指将恶性判为良性，误报指将良性判为恶性。敏感度衡量实际恶性病例中有多少被检出，特异度衡量实际良性病例中有多少被正确排除。\n\n## 2. 方案与实现\n\n### 2.1 数据划分与评估\n\n清洗后的 Stanford DDI 包括 651 例，其中恶性 166 例、良性 485 例。我们按良恶性和肤色分层做五折交叉验证。每折留出 130 或 131 例作为评估集 E，其余病例分为训练集 F（360 或 361 例）、校准集 C（80 例）和开发集 D（80 例）。每例只进入一次 E 集。\n\nF 集内部用交叉验证生成折外预测，训练分类器并建立参照库。C 集估计肤色组偏移。各方案分别在 D 集上选择阈值，先要求特异度至少达到 80%，再取检出恶性病例最多的阈值。若检出数相同，优先减少误报，仍相同则取较高阈值。这个要求适用于开发集，评估集的实际特异度另行报告。系统预测时看不到目标病例的病理结果和标注肤色。\n\n![系统架构](figures/fig1_architecture.png)\n\n*图 1　控制器根据当前分数决定结案、补查或交接。*\n\n### 2.2 系统怎样给出初评\n\n系统用冻结的 ResNet50 和 ViT-B/16 提取视觉特征。肤色估计器结合图像特征和病灶外围皮肤的个体类型角（ITA°），输出浅、中、深三组概率。系统用这三个概率加权对应的 ResNet50 权重，ViT 取余量。两者各占 45%–55%，融合后通过 Platt 标定得到视觉分 B。\n\n系统从训练库分别取两例恶性和两例良性参照，计算两组与目标图的平均余弦相似度之差，再用逻辑回归映射为近邻分 Q。每类取相同数量，可以避免良性病例在库中占多数而直接左右投票。系统按 **0.95B + 0.05Q** 合成初评分。5% 是该实验预设的近邻权重，附录表 A3 列出移除近邻分的结果。\n\n我们借鉴 FairCal 的分组校准思路（Salvador 等，2022）。在 C 集的良性病例中，系统计算各估计肤色组与全体样本的第 80 百分位分数差，在对数几率尺度上扣除相应偏移。组内良性样本不足 10 例时，该组偏移取零。\n\n### 2.3 控制器如何补查与交接\n\n控制器把分类阈值和补查条件分开使用。分类阈值决定良恶性倾向；当恶性概率落在 35%–65% 时，控制器启动补查。第一次补查使用 BiomedCLIP 全图特征，排除初评已经用过的 DDI 参照。若分数仍在区间内，第二次补查使用中央区域特征和来自 PAD-UFES-20 的 1,240 张外部参照图（Pacheco 等，2020）。\n\n控制器保存病例的参照编号、历次概率、工具输出和审计记录。每次取得新证据后，它重新计算分数并决定下一步。分数离开区间即停止补查，两次补查后仍在区间内则交给医生。多步决策、工具调用、状态保存和依据反馈调整行动构成复核智能体的工作流程。自动报告保存在 `v1`，医生签核写入关联的 `v2`。人工结论单独保存，自动评估只读取模型结果。\n\n### 2.4 独立的文字审计与单图实验\n\n20 例文字审计检验知识卡和文字评阅能否通过来源、相似度和意见一致性检查。2 例采用 2% 的文字分，14 例意见中性，另有 4 例因相似度偏低、线索冲突或缺少确认而未采用。规则要求文字分保持原分类和补查路径。\n\n另取 60 例做单图实验，每个肤色组各有 10 例良性和 10 例恶性。LLM 读取一张目标图和两张知识卡，交换良恶性选项后再答一次。系统将两次回答映射到同一方向，平均对数几率后得到图文分 V。该实验沿用独立保存的 B、Q、组偏移和分类阈值。V 未单独标定，结果见[单图权重分析](results/visual_ablation/joint/joint_report.md)。651 例闭环统计只使用视觉与近邻分。\n\n## 3. 评估与基线对照\n\n### 3.1 同样的复核名额能覆盖多少漏诊\n\n表 A1 比较 651 例初评。SkinGuard 判对 491 例（75.4%），比 ResNet50 多 6 例，比 ViT 少 5 例。与 ViT 相比，系统少漏诊 8 例，多误报 13 例。按各折样本量加权的 AUROC 分别为 SkinGuard 0.7437、ResNet50 0.7195 和 ViT 0.7350。把全部折外预测合并后，SkinGuard 的 AUROC 为 0.7400。\n\n![同队列初评与固定名额复核](figures/fig2_baseline_comparison.png)\n\n*图 2　左、中两栏比较全队列初评。右栏比较同一批初筛阴性病例中的复核排序。*\n\n固定名额实验使用同一批 497 例初筛阴性病例，其中 88 例实际为恶性。各折合计提供 98 个复核名额。SkinGuard 的名单覆盖 33 例漏诊（37.5%），ResNet50 覆盖 27 例（30.7%），ViT 覆盖 28 例（31.8%）。这里统计的是进入名单的病例，实际交给医生的病例数由补查流程另行统计。\n\n### 3.2 补查前后比较同一批病例\n\n651 例中，535 例直接结案，116 例进入补查。补查后有 74 例离开灰区，占补查病例的 63.8%。**在这 74 例中，初评判对 41 例，补查后判对 56 例，准确率从 55.4% 升至 75.7%。** 系统纠正了 25 例，也把 10 例原本正确的判断改错，净增 15 例。\n\n另外 42 例交给医生，其中 23 例实际为恶性。系统自动结案 609 例，判对 481 例（79.0%）。这项准确率只覆盖自动结案病例。首折审计在 20 个注入缺陷上均检出问题，20 个正常对照中没有误报。\n\n![闭环病例流向](figures/fig3_closed_loop_flow.png)\n\n*图 3　补查和交接的病例流向。补查前后准确率使用相同的 74 例。*\n\n### 3.3 肤色调权对哪些病例有帮助\n\n在全队列初评中，系统对浅、中、深肤色组的敏感度依次为 57.8%、45.2% 和 45.8%。深肤色组的 48 例恶性病例中，系统检出 22 例，ViT 检出 19 例，ResNet50 检出 24 例。\n\n为单独考察肤色调权，我们去掉近邻分，对[视觉模型做五折消融](results/visual_ablation/visual_base/report.md)。各折按 F 集折外对数损失选权，统一使用 Platt 标定，分别开关 FairCal 并在 D 集重新确定阈值。开启 FairCal 时，等权融合和 45%–55% 动态融合均判对 505 例。动态融合在深肤色组多检出 2 例，在浅肤色组少检出 2 例，中间组不变。三组敏感度极差从 16.3 缩至 9.0 个百分点，最低组敏感度从 43.8% 升至 46.6%。这项比较反映了相同总判对数下的组间差异。\n\n## 4. 失败案例与局限\n\n图 4 中，DDI_315 初评为 8.8%，直接结案。DDI_140 的分数从 59.6% 经 39.4% 降至 28.6%，纠正了初评误报。DDI_479 三轮分别为 43.0%、38.9% 和 49.5%，系统交给医生。演示中由模拟医生核对病理结果并记录良性结论。\n\n![代表病例轨迹](figures/fig4_case_trajectories.png)\n\n*图 4　三例病灶在初评、补查和交接中的概率轨迹。*\n\n直接结案的 535 例中有 82 例恶性病灶被判为良性。灰区规则容易遗漏分数很低的恶性病灶。补查后退出的 74 例只占全队列的一部分，其结果不能外推到所有病例。评估采用图像级五折划分，医生签核为模拟操作。实际门诊中的复核时间和医生纠错效果还需要单独测量。\n\n## 5. 结论与改进方向\n\nSkinGuard 在固定复核名额下比两个单模型多覆盖 5 至 6 例漏诊。补查改善了离开灰区病例的判断，但初评准确率仍低于 ViT。下一步应重点检查灰区之外的漏诊，比较在相同复核名额下，哪些证据能帮助医生优先看到这些病例。\n\n"
report=body+tail
put('report.md',report)
s=report.split('## 附录')[0]
vis=re.sub(r'!?\[([^\]]+)\]\([^)]*\)',r'\1',s)
print('words',len(re.findall(r'[\u3400-\u9fff]|[A-Za-z]+(?:[-/][A-Za-z]+)*|\d+(?:\.\d+)?',vis)),'nonspace chars',len(''.join(vis.split())),'raw chars',len(s))
for link in re.findall(r'\]\(([^)]+)\)',report):
 if not link.startswith('http'):assert (w/link).is_file(),link
p='README.md'
text=get(p).replace('116 例低置信样本中 74 例收敛退出，准确率由 **`56.9%` 升至 `75.7%`（`+18.8%`）**','116 例中有 74 例补查后退出灰区。这 74 例的准确率从 **55.4%（41/74）升至 75.7%（56/74），提高 20.3 个百分点**').replace('整体 AUROC','按各折样本量加权的 AUROC')
text+='\n## 结果与绘图入口\n\n[正式报告](report.md)及 `figures/` 下的四张图对应 651 例闭环评估。[视觉消融与单图分析](results/visual_ablation/README.md)分别使用 651 例和 60 例，结果与脚本按实验分目录存放。运行 `python src/film6/plot_report_figures.py` 可用随附汇总表重绘正文图。\n'
put(p,text)
for path in ['results/visual_ablation/README.md','results/visual_ablation/joint/joint_report.md']:
 t=get(path).replace('旧 M2 底座','独立封存的视觉和近邻模型').replace('旧 M2 基座','独立封存的视觉和近邻模型')
 if 'joint_report' in path:
  t+='\n开启 FairCal 时，候选配比判对 41/60，漏诊 14 例、误报 5 例。在完整网格中，漏诊最少的组合漏诊 9 例、误报 13 例。判对最多的组合判对 43 例、漏诊 12 例、误报 5 例。上表另外要求最差组漏诊数不增加，因此表中范围与完整网格不同。60 例的标签只用于描述这些取舍。\n'
 put(path,t)
p='src/film6/plot_report_figures.py'
s=get(p)
s=s[:s.index('SCAN_DIR =')]+'FIG_DIR = ROOT / "figures"\n\n'+s[s.index('# Publication palette'):]
s=s[:s.index('def load_data()')]+s[s.index('def rect_box'):]
s=s[:s.index('def make_fig2(')]+s[s.index('def make_fig4('):]
s=s.replace('动态微调双模型','双模型动态调权').replace('形态资料与受控文字','文字评阅（独立审计）').replace('形态卡片检索 · 核验 2% 微调','20 例回执 · 2 例采用').replace('    summary, groups, audit, stats = load_data()','    import runpy').replace('    make_fig2(summary, groups, stats)\n    make_fig3(summary, groups, audit)','    runpy.run_path(str(ROOT / "results/visual_ablation/figures/plot_main.py"))')
put(p,s)
p='results/visual_ablation/figures/plot_main.py'
put(p,get(p).replace('dpi=220','dpi=300'))
runpy.run_path(str(w/'src/film6/plot_report_figures.py'),run_name='__main__')
from PIL import Image
for f in (w/'figures').glob('fig*.png'):
 shutil.copyfile(f,local/'figures'/f.name)
 im=Image.open(f);print(f.name,im.size,im.info.get('dpi'));im.thumbnail((820,390));im.save(Path('SkinGuard_ablation/visuals')/('check_'+f.name))


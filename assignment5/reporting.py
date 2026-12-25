"""从存档结果重建表图和中文报告，不手填实验数值。"""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from data import CLASSES, load_arrays
from utils import metrics, pyplot, save_json


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def review_signature(root):
    """只把逐图文字与讨论绑定到它们实际引用的训练结果和归因网格。"""
    figures = root/'figures'
    results = read_json(figures/'results.json')
    digest = hashlib.sha256()
    for group in ('runs','ablations'):
        for name,r in sorted(results[group].items()):
            digest.update(json.dumps([name,r['acc'],r['macro_f1'],r['confusion']]).encode())
    for p in sorted(figures.glob('attribution_*/*.npy')):
        digest.update(p.relative_to(figures).as_posix().encode())
        digest.update(p.read_bytes())
    return digest.hexdigest()


def review_matches(root):
    path=root/'review_signature.txt'
    return path.is_file() and path.read_text().strip()==review_signature(root)


def exploration(data, output):
    arrays = load_arrays(data)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    plt = pyplot()
    fig, axes = plt.subplots(7, 3, figsize=(6, 12))
    for c in range(7):
        for ax, index in zip(axes[c], np.flatnonzero(arrays['train_y'] == c)[:3]):
            ax.imshow(arrays['train_x'][index]); ax.axis('off'); ax.set_title(f'{CLASSES[c]} #{index}', fontsize=9)
    fig.tight_layout(); fig.savefig(output/'samples.png', dpi=130); plt.close(fig)
    fig, ax = plt.subplots()
    counts = {s: np.bincount(arrays[s+'_y'], minlength=7).tolist() for s in ['train','val','test']}
    for i, (split, values) in enumerate(counts.items()):
        ax.bar(np.arange(7)+(i-1)*.25, values, .25, label=split)
    ax.set_xticks(range(7), CLASSES); ax.legend(); ax.set_ylabel('Count')
    fig.tight_layout(); fig.savefig(output/'class_distribution.png', dpi=150); plt.close(fig)
    save_json(output/'data_summary.json', counts)


def generate(output, reference):
    output = Path(output); figures = output/'figures'
    results = {f'{m}_s{s}': read_json(output/'runs'/f'{m}_s{s}'/'result.json')
               for m in ['mlp','cnn','vit'] for s in range(3)}
    ablations = read_json(figures/'ablations.json')
    inference = {key: read_json(output/'preds'/f'{key}.metrics.json') for key in results}
    refs = read_json(reference)
    fields = ['acc','bacc','macro_f1','auc_ovr','auc_mel','ece']
    aggregates = {}
    for model in ['mlp','cnn','vit']:
        aggregates[model] = {f: {'mean': float(np.mean([results[f'{model}_s{s}'][f] for s in range(3)])),
                                 'std': float(np.std([results[f'{model}_s{s}'][f] for s in range(3)], ddof=0))}
                             for f in fields + ['per_class_recall'] if f != 'per_class_recall'}
        recalls = np.array([results[f'{model}_s{s}']['per_class_recall'] for s in range(3)])
        aggregates[model]['per_class_recall'] = {'mean': recalls.mean(0).tolist(), 'std': recalls.std(0).tolist()}
    checks = []
    for key, r in results.items():
        model, seed = key.split('_s')
        ref = refs[model]['seeds'][seed]
        checks.append({'run': key, 'acc_delta': r['acc']-ref['acc'], 'macro_f1_delta': r['macro_f1']-ref['macro_f1'],
                       'pass': abs(r['acc']-ref['acc']) <= .015 and abs(r['macro_f1']-ref['macro_f1']) <= .015})
    save_json(figures/'results.json', {'runs': results, 'aggregate': aggregates, 'reference_checks': checks,
                                      'inference': inference, 'ablations': ablations})
    plt = pyplot()
    fig, axes = plt.subplots(1,3,figsize=(13,4))
    for ax, model in zip(axes, ['mlp','cnn','vit']):
        for seed in range(3):
            with (output/'runs'/f'{model}_s{seed}'/'log.csv').open(encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            ax.plot([int(r['epoch']) for r in rows], [float(r['val_macro_f1']) for r in rows], label=f'seed {seed}')
        ax.set(title=model, xlabel='Epoch', ylabel='Validation macro-F1'); ax.legend()
    fig.tight_layout(); fig.savefig(figures/'training_curves.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1,3,figsize=(14,4))
    for ax, model in zip(axes, ['mlp','cnn','vit']):
        cm = np.array(results[f'{model}_s0']['confusion'])
        ax.imshow(cm, cmap='Blues'); ax.set(title=f'{model} seed 0', xlabel='Predicted', ylabel='True')
        ax.set_xticks(range(7), CLASSES, rotation=60); ax.set_yticks(range(7), CLASSES)
        for i in range(7):
            for j in range(7):
                ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=7,color='white' if cm[i,j] > cm.max()/2 else 'black')
    fig.tight_layout(); fig.savefig(figures/'confusion.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots()
    for model in ['mlp','cnn','vit']:
        recall = aggregates[model]['per_class_recall']
        ax.errorbar(range(7), recall['mean'], yerr=recall['std'], marker='o', label=model)
    ax.set_xticks(range(7), CLASSES); ax.set_ylabel('Recall'); ax.legend()
    fig.tight_layout(); fig.savefig(figures/'recall.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots()
    for model in ['mlp','cnn','vit']:
        values = [ablations[f'{model}_n{n}']['macro_f1'] for n in [10,25,50]] + [results[f'{model}_s0']['macro_f1']]
        ax.plot([10,25,50,100], values, 'o-', label=model)
    ax.set(xlabel='Training data (%)', ylabel='Test macro-F1 (seed 0)'); ax.legend()
    fig.tight_layout(); fig.savefig(figures/'data_curve.png', dpi=150); plt.close(fig)
    baseline_y = load_arrays(reference.parent/'dermamnist_28.npz')['test_y']
    majority = np.zeros((len(baseline_y),7)); majority[:,5] = 1
    baseline = metrics(majority, baseline_y)
    def table(headers, rows):
        return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                         ['| '+' | '.join(map(str,row))+' |' for row in rows])
    def mean_std(model, field):
        a=aggregates[model][field]; return f'{a["mean"]:.4f} ± {a["std"]:.4f}'
    lines = ['# 作业五：皮肤镜七分类与归因实验', '', '## 设计与复现',
             '运行：`.venv/Scripts/python.exe main.py --stage all`；仅推理：`--stage infer`。',
             '固定官方划分与训练集归一化；三模型随机初始化，AdamW、40 轮、三轮预热与逐步余弦调度、批大小 128、标签平滑 0.1、四个 worker。种子为 0/1/2，标准差采用总体标准差。',
             '检查点按验证集 macro-F1 选择；温度仅在验证集拟合。固定 Python、NumPy、PyTorch 种子并设 cudnn.deterministic=True。学习率 0.001，权重衰减 0.05。训练依次随机裁剪缩放至 28（面积比例 0.7–1）、水平和垂直翻转、颜色扰动（0.1/0.1/0.1/0.02），验证和测试只转张量并标准化。MLP 两层 256 接 BN、ReLU。CNN 三段双卷积 48/96/192，前两段池化，末段全局平均。ViT 用 4×4 块、128 维、四层四头、可学习位置编码及 CLS 分类。三个网络均对齐课程参考结构，未做额外学习率搜索。',
             '![类别分布](figures/class_distribution.png)', '![每类三例](figures/samples.png)',
             '28×28 丢失细微纹理，不能把该分辨率下的结构排序外推到高分辨率诊断。',
             '## 主实验', table(['模型']+fields, [[m]+[mean_std(m,f) for f in fields] for m in aggregates]),
             '多数类基线：'+', '.join(f'{f}={baseline[f]:.4f}' for f in ['acc','bacc','macro_f1']),
             '![训练曲线](figures/training_curves.png)', '![混淆矩阵](figures/confusion.png)', '![逐类召回](figures/recall.png)',
             table(['模型','参数量','平均单轮秒','平均总秒','采样峰值进程树内存 MB','峰值显存 MB'],
                   [[m,results[f'{m}_s0']['params'],
                     f'{np.mean([results[f"{m}_s{s}"]["mean_epoch_seconds"] for s in range(3)]):.2f}',
                     f'{np.mean([results[f"{m}_s{s}"]["seconds"] for s in range(3)]):.2f}',
                     f'{max(results[f"{m}_s{s}"]["peak_memory_bytes_sampled"] for s in range(3))/2**20:.1f}',
                     f'{max((results[f"{m}_s{s}"]["peak_cuda_bytes"] or 0) for s in range(3))/2**20:.1f}'] for m in aggregates]),
             '总耗时包含最终评估；进程树内存按训练步采样，非操作系统精确峰值。具体环境见各运行 manifest。',
             '## 参考复现核对']
    for model in aggregates:
        lines += ['### '+model, table(['种子','accuracy：本次／参考／差值','macro-F1：本次／参考／差值','通过'],
          [[s, f'{results[f"{model}_s{s}"]["acc"]:.4f} / {refs[model]["seeds"][str(s)]["acc"]:.4f} / {checks[list(results).index(f"{model}_s{s}")]["acc_delta"]:+.4f}',
            f'{results[f"{model}_s{s}"]["macro_f1"]:.4f} / {refs[model]["seeds"][str(s)]["macro_f1"]:.4f} / {checks[list(results).index(f"{model}_s{s}")]["macro_f1_delta"]:+.4f}',
            checks[list(results).index(f'{model}_s{s}')]['pass']] for s in range(3)])]
    lines += ['参考核对状态：'+('全部通过。' if all(c['pass'] for c in checks) else '存在超差，按第 2.5 节判定尚未全部复现。'),
              '## 推理、校准与弃权', '![可靠性图](figures/reliability.png)', '![风险覆盖率](figures/risk_coverage.png)',
              table(['运行','T','ECE 前／后','mel AUC','mel 敏感度／特异度（阈值0.5）','80%覆盖风险','错误率<10%最大覆盖','图/秒'],
                    [[key, f'{r["temperature"]:.3f}', f'{r["ece"]:.4f} / {r["calibrated"]["ece"]:.4f}',
                      f'{r["auc_mel"]:.4f}',f'{r["mel_sensitivity"]:.4f} / {r["mel_specificity"]:.4f}',
                      f'{r["risk_curve"]["risk_at_80"]:.4f}',f'{r["risk_curve"]["max_coverage_risk_10"]:.4f}',f'{r["images_per_second"]:.1f}'] for key,r in inference.items()]),
              '## 归因', '统一采用逐图 min-max；透明度 0.4。每图强度只代表该图内部相对大小。原始图为 7×7，一格对应 4×4 输入像素。Grad-CAM 目标为预测类别 logit，rollout 为类别无关信息流。']
    for model in aggregates:
        vals=[inference[f'{model}_s{s}'] for s in range(3)]
        before=np.array([v['ece'] for v in vals]);after=np.array([v['calibrated']['ece'] for v in vals])
        r=vals[0];bins=r['reliability'];n=sum(b['count'] for b in bins)
        mean_conf=sum(b['confidence']*b['count'] for b in bins)/n
        mean_acc=sum(b['accuracy']*b['count'] for b in bins)/n
        lines.insert(lines.index('## 归因'),
                     f'{model}：校准 ECE 三种子 {before.mean():.4f} ± {before.std():.4f} → {after.mean():.4f} ± {after.std():.4f}；'
                     f'种子0平均置信度 {mean_conf:.4f}、准确率 {mean_acc:.4f}，整体表现为'+
                     ('过度自信。' if mean_conf>mean_acc else '自信不足。')+'这不代表每个置信度分箱均相同。')
    def summary(xs):
        return f'{np.mean(xs):.4f} ± {np.std(xs):.4f}'
    rows=[]
    for m in aggregates:
        vals=[inference[f'{m}_s{i}'] for i in range(3)]
        rows.append([m,vals[0].get('device', '未记录')]+[summary([r[k] for r in vals]) for k in
                     ('mel_sensitivity','mel_specificity','images_per_second')]+
                    [summary([r['risk_curve'][k] for r in vals]) for k in ('risk_at_80','max_coverage_risk_10')])
    lines.insert(lines.index('## 归因'),table(['模型','设备','敏感度','特异度','图/秒','80%风险','错误率<10%最大覆盖'],rows))
    lines.insert(lines.index('## 主实验')+1,table(['召回率',*CLASSES],[
        [m]+[f'{x:.4f} ± {y:.4f}' for x,y in zip(v['per_class_recall']['mean'],v['per_class_recall']['std'])]
        for m,v in aggregates.items()]))
    notes_path = output/'attribution_notes.json'
    reviewed = review_matches(output)
    notes = read_json(notes_path) if reviewed and notes_path.exists() else {}
    for model in ['cnn','vit']:
        folder=figures/f'attribution_{model}'
        for record in read_json(folder/'cases.json')['cases']:
            key=f'{model}_{record["index"]}'
            lines += [f'### {model} 测试样本 {record["index"]}',
                      f'真实 {CLASSES[record["truth"]]}，预测 {CLASSES[record["pred"]]}，置信度 {record["confidence"]:.4f}，分组 {record["group"]}。',
                      f'![{key}](figures/attribution_{model}/{record["figure"]})',
                      notes.get(key, '待逐图人工核查；不以自动生成的热图替代病灶定位判断。'),
                      '计算自检：`'+json.dumps(record['checks'])+'`。']
    lines += ['![同图网格对比](figures/paired_grids.png)',
              'CNN 零输入检查：`'+json.dumps(read_json(figures/'attribution_cnn/zero_input_checks.json'),ensure_ascii=False)+'`。',
              '## 消融', '![数据量曲线](figures/data_curve.png)',
              table(['实验','accuracy','macro-F1','相对全量同模型种子0的F1变化'],
                    [[key,f'{r["acc"]:.4f}',f'{r["macro_f1"]:.4f}',f'{r["macro_f1"]-results[r["model"]+"_s0"]["macro_f1"]:+.4f}'] for key,r in ablations.items()]),
              '无位置编码 rollout 见 `figures/attribution_no_position/`。以上消融仅种子0，不据此推断统计显著性。',
              '## 数据质量与结论边界',
              '多数类占比高使 accuracy 易被多数类主导；须同时比较 macro-F1 与小类召回。患者标识未随数据发布，无法排除患者跨划分，测试性能可能偏乐观。标尺、墨迹、色偏可能形成捷径，掩码探针仅提供间接证据，不能证明具体泄漏来源。',
              '## 实验记录与讨论', '四道讨论及三条核查记录见 [analysis.md](analysis.md)。',
              '## AI 使用声明与引用',
              '使用 Codex 辅助逐图判读（未经人工标注验证）、协议对照、规划、编写代码、检查协议及生成报告。AI 初版把恰好 10% 的错误率计入可接受覆盖范围。复核讲义并构建十例一错的边界测试后，改用严格小于 10%，再运行九组推理。另发现课程参考实现的 per_class_recall 实际调用逐类 F1，本实现用混淆矩阵行归一化计算召回率，并以手工案例验证。AI 输出通过结构、指标、梯度及推理测试核查；参考数值是否对齐以核对表为准。',
              '工程优化参阅 [PyTorch 复现说明](https://docs.pytorch.org/docs/2.9/notes/randomness.html) 与 [性能指南](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)。结构与协议参考课程随附 baselines.py 和作业讲义；数据来源 HAM10000（Tschandl 等，2018，doi:10.1038/sdata.2018.161）、MedMNIST v2（Yang 等，2023，doi:10.1038/s41597-022-01721-8）。Rollout 按讲义所引 Abnar 与 Zuidema（2020）定义实现。']
    evidence=output/'figures/comparison.json'
    if evidence.exists() and (output/'reproduction.md').exists():
        matched=read_json(evidence)
        index=lines.index('## 推理、校准与弃权')
        lines[index:index]=[
            f"独立运行未修改的课程脚本，{matched['local_matches']}/9 组与本实现一致。"
            f"训练损失和验证宏平均 F1 在打印精度下同时匹配 {matched['identical_printed_epochs']}/360 轮。"
            "发布表、原脚本与自写实现的三方比较见[复现核查](reproduction.md)。",
            '![逐种子差值与容差](figures/reference_deltas.png)']
    review=output/'review.md'
    if reviewed and review.exists():
        lines.insert(lines.index('## AI 使用声明与引用'),review.read_text(encoding='utf-8-sig').strip())
    (output/'report.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    cnn, vit, mlp = [aggregates[m]['macro_f1']['mean'] for m in ['cnn','vit','mlp']]
    a = ['# 讨论与核查记录', '## 1. 结构值多少？',
         f'观察：CNN、ViT、MLP 的三种子 macro-F1 分别为 {cnn:.4f}、{vit:.4f}、{mlp:.4f}；CNN−MLP={cnn-mlp:+.4f}，CNN−ViT={cnn-vit:+.4f}。',
         f'加宽 MLP 的 F1={ablations["mlp_wide"]["macro_f1"]:.4f}；容量对照的变化为 {ablations["mlp_wide"]["macro_f1"]-results["mlp_s0"]["macro_f1"]:+.4f}。数据量曲线见报告，不将单种子的交叉当作稳定排序。',
         '推断：局部先验的价值需结合种子波动与加宽对照判断；相同参数量不能保证相同计算量。后续实验：固定每模型相同墙钟训练预算，三种子比较验证集选出的测试分数；若排序变化，则当前结论依赖预算定义。',
         '## 2. 热图能说明什么？',
         f'观察：仅边框 CNN accuracy={ablations["cnn_border"]["acc"]:.4f}，仅中心={ablations["cnn_center"]["acc"]:.4f}，完整={results["cnn_s0"]["acc"]:.4f}；多数类基线={baseline["acc"]:.4f}。',
         f'无位置编码 ViT F1={ablations["vit_no_position"]["macro_f1"]:.4f}，相对完整变化={ablations["vit_no_position"]["macro_f1"]-results["vit_s0"]["macro_f1"]:+.4f}。',
         '推断：边框也可能保留病灶，遮挡还改变输入分布，探针不能单独证明背景泄漏。Rollout 的网格对应输入 patch，缺少位置编码也不必然成为随机噪声。后续实验：对独立标注病灶掩码进行高热区与随机等面积遮挡，比较目标 logit 下降；若高热区遮挡下降不更大，热图的预测相关性证据不足。逐图定位判断见报告，未审阅的图不得计入支持数量。',
         '## 3. 能进社区医院做初筛吗？']
    for m in ['mlp','cnn','vit']:
        r=inference[m+'_s0']; cm=np.array(r['confusion']); errors={CLASSES[j]:int(cm[4,j]) for j in range(7) if j!=4}
        a += [f'{m} 种子0：mel 漏检去向={errors}；80% 覆盖风险={r["risk_curve"]["risk_at_80"]:.4f}，ECE={r["ece"]:.4f}→{r["calibrated"]["ece"]:.4f}。']
    a += ['推断：本实验不支持直接临床部署；七分类总体弃权风险不是 mel 漏诊率，校准也不会补回缺失的诊断信息。转诊成本应同时包含漏诊代价、误转诊代价和转诊量。后续实验：在独立患者级外部队列上预先确定 mel 敏感度目标和转诊预算，再评估成本曲线。',
          '## 4. 会改哪里？',
          '最脆弱的是将低分辨率、可能患者交叉的数据集表现外推到真实人群。若仅允许一次额外训练，优先获得患者级划分后用同协议重训 CNN；预期性能下降。若不下降，先检查患者 ID 分组和划分交集，再考虑原假设不成立，不能依赖测试集重新选模型。',
          '## 至少三条实验核查记录',
          f'1. 复现容差：{sum(c["pass"] for c in checks)}/9 组通过；复核时固定环境独立执行原版脚本，按未舍入差值逐种子判定。',
          '2. 逐类召回字段错误：课程源码使用 F1；以非对称混淆矩阵手工算例区分 F1 与召回，测试已覆盖。',
          '3. 推理契约：逐运行检查重复 CSV、批大小差异，数值见 preds/*.metrics.json 的 contract；若超差，核查 eval、后端与矩阵运算差异。',
          '讨论依据为本次存档和 Codex 图像判读。']
    if reviewed and review.exists():
        a.append(review.read_text(encoding='utf-8-sig').strip())
    (output/'analysis.md').write_text('\n\n'.join(a)+'\n', encoding='utf-8')
    return checks

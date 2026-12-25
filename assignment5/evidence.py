"""复核两份独立实验和课程发布表，构建可读的差异表与图。"""
from pathlib import Path
import sys
import numpy as np
from compare_runs import compare, read, ROOT, COURSE
from utils import pyplot


def build(root):
    base=root/'figures'
    check=compare(root)
    rows=check['runs']
    table=read(COURSE/'baseline_scores.json')
    sensitivity=read(base/'sensitivity.json')
    loaders=read(base/'loader_check.json')
    threads=read(base/'thread_study.json') if (base/'thread_study.json').exists() else {}
    cols=['acc','macro_f1']
    keys=list(rows)
    report=['# 第 2.5 节复现核查','',
            f'课程原脚本与自写实现有 **{check["local_matches"]}/9** 组在本机一致。'
            f'按课程发布表逐种子验收，自写实现有 **{check["publication_matches"]}/9** 组双项通过。'
            '下表的差值均为自写实现减发布值，按未舍入结果和绝对容差 0.015 判定。','',
            '## 1. 同一台机器上的两次独立训练','',
            '每一行都单独启动课程 baselines.py 子进程，用课程自己的数据加载器、模型、优化器、调度器和验证集选模。'
            '两边都用 CPU 四个计算线程、四个数据加载进程、默认 NCHW 布局；自写版复用进程，并限定训练进程可以使用的性能核。'
            '原脚本的运行时间仅供诊断。点击行名可核对独立输出与每轮打印值。','',
            '|模型与种子|发布准确率|原脚本准确率|自写准确率|差值|发布 F1|原脚本 F1|自写 F1|差值|双项通过|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|']
    for k,r in rows.items():
        model,seed=k.split('_s')
        scores=table[model]['seeds'][seed]
        orig=read(base/'reference'/f'{k}.json')['result']
        ours=read(root/'runs'/k/'result.json')
        text=[f'[{k}](figures/reference/{k}.json)']
        for f in cols:
            text.extend([f'{scores[f]:.4f}',f'{orig[f]:.7f}',f'{ours[f]:.7f}',f'{r["published_delta"][f]:+.7f}'])
        text.append('是' if r['passed'] else '否')
        report.append('|'+'|'.join(text)+'|')
    maxdiff={f:max(abs(r['delta_cli'][f]) for r in rows.values()) for f in rows[keys[0]]['delta_cli']}
    report+=['','![逐种子核对](figures/reference_deltas.png)','',
             '阴影表示允许的差值区间。精确比较的字段取自原脚本 JSON，逐轮比对只到课程脚本实际打印的四位小数。'
             '不把这些结果解释为九个检查点的每个权重都已逐位核验，课程命令行不导出权重。','',
             f'训练损失和验证宏平均 F1 同时匹配的轮数为 {check["identical_printed_epochs"]}/360。'
             f'完全相同的测试混淆矩阵有 {sum(r["confusion_identical"] for r in rows.values())}/9 个。'
             '以下是自写版与课程原脚本各项指标的最大绝对差。','',
             '|指标|最大绝对差|','|---|---:|',*[f'|{k}|{v:.3g}|' for k,v in maxdiff.items()],'',
             '课程脚本的 per_class_recall 实际调用逐类 F1，未拿该字段冒充召回率。正式报告按混淆矩阵逐行计算召回率。','',
             '## 2. 定位实现差异','',
             f'固定 MLP 种子 2，逐轮比较训练、验证和末次测试的图像与标签摘要，以及每轮验证后的随机状态。'
             f'三轮对照结果为{"完全相同" if loaders["identical"] else "有差异"}。'
             f'对齐余弦调度乘除顺序前后，完整训练的最大学习率差为 {sensitivity["schedule_max_delta"]:.3g}，'
             f'转为单精度后有 {sensitivity["schedule_changed_fp32"]} 个不同值。','',
             '固定种子 0，分别取每个模型的首批训练数据，重新初始化相同权重，执行一次前向、反向与 AdamW 更新。'
             '下表列出相对四线程课程模型的最大绝对差。首个变化层指已记录输出的层，不能据此断定底层算子中首先发生舍入的位置。','',
             '|模型|条件|首个不同输出|分类分数|梯度|更新后权重|','|---|---|---|---:|---:|---:|']
    for model,conditions in sensitivity['models'].items():
        for condition,r in conditions.items():
            label={'own_4':'自写四线程','reference_4_channels_last':'原版四线程改通道末置'}.get(condition,condition.replace('reference_','原版线程数 '))
            report.append(f'|{model}|{label}|{r["first_changed_output"] or "无"}|{r["max_logit"]:.3g}|{r["grad"]:.3g}|{r["weights"]:.3g}|')
    plt=pyplot()
    fig,ax=plt.subplots(figsize=(9.6,4.7))
    x=np.arange(len(keys))
    ax.axhspan(-.015,.015,color='#e2f2ea')
    for sign in (-1,1):
        ax.axhline(sign*.015,color='#417363',lw=1,ls='--')
    ax.axhline(0,color='#617380',lw=.8)
    for f,offset,color,label in [('acc',-.12,'#19689a','Accuracy'),('macro_f1',.12,'#b54329','Macro-F1')]:
        values=[r['published_delta'][f] for r in rows.values()]
        ax.vlines(x+offset,0,values,color=color,lw=2)
        ax.scatter(x+offset,values,color=color,label=label,s=40,zorder=4)
        for idx,v in enumerate(values):
            if abs(v)>.015:
                ax.text(idx+offset,v+(.0015 if v>0 else -.003),f'{v:+.4f}',ha='center',fontsize=8,color=color)
    ax.set(xticks=x,xticklabels=keys,ylim=(-.03,.033),ylabel='Measured minus published')
    ax.legend(loc='lower center',ncol=2,frameon=False)
    ax.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(base/'reference_deltas.png',dpi=160)
    plt.close(fig)
    if set(threads)==set(rows):
        report+=['','## 3. 只改计算线程的完整训练','',
                 '四线程结果在对照开始前已经固定。另跑九组八线程实验，除线程设定外逐项检查配置、软件包、训练源码、数据和可用处理器集合。'
                 '两边均用验证集选轮。八线程结果只用于解释差异，不与四线程拼接，也不用于选择正式配置。','',
                 '|运行|首次损失差异轮|首次验证 F1 差异轮|最佳轮 4 / 8|四线程 F1|八线程 F1|八减四|',
                 '|---|---:|---:|---:|---:|---:|---:|']
        for k in keys:
            r=threads[k]
            a,b=r['macro_f1']
            report.append(f'|{k}|{r["first_loss_change"] or "无"}|{r["first_val_f1_change"] or "无"}|'
                          f'{r["best_epochs"][0]} / {r["best_epochs"][1]}|{a:.6f}|{b:.6f}|{b-a:+.6f}|')
        report+=['',f'九组中有 {sum(abs(r["delta"])>.015 for r in threads.values())} 组的线程间 F1 差距超过 0.015，'
                 f'最大绝对变化为 {max(abs(r["delta"]) for r in threads.values()):.6f}。'
                 '这是线程数在本机造成的实测变化量，不能用它倒推出教师机器的线程数。','',
                 '[逐轮验证曲线数值](figures/thread_study.json)']
    failed = [k for k,r in rows.items() if not r['passed']]
    report+=['','## 4. 可以确认的范围','',
             '同样的初始权重与输入，在不同的并行计算或内存布局下会出现不同的浮点计算结果。首批差异可经后续优化累积，验证集最佳轮也可能改变。'
             + (f'本机两份独立实现的主指标相同。超出发布容差的 {len(failed)} 行在原版脚本上也超差，不能把这些偏差归咎于自写加载器或改动 CNN 宽度。'
                if check['local_matches']==9 else '存在本地实现差异，详见逐轮比较。'),'',
             '发布包没有提供出表运行的完整机器配置、底层数学库构建、并行线程设置、逐轮日志与检查点。'
             '仅凭四位小数的最终分数，无法唯一还原出表条件，也无法证明某个硬件因素单独造成了发布值偏差。'
             '若获得原环境，应先比较第一批图像和权重，再比第一步梯度、逐轮验证值及最终检查点。'
             '在此之前保留原始判定，不放宽容差、不从测试集反选训练设置。','',
             '[数据序列](figures/loader_check.json) · [首步对照](figures/sensitivity.json) · [完整比较](figures/comparison.json) · [项目复现说明](README.md)']
    (root/'reproduction.md').write_text('\n'.join(report)+'\n',encoding='utf8')
    return check


if __name__=='__main__':
    build(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)

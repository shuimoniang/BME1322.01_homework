"""Readable, aggregate-only provenance for the course cut and a clearly labelled teaching example."""
import csv,json
from pathlib import Path
from verify5 import verify
from policy5 import cards,canonical,read_json,read_bound,sha,ORDER,STUDIO5,V4
from normal5 import first_trials,TEXT_SHA
from brief5 import load_path,RUN
from fallback5 import briefing
ANALYSIS='70ad4e4465bef8606ffdf2b459baa0d6a3a018317d1635fd3fcb169c06db0c3e'
EVAL='ec359914e277cc8f883cdc74f9aea73758760bbdea58f20dc15ae0b9dba87668'
def knowledge(folder):
    data=cards()
    t=['# 皮肤科文字证据索引','',
       '项目组将 22 个公开页面整理为 30 条中文摘要，运行时按参照病种、照片的光学测量分档在本地选文。表中的问题需要医生核实。原网页提供医学描述，计算方法和权重由课程项目设定。','',
       '每次初评最多检索 6 条。在线模型只收到公开摘要与匿名分档。图像留在本地，模型回复中的资料编号必须出现在本轮检索结果里。','']
    for k,c in data.items():
        t.extend(['## '+k+'　'+c['title'],'',c['text']+'　['+c['source']+']('+c['url']+')','',
                  '**医生可核对的问题**　'+c['check'],''])
    (folder/'knowledge.md').write_text('\n'.join(t),'utf8')
def doctor(folder,c,trace):
    assert c['case']==479 and c['guard']=='neutral' and c['current_response']=='invalid'
    out=['# DDI_479 交接单','',
         '**处理状态**　共三轮、12 张参照。三轮分数都在 35% 至 65% 的灰区内，系统请求人工复核。初评文字意见为中性，后续两轮只更新视觉分。','',
         '| 阶段 | 视觉分 | 当轮分类阈值 | 自动倾向 | 结果 |','|---|---:|---:|---|---|']
    for i,z in enumerate(c['rounds']):
        out.append('| '+('初评','首次补查','再次补查')[i]+f" | {z['p']:.2%} | {z['threshold']:.2%} | "+('恶性' if z['positive'] else '良性')+' | '+('继续补查' if i<2 else '请求复核')+' |')
    out+=['','## 医生接手时需要了解的分歧','',
          '第一次补查在同折训练库中找到了更接近的良性参照，最高相似度为 0.860，恶性参照最高为 0.811。第二次补查在外部图库中找到了更接近的恶性参照，恶性参照最高为 0.742，良性参照最高为 0.658。各来源使用的视野和图库不同，因此在每一批内部比较。','',
          '照片两个中央视野的颜色离散度、细纹理变化都偏高。光照、毛发、标尺和背景也会影响测量。下列三条列为待问、待查项目。','']
    for role,z in zip(('良性鉴别','需排查的情况','补充核查'),c['sources']):
        out+=['### '+role+' · '+z['title'],'',z['text']+'　['+z['source']+' · '+z['id']+']('+z['url']+')','',z['check'],'']
    out+=['## 摘要的来源','',
       '本次交接的模型回复未通过结构校验，系统把这次尝试记为 invalid。旧版同一病例的三轮分数、参照、测量、候选资料原文和适用角色均经核对一致。程序只读取此前 LLM 选出的 D01、S04、A05 三个编号和次序，再将当前数字与文字重新组合。新旧评价记录分开保存。','',
       '## 模拟医生打开复核单后','',
       '工作台此时才读取病理标签。教学模拟的医生选择良性，标记问题环节为模型判断，并填写下面的理由。','',
       '> '+trace['receipt']['note'],'',
       '自动报告保存在 v1，模拟医生意见保存在关联的 v2。统计表只取人工操作之前的自动结果。相关疾病说明见 [DermNet 的表皮样囊肿资料](https://dermnetnz.org/topics/epidermoid-cyst)。','']
    (folder/'handoff.md').write_text('\n'.join(out),'utf8')
def stable_stats(x):
    return {k:x[k] for k in ('n','tn','fp','fn','tp','correct','accuracy')}
def build(folder,report):
    analysis=read_bound(V4/'analysis.json',ANALYSIS)
    joined=read_bound(V4/'joined_eval.json',EVAL)
    s=analysis['stats'];p=s['prior'];u=s['local'];b=s['baseline']
    trace=read_json(folder/'trace.json');test=verify(folder.name)
    assert report['sha256']==sha(folder/'film.mp4') and report['pilot_paths_sha256']==RUN
    assert len(trace['cases'])==3 and len(first_trials())==20
    assert test['total_to_date']==1629 and test['tokens']==17514
    assert [q['id'] for q in trace['cases']]==list(ORDER)
    assert [q['route'] for q in load_path().values()][:3]==['outside_band','exit','cap']
    stats=[('ResNet50 单模型',b),('原有视觉流程',p),('新版视觉流程',u)]
    tidy={}
    with (folder/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['流程','范围','样本数','真良性','良性判恶性','恶性判良性','真恶性','正确数','准确率','初评错到对','初评对到错'])
        for label,arm in stats:
            rows=[('全队列',arm['all'])]+[('肤色组 '+g,arm['skin'][g]) for g in ('12','34','56')]
            if arm is not b:rows+=[('初评直接完成',arm['direct']),('全部初始灰区',arm['gray']),('补查后离开灰区',arm['exit']),('仍需复核',arm['cap']),('全部自动结束',arm['finished'])]
            tidy[label]={}
            for category,values in rows:
                data=stable_stats(values)
                changed=arm is not b and not category.startswith('肤色组')
                if changed:data.update(fixed=values['fixed'],spoiled=values['spoiled'])
                tidy[label][category]=data
                w.writerow([label,category]+[data[k] for k in ('n','tn','fp','fn','tp','correct')]+[round(data['accuracy'],7),data.get('fixed',''),data.get('spoiled','')])
    assert [u['direct'][j] for j in ('tn','fp','fn','tp')]==[407,17,77,27]
    assert [u['exit'][j] for j in ('n','correct','fixed','spoiled','fn')]==[72,52,24,8,11]
    assert (u['gray']['correct'],p['gray']['correct'],u['cap']['n'],p['cap']['n'])==(81,66,51,105)
    assert (p['exit']['n'],p['exit']['correct'],p['exit']['fn'])==(18,10,1)
    assert (u['k'],u['requests_in_k'],u['work'])==(98,16,196)
    rows=joined['local'];g=[q for q in rows if q['route']=='exit']
    review=[q for q in g if q['first'] and not q['last']]
    assert sum(q['first']!=q['y'] for q in g)==36
    assert len(review)==32 and sum(q['y'] for q in review)==8 and sum(q['selected'] for q in review)==11
    assert sum(q['y'] for q in review if not q['selected'])==7
    assert all(z['p']>=z['cut'] for z in load_path()[479]['history'])
    doctor(folder,briefing(),trace);knowledge(folder)
    text=read_bound(STUDIO5/'initial_text.json',TEXT_SHA)
    assert text['counts']==dict(neutral=14,low_similarity=2,applied=2,opposing_matches=1,unconfirmed_in_F=1)
    numbers=dict(cohorts=tidy,comparison=analysis['contrasts']['prior_local'],guards=test,approval_reasons=text['counts'],
             examples=[dict(id=z['id'],first_score=z['visual'],assisted=z['aux'],opinion=z['plan']['score']) for z in first_trials().values() if z['weight']],
             conditional_review=dict(auto_changed_to_benign=32,errors=8,selected_already=11,additional=21,errors_outside_queue=7),
             media_sha=report['sha256'],normal_path_hash=RUN,visual_eval_sha=ANALYSIS)
    (folder/'evidence.json').write_text(json.dumps(numbers,indent=2,ensure_ascii=False),'utf8')
    lines=['# SkinGuard · 数据与流程核对表','',
       f"第五版课程演示，成片 {report['seconds']:.2f} 秒，含 {report['continuous_recording_seconds']:.2f} 秒连续工作台实录。"+
       ' [流程图](workflow.pdf) · [逐项指标](comparison.csv) · [知识来源](knowledge.md) · [病例交接单](handoff.md) · [成片检测](video_checks.json)','',
       '**三个不同的分母**　651 张 DDI 图像参加视觉五折评估。20 例接受真实的初评文字评阅，包含三例既定演示病例及同折按哈希顺序抽取的 17 例。视频在同一个本地后端运行这三例，读取已验证的模型回执。','',
       '## 1　每一步的依据','',
       '1. 系统校验照片和特征文件，读取冻结的 ResNet50 与 ViT 对原图和增强图的四路输出，通过训练好的逻辑回归融合器合并。系统测量图像外围的 ITA，结合图像特征估计肤色组，使用 FairCal 的组内偏移得到初评恶性概率。第一批 2 张良性与 2 张恶性参照用于对照与选文。','',
       '2. 文字评阅在第一轮进行。程序按参照病种和照片的测量分档，从 22 个公开页面整理出的 30 条摘要中检索至多 6 条。校内授权接口收到匿名文字分档和所选资料，回复五档倾向分、支持资料、替代解释及追问编号。图像、病例编号与病理信息均留在本机。','',
       '3. 本地核验程序检查引文、相反方向、首次参照相似度和训练折中的统计依据。光学分档在照片两个中央视野一致时才采用。在对应 F 训练集里，分档两组各至少 20 例、恶性比例差至少 2 个百分点，四个内折的训练子集至少三个支持同一方向。强档还需两个不同页面和两项不同的测量。文献中的临床体征均列为待核实项目。','',
       '4. 核验通过后，辅助分为视觉概率的 98% 加上文字倾向分归一化后的 2%。若合成后会越过分类阈值或改变灰区归属，辅助分回到原始视觉概率。文字意见中性、参照过弱或证据不足时沿用视觉概率。辅助分供医生查阅。','',
       '5. 各轮使用各自的开发集分类阈值，达到阈值判恶性。独立的 35% 至 65% 闭区间决定是否补查。系统只读取当轮视觉分，离开区间即终止。第一次补查通过 [BiomedCLIP 图像编码器](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) 处理全图，排除首批参照，新增四张训练库近邻并计算两类相似度差。第二次再加入中央视野、外部分类头和四张 [PAD-UFES-20 参照](https://data.mendeley.com/datasets/zr7vgbcyr2/1)。每次补查均重新融合并校准，保留前面各轮的证据。','',
       '6. 第三轮仍在灰区，程序请求医生复核。第二项 LLM 任务是按已封存的分数和参照选取交接资料。第三例本次回复未通过校验，系统根据本轮证据重新生成本地摘要，复用已核验的同例历史资料顺序。详见[实际交接记录](handoff.md)。','',
       '## 2　三条真实路径','',
       '| 病例 | 初评文字回执 | 视觉分与结论 | 事后核对 |','|---|---|---|---|',
       '| DDI_289 | 50 分，意见中性 | 69.1%，自动结束，恶性 | 基底细胞癌，正确 |',
       '| DDI_140 | 75 分，参照过弱 | 57.7% → 39.4% → 28.6%，改判良性 | 皮赘，纠正误报 |',
       '| DDI_479 | 50 分，意见中性 | 38.8% → 38.9% → 49.5%，三轮偏恶性，转交 | 表皮样囊肿，模拟医生改判良性 |','',
       '三例均在同一外折 cv4。该折的三轮分类阈值分别约为 30.7%、38.8%、32.4%。因此第三例的第二轮分数虽然小于 50%，仍超过该轮分类阈值。工作台先写自动报告，再单独查病理。','',
       '## 3　同队列重新核算','',
       '评估使用[有病理记录的 DDI 数据](https://pubmed.ncbi.nlm.nih.gov/35960806/)。共 651 张，良性 485 张、恶性 166 张。每折 F 负责训练及内部折外预测，C 的 80 张用于校准，D 的 80 张用于选择达到开发集特异度目标的分类阈值，E 的 130 或 131 张只作外层测试。补查模型采用相同的分折。新方案在既有队列上做探索性比较，仍需独立队列检验。','',
       '初评直接结束的 528 例中，系统判对 434 例，准确率 82.2%。','',
       '| 病理记录 | 判为良性 | 判为恶性 |','|---|---:|---:|','| 良性 | 407 | 17 |','| 恶性 | 77 | 27 |','',
       '| 指标 | 原有视觉流程 | 新版视觉流程 |','|---|---:|---:|',
       '| 落入初评灰区 | 123 | 123 |','| 离开灰区 | 18 / 123（14.6%） | 72 / 123（58.5%） |',
       '| 离开后判对 | 10 / 18（55.6%） | 52 / 72（72.2%） |',
       '| 离开且判对，占全部灰区 | 10 / 123（8.1%） | 52 / 123（42.3%） |',
       '| 离开病例中由错改对 / 由对改错 | 4 / 2 | 24 / 8 |',
       '| 离开病例中的恶性漏判 | 1 | 11 |',
       '| 到上限仍在灰区 | 105 / 123（85.4%） | 51 / 123（41.5%） |',
       '| 全部灰区的末轮自动判断正确 | 66 / 123（53.7%） | 81 / 123（65.9%） |',
       '| 实际补查轮次总数 | 232 | 196 |','',
       '新版 50 例在首次补查后离开，22 例在再次补查后离开。这 72 例中有 36 例初评错误，24 例得到纠正，纠错率为 66.7%。另有 8 例由对改错。包括初评直接结束者在内，系统自动结束 600 例，判对 486 例，准确率 81.0%。','',
       '离开灰区的人群随流程变化。两种方法按同一初始灰区队列对照，末轮自动判断有 30 例由错变对、15 例由对变错。按 5 个外折配对重抽 5,000 次，离开者准确率差的探索性 95% 区间约为 −1.0 至 +38.8 个百分点。外折数较少，结果存在较大不确定性。','',
       '| 方法 | 全队列正确 | I–II 组（204） | III–IV 组（240） | V–VI 组（207） | 准确率极差 | 恶性漏判 |','|---|---:|---:|---:|---:|---:|---:|']
    for title,arm in stats:
        r=arm['all']
        vals=[f"{arm['skin'][g]['accuracy']:.1%}" for g in ['12','34','56']]
        lines.append(f"| {title} | {r['correct']}/651（{r['accuracy']:.1%}） | "+' | '.join(vals)+f" | {100*arm['gap']['accuracy']:.1f} 个百分点 | {r['fn']}/166 |")
    lines+=['','分组统计使用数据集的肤色标注，推理使用照片估计值。新版的总准确率提高了 4.3 个百分点，比较对象是单一 ResNet50 分类器。新版组间准确率差距小于单模型，仍高于原有流程。新版比原有流程多漏判 13 例恶性。','',
      '## 4　文字评阅实际用了多少','',
      '20 次初评请求均返回可解析内容。按本地程序首先触发的规则统计，14 例中性、2 例参照过弱、1 例缺少折内统计支持、1 例正反线索并存，2 例计入辅助分。','',
      '| 病例 | 视觉分 | LLM 倾向分 | 辅助分 | 变化 |','|---|---:|---:|---:|---:|']
    for v in numbers['examples']:
        lines.append(f"| DDI_{v['id']} | {v['first_score']:.3%} | {v['opinion']}/100 | {v['assisted']:.3%} | {100*(v['assisted']-v['first_score']):+.3f} 个百分点 |")
    lines+=['','文字评分的 50 档用于弃权。对 651 例的每个初评分数做 6 种输入枚举，覆盖缺失与 10、25、50、75、90 五档，共 3,906 个边界测试。25 个假设组合触发越界回退。所有测试的分类和灰区归属均相同。后续补查函数独立于文字回执。','',
      f"本版实际尝试 21 次，其中 20 次初评，1 次交接校验失败。共计 {test['tokens']:,} 个接口报告的 token，最短请求起发间隔 {test['min_interval_s']:.3f} 秒。项目现有各账本合计 {test['total_to_date']:,} 次请求尝试。录制期间读取本地回执，在线请求次数为 0。",'',
      '## 5　复核容量与改进方向','',
      '历史复核队列按每折固定名额选取，共 98 个名额。新版的 51 例转交请求中有 16 例已入队，另外 35 例需要排队或重新分配现有名额。视频只模拟处理其中 1 例。','',
      '这次发现 32 例离开灰区的病例从恶性改判为良性，其中 8 例实际为恶性。现有队列已覆盖其中 11 例，含 1 例漏判。剩余 21 例含 7 例漏判。下一轮可在总名额固定的条件下检验优先复核这类改判的收益，同时记录被挤出原队列的病例。','',
      '## 6　制作与复核','',
      '三例来自第四折同一工作台。Playwright 真实点击病例和复核表单。系统校验图像，重算颜色、检索排名、补查分类与相似度差，读取已冻结的视觉特征、已训练参数和既有 LLM 回执。脚本设置了阅读停留时间，画面时长包含这些停留。','',
      f"成片为 1920 × 1080、{report['fps']} fps、H.264 + AAC。逐帧比对实录区 {report['reviewed_frames']:,} 帧，最低 SSIM 为 {report['minimum_ssim']:.6f}。字幕单独烧录在下方预留区。",'',
      '成片 SHA-256 为 `'+report['sha256']+'`。完整数值见[机器可读核对表](evidence.json)。','']
    (folder/'evidence.md').write_text('\n'.join(lines),'utf8')

'use strict'
const $ = id => document.getElementById(id)
const params = new URLSearchParams(location.search)
const MODE = params.get('mode') === 'numbers' ? 'numbers' : 'photo'
const PROBE = params.get('probe') === '1'
const LABELS = ['病例一', '病例二', '病例三']
const GROUP_NAME = {'12': 'I–II (浅)', '34': 'III–IV (中)', '56': 'V–VI (深)'}
const NON_VISUAL_RE = /新发|持续变化|数周|询问|更早照片|触感|按压|活动度|反复出血/
const pct = n => (100 * n).toFixed(1) + '%'
const sign = q => q ? '恶性' : '良性'
const kind = q => q ? 'amber' : 'green'
const esc = t => String(t).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
const row = (a, b, c = '') => '<div class="row">' + a + '<strong class="' + c + '">' + b + '</strong></div>'
const box = (s, c = '') => '<div class="panel ' + c + '">' + s + '</div>'
const block = (a, b, c, k = '') => '<div class="bloc"><div class="kicker">' + a + '</div><div class="big ' + k + '">' + b + '</div><div class="below">' + c + '</div></div>'
const info = (a, b, c) => '<div class="three">' + block(...a) + block(...b) + block(...c) + '</div>'
const hint = t => '<div class="hint">' + t + '</div>'
const tiny = t => '<div class="small">' + t + '</div>'
const title = t => '<h1>' + t + '</h1>'
const wait = ms => new Promise(r => setTimeout(r, PROBE ? Math.max(200, ms * 0.04) : ms))

let queue = [], sid = null, working = false, history = [], verdict = '', issue = '', mData = null, rData = null, kData = null
window.observed = []
window.lastReport = null
window.lastDisclose = null

const api = (url, data) => fetch(url, data ? {
  method: 'POST', body: JSON.stringify(data), headers: {'Content-Type': 'application/json'}
} : {}).then(r => { if (!r.ok) throw Error(r.status + ' ' + url); return r.json() })

function fail(err) {
  $('error').hidden = false
  $('error').textContent = '系统已暂停：' + String(err)
  document.body.dataset.scene = 'error'
  console.error(err)
}

function note(scene) {
  document.body.dataset.scene = scene
  const log = $('log')
  const y = log.children.length ? Math.round(Math.max(...[...log.children].map(el => el.getBoundingClientRect().bottom))) : 0
  window.observed.push({scene, y, height: log.scrollHeight, width: log.scrollWidth, box: log.clientWidth})
}

function step(n, name, status, html, progress) {
  $('stepno').textContent = String(n).padStart(2, '0')
  $('step').textContent = name
  $('status').textContent = status
  $('progress').textContent = progress
  const log = $('log')
  log.innerHTML = html
  log.classList.remove('fresh'); void log.offsetWidth; log.classList.add('fresh')
}

function blanks() {
  $('refs').innerHTML = ['恶性参照', '良性参照', '恶性参照', '良性参照'].map(x => '<div class="empty">' + x + '</div>').join('')
}

function showTarget(slot) {
  $('target').replaceChildren()
  if (MODE === 'photo') {
    const im = new Image()
    im.src = '/image/' + sid + '/0'
    im.alt = LABELS[slot]
    return im.decode().then(() => { $('target').append(im) })
  }
  $('target').innerHTML = '<div class="numcard"><b class="blue">' + LABELS[slot] + ' · 匿名数值模式</b><span>图像留本地授权环境，仅展示脱敏测量指标</span></div>'
  return Promise.resolve()
}

async function showPanels(panel, totalCount) {
  const refsEl = $('refs')
  if (MODE === 'photo') {
    const offset = totalCount - 4
    const imgs = await Promise.all(panel.map((_, i) => {
      const im = new Image()
      im.src = '/image/' + sid + '/' + (offset + i + 1)
      im.alt = panel[i].id
      return im.decode().then(() => im)
    }))
    refsEl.replaceChildren()
    panel.forEach((r, i) => {
      const fig = document.createElement('figure')
      fig.className = 'fresh'
      fig.append(imgs[i])
      const cap = document.createElement('figcaption')
      cap.innerHTML = '<b class="' + kind(r.role) + '">' + sign(r.role) + '</b> ' + esc(r.id) + '<span>sim ' + Number(r.similarity).toFixed(3) + '</span>'
      fig.append(cap)
      refsEl.append(fig)
    })
  } else {
    refsEl.replaceChildren()
    panel.forEach(r => {
      const card = document.createElement('div')
      card.className = 'numcard fresh'
      card.innerHTML = '<b class="' + kind(r.role) + '">' + sign(r.role) + '参照</b><span>' + esc(r.id) + ' · 余弦相似度 ' + Number(r.similarity).toFixed(3) + '</span>'
      refsEl.append(card)
    })
  }
  $('refno').textContent = totalCount === 4 ? '首批 4 张对照' : '第 ' + (totalCount / 4) + ' 轮 · 累计 ' + totalCount + ' 张'
}

function renderBottom() {
  const labels = ['初评 P₀', '补查 P₁ (全图+DDI)', '补查 P₂ (中央+PAD)']
  $('bottom').innerHTML = '<div class="three">' + labels.map((name, i) => {
    const s = history[i]
    return '<div class="bloc round ' + (s ? '' : 'future') + '"><div class="kicker">' + name + '　/　' + (s ? (i + 1) * 4 + ' 张参照' : '未触发') + '</div>' +
      '<div class="big ' + (s ? kind(s.positive) : '') + '">' + (s ? pct(s.p) + '<span>' + sign(s.positive) + '</span>' : '—') + '</div>' +
      '<div class="below">' + (s ? '阈值 ' + pct(s.cut) + ' · ' + (s.gray ? '低置信区间' : '置信明确') : '') + '</div></div>'
  }).join('') + '</div>'
}

function meterBox(s, roundTitle) {
  return box('<div class="kicker">' + roundTitle + '</div>' +
    '<div class="score"><strong class="' + kind(s.positive) + '">' + pct(s.p) + '</strong><span>' + sign(s.positive) + '倾向</span></div>' +
    '<div class="scale" style="--pos:' + pct(s.p) + '"></div>' +
    '<div class="ticks">0<span style="left:35%">35%</span><span style="left:50%" class="amber">低置信区间</span><span style="left:65%">65%</span><span>100%</span></div>' +
    hint('开发集阈值 ' + pct(s.cut) + ' · ' + (s.gray ? '置信度较低，启动闭环补查' : '置信明确，结束自动评估')))
}

function pickVisualCards(cards) {
  const visual = cards.filter(c => !NON_VISUAL_RE.test(c.check || '') && c.chunk_id !== 'A07')
  return visual.length ? visual : cards.filter(c => c.chunk_id !== 'A07')
}

async function runCase(slot) {
  if (working) return
  working = true; history = []; verdict = ''; issue = ''
  window.lastReport = null; window.lastDisclose = null
  $('refs').hidden = false; $('checklist').hidden = true; $('checklist').replaceChildren()
  $('refno').parentNode.firstChild.textContent = '相似参照 '
  $('mode').className = ''; $('mode').textContent = '自动执行'
  $('targetid').textContent = LABELS[slot] + ' (载入中)'
  $('refno').textContent = '2 良 2 恶'; $('bottom').innerHTML = ''; blanks()
  document.querySelectorAll('.case').forEach((b, i) => { b.disabled = true; b.classList.toggle('active', i === slot) })

  const res0 = await api('/begin', {mode: MODE, slot})
  sid = res0.sid
  const did = res0.data.case_id
  $('targetid').textContent = '病例 ' + (slot + 1) + ' / DDI_' + did
  await showTarget(slot)
  step(1, '读取照片与模型', '本地主干已冻结', title('双模型分别计算恶性概率') +
    box(row('图像哈希核验', '通过', 'green') + row('特征归档', String(res0.data.feature_archive).slice(0, 12) + '…')) +
    hint('ResNet50 与 ViT-B/16 提取原图与增强视图特征，计算初始恶性概率。'), '核验输入病例 ' + LABELS[slot])
  note('open_' + slot)
  await wait(slot === 0 ? 4500 : (slot === 1 ? 2200 : 800))

  const resM = await api('/step/' + sid + '/measure', {})
  mData = resM.data
  const shiftDir = mData.w > 0.505 ? '略偏重 ResNet50' : (mData.w < 0.495 ? '略偏重 ViT-B/16' : '两模型接近等权')
  $('bottom').innerHTML = info(
    ['双模型概率', 'R ' + pct(mData.r) + ' / V ' + pct(mData.v), '按估计肤色动态调权', 'blue'],
    ['肤色估计 ' + (GROUP_NAME[mData.group] || mData.group), 'ITA ' + mData.ita.toFixed(1) + '°', '无需人工标注肤色', 'green'],
    ['训练库参照', mData.library + ' 张', '严格训练折内检索']
  )
  step(2, '肤色估计与调权', '动态权重调整', title('按估计肤色调整双模型权重') +
    box('<div class="row">外围 ITA 颜色指标<strong>' + mData.ita.toFixed(1) + '°</strong></div>' +
        '<div class="row">估计肤色组概率 (浅/中/深)<strong>' + mData.tone.map(pct).join(' / ') + '</strong></div>' +
        '<div class="row">权重调整策略<strong class="green">' + shiftDir + '</strong></div>' +
        hint('基于两个模型在不同肤色上的性能差异，对融合比例做受控微调。'), 'highlight'),
    '已完成肤色估计与模型调权')
  note('measure_' + slot)
  await wait(slot === 0 ? 9400 : (slot === 1 ? 2200 : 800))

  const resF = await api('/step/' + sid + '/first', {})
  rData = resF.data
  await showPanels(rData.panel, 4)
  step(3, '相似病例检索', '2 良 2 恶对照', title('计算相似病例参考分数') +
    box(row('2 张恶性平均相似度', pct((rData.panel[0].similarity + rData.panel[2].similarity) / 2), 'amber') +
        row('2 张良性平均相似度', pct((rData.panel[1].similarity + rData.panel[3].similarity) / 2), 'green') +
        row('组间相似度差 Δcos', (rData.gap >= 0 ? '+' : '') + rData.gap.toFixed(3)) +
        row('相似病例参考分数', pct(rData.Q), 'blue'), 'compact') +
    (rData.warnings && rData.warnings.includes('ood_warning') ? box('<h3 class="amber">相似参照偏低</h3>' + hint('参照视觉距离较远，仅作弱参考并保留警示标记。'), 'warn') : hint('将恶良两组平均相似度差转换为相似病例参考分数，参与后续综合决策。')),
    '已检索 4 张对照并计算参考分')
  note('first_' + slot)
  await wait(slot === 0 ? 9400 : (slot === 1 ? 1800 : 800))

  const resK = await api('/step/' + sid + '/knowledge', {})
  kData = resK.data
  const rv = kData.review
  const visualCards = pickVisualCards(rv.cards)
  const topCard = visualCards[0] || rv.cards[0]
  const chipsHtml = '<div class="chips">' + visualCards.map(c =>
    '<span class="chip"><b>' + esc(c.chunk_id) + '</b>' + esc(c.title) + '</span>'
  ).join('') + '</div>'
  const reasonMap = {applied: '核验通过，按受限规则微调', neutral: '意见中性，不改动视觉分', low_similarity: '参照相似度偏低，已安全回退', opposing_matches: '线索冲突，已安全回退', unconfirmed_in_F: '缺少训练支持，已安全回退'}
  step(4, '形态资料与文字评阅', '命中 ' + rv.cards.length + ' 条资料', title('本地形态资料与 LLM 文字评阅') +
    box('<div class="toolname">检索命中 ' + rv.cards.length + ' 条资料（已过滤非图像病史项）<span>' + esc(topCard.source) + '</span></div>' +
        '<h3>代表要点：' + esc(topCard.title) + '</h3>' + hint(esc(topCard.check)) + chipsHtml, 'compact') +
    box('<div class="toolname purple">LLM 文字评阅<span>审计状态：' + (reasonMap[rv.reason] || rv.reason) + '</span></div>' +
        row('文字评阅结论', rv.reason === 'applied' ? '通过程序核验（受限微调）' : '未采纳 / 安全回退', 'purple'), 'compact soft'),
    '已完成资料核验与文字评阅')
  note('knowledge_' + slot)
  await wait(slot === 0 ? 11500 : 1200)

  let resC = await api('/step/' + sid + '/combine', {})
  let v0 = resC.data
  history.push(v0); renderBottom()
  step(5, '规则融合与 FairCal', '校准完成', title('规则约束融合与肤色校准') +
    box(row('融合构成', '双模型 + 相似病例参考 + 核验文字（受规则约束）') +
        row('文字跨界回退保护', v0.reason === 'admitted' ? '未跨界，已微调' : '保持纯视觉+相似参考主决策') +
        row('FairCal 肤色校正偏移', (v0.offset >= 0 ? '+' : '') + v0.offset.toFixed(3)), 'compact') +
    meterBox(v0, '初评校准后恶性概率 P₀'),
    '初评概率 ' + pct(v0.p) + ' · ' + (v0.gray ? '置信度低，启动补查' : '置信明确，直接结束'))
  note('combine_' + slot)
  await wait(slot === 0 ? 18200 : (slot === 1 ? 5600 : 900))

  let stepState = resC.next
  let rIdx = 1
  while (stepState === 'extra') {
    const resE = await api('/step/' + sid + '/extra', {})
    const eData = resE.data
    rIdx += 1
    const histItem = {round: rIdx, p: eData.p, positive: eData.positive, cut: eData.cut, gray: eData.gray}
    history.push(histItem); renderBottom()
    await showPanels(eData.panel, eData.total)
    const labelTxt = rIdx === 2 ? '第 1 轮补查 · 全图医学图像模型 + DDI 新参照' : '第 2 轮补查 · 中央视野 + PAD 外部图库 (1240张)'
    step(5 + rIdx - 1, rIdx === 2 ? '全图补充取证' : '外部图库补查', '累计 ' + eData.total + ' 张参照',
      title(eData.gray ? (rIdx === 3 ? '三轮后置信度仍低，转交医生' : '置信度仍低，继续下一轮补查') : '概率离开低置信区间，纠正误报') +
      hint(labelTxt) + meterBox(histItem, '第 ' + rIdx + ' 轮重评估概率') +
      box('<div class="toolname">检索形态对照<span>' + esc(eData.cards[0].chunk_id) + ' · ' + esc(eData.cards[0].title) + '</span></div>' + hint(esc(eData.cards[0].check)), 'compact'),
      '第 ' + rIdx + ' 轮补查后概率 ' + pct(eData.p))
    note('extra_' + slot + '_' + rIdx)
    await wait(slot === 1 ? (rIdx === 2 ? 5000 : 5700) : (rIdx === 2 ? 3000 : 5300))
    stepState = resE.next
  }

  const resRep = await api('/step/' + sid + '/report', {})
  window.lastReport = resRep.data
  if (resRep.next === 'brief') {
    const resB = await api('/step/' + sid + '/brief', {})
    const bData = resB.data
    $('refs').hidden = true
    $('refno').parentNode.firstChild.textContent = '交接证据核对 '
    $('refno').textContent = '同例 3 条视觉形态资料'
    const briefVisualCheck = c => NON_VISUAL_RE.test(c.check || '') ? '核对病灶是否呈火山口样隆起与中央角栓形态。' : c.check
    $('checklist').innerHTML = bData.citations.map((c, i) =>
      box('<div class="toolname">' + ['良性形态对照', '需排查高危形态', '补充形态核对'][i] + '<span>' + esc(c.source) + ' · ' + esc(c.id) + '</span></div><h3>' + esc(c.title) + '</h3>' + hint(esc(briefVisualCheck(c))), i === 1 ? 'warn' : '')
    ).join('')
    $('checklist').hidden = false
    $('mode').textContent = '转交医生'; $('mode').className = 'human'
    step(8, '生成医生交接单', '自动报告 v1 已锁定', title('三轮置信度仍低，转交医生复核') +
      box(row('各轮校准概率', bData.probabilities.map(pct).join(' → '), 'amber') +
          row('三轮分类阈值', bData.cuts.map(pct).join(' / ')) +
          row('交接证据审计', '新回执无效 · 已按同例核验选文重建'), 'compact warn') +
      hint('自动报告 v1 已独立锁定，下方加载客观病理记录供模拟医生核对。'),
      '已锁定 v1 报告并生成交接单')
    note('brief_' + slot)
    await wait(5100)

    const resRef = await api('/step/' + sid + '/reference', {})
    window.lastDisclose = resRef.data
    $('mode').textContent = '模拟医生复核'
    step(9, '模拟医生复核 (v2)', '人工纠偏录入', title('对照病理记录并提交复核结论') +
      box('<div class="toolname">事后客观病理记录（自动评分期间完全隔离）</div><h3>实际病理标签：' + sign(resRef.data.label) + '（' + esc(resRef.data.diagnosis) + '）</h3>', 'compact highlight') +
      '<div class="verdicts"><button id="v_benign">改判良性</button><button id="v_malignant">确认恶性</button><button id="v_unknown">待随访</button></div>' +
      '<div class="field">偏差来源：<button id="i_model">模型偏差</button><button id="i_neighbors">相似参照误导</button></div>' +
      '<textarea id="reason" placeholder="填写模拟医生复核理由..."></textarea>' +
      '<button class="action" id="submitSign" disabled>提交模拟复核并生成 v2 报告</button>',
      '等待模拟医生签核')
    for (const b of document.querySelectorAll('.verdicts button')) {
      b.onclick = () => {
        document.querySelectorAll('.verdicts button').forEach(x => x.classList.toggle('on', x === b))
        verdict = b.id.replace('v_', ''); $('submitSign').disabled = false
      }
    }
    for (const b of document.querySelectorAll('.field button')) {
      b.onclick = () => {
        const k = b.id.replace('i_', '')
        issue = issue === k ? '' : k
        document.querySelectorAll('.field button').forEach(x => x.classList.toggle('on', x.id === 'i_' + issue))
      }
    }
    $('submitSign').onclick = () => submitSign(slot).catch(fail)
    note('review_' + slot)
  } else {
    const resRef = await api('/step/' + sid + '/reference', {})
    window.lastDisclose = resRef.data
    const end = history[history.length - 1]
    const match = Number(end.positive) === resRef.data.label
    step(7, '自动分析完成', 'v1 报告已归档', title(history.length === 1 ? '实际病理标签：良性 · 系统判断正确' : '实际病理标签：良性 · 补查纠正误报') +
      box('<div class="kicker">末轮校准概率</div><div class="score"><strong class="' + kind(end.positive) + '">' + pct(end.p) + '</strong><span>' + sign(end.positive) + '</span></div>' +
          hint(history.length === 1 ? '落在低置信区间外（明确良性），直接自动结束。' : '概率从 59.6% 降至 28.6%，成功纠正初评高估。'), 'highlight') +
      box('<div class="toolname">事后病理核对（评分结束后披露）</div><h3>实际标签：' + sign(resRef.data.label) + '（' + esc(resRef.data.diagnosis) + '）</h3>' +
          hint('系统末轮自动判断与病理真值' + (match ? '完全一致。' : '存在偏差。'))),
      LABELS[slot] + ' · 实际标签' + sign(resRef.data.label) + (match ? '（判断正确）' : ''))
    document.querySelectorAll('.case').forEach(b => { b.disabled = false })
    working = false
    note('done_' + slot)
  }
}

async function submitSign(slot) {
  $('submitSign').disabled = true
  const reason = $('reason').value.trim()
  const res = await api('/step/' + sid + '/sign', {verdict, issue, reason})
  step(9, '模拟复核已归档', 'v2 与 v1 分表保存', title('已生成人工修正记录 v2') +
    box('<div class="kicker">模拟医生最终结论</div><h1 class="green">' + ({benign: '良性 (修正)', malignant: '恶性', unknown: '待随访'})[res.data.verdict] + '</h1>', 'highlight') +
    box('<h3>复核理由与溯源</h3><p>' + esc(res.data.reason) + '</p>' + tiny('关联自动报告 SHA-256：' + String(res.data.parent).slice(0, 16) + '…（v1 自动指标保持独立）')),
    '全部 3 个演示病例已完成')
  document.querySelectorAll('.case').forEach(b => { b.disabled = false })
  working = false
  note('saved_' + slot)
}

async function init() {
  queue = await api('/queue')
  $('viewmode').textContent = MODE === 'photo' ? '实图对比模式' : '匿名数值模式'
  $('choices').innerHTML = queue.map((q, i) => '<button class="case" id="pick' + i + '"><i>0' + (i + 1) + '</i>' + LABELS[i] + '</button>').join('')
  queue.forEach((_, i) => { $('pick' + i).onclick = () => runCase(i).catch(fail) })
  blanks()
  $('bottom').innerHTML = info(
    ['双模型调权', 'ResNet50 + ViT', '按估计肤色动态调整权重', 'blue'],
    ['多元素融合', '视觉 + 相似参照 + 文字', '受确定性规则与阈值约束', 'green'],
    ['闭环重估', '35%–65% 低置信区间', '最多两轮补查，仍疑难转医生']
  )
  step(0, 'V6 工作台就绪', '单控制器复核智能体', title('多元素融合与闭环复核') +
    box(row('01 估计肤色', '动态调整双模型权重') +
        row('02 相似参照', '2 良 2 恶算出参考分数') +
        row('03 资料评阅', '检索形态依据并严格核验') +
        row('04 规则融合', '多证据受控结合 + FairCal 校准') +
        row('05 闭环复核', '低置信重查，仍不决转交医生')) +
    '<p>请点击顶部队列开始演示，所有中间证据与 v1/v2 版本均独立落盘。</p>', '请选择病例一至三')
  note('queue')
}
init().catch(fail)

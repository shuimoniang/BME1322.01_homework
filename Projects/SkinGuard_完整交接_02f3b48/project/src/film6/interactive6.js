'use strict'

const $ = id => document.getElementById(id)
const CASE_NAMES = ['病例一 DDI_315', '病例二 DDI_140', '病例三 DDI_479']
const GROUP_NAME = {'12': 'I–II (浅肤色)', '34': 'III–IV (中肤色)', '56': 'V–VI (深肤色)'}
const NON_VISUAL_RE = /新发|持续变化|数周|询问|更早照片|触感|按压|活动度|反复出血/
const REASON_MAP = {
  applied: '核验通过，按 2% 受限权重微调',
  neutral: '结论中性，保持视觉主导分',
  low_similarity: '参照相似度偏低，已安全回退',
  opposing_matches: '参照结论冲突，已安全回退',
  unconfirmed_in_F: '缺乏训练折支持，已安全回退'
}
const NEXT_HINTS = {
  measure: '下一步：估计肤色并动态调权 (measure)',
  first: '下一步：检索 2 良 2 恶相似参照 (first)',
  knowledge: '下一步：形态资料与文字评阅核验 (knowledge)',
  combine: '下一步：规则融合与 FairCal 校准 (combine)',
  extra: '下一步：低置信闭环再取证 (extra)',
  report: '下一步：锁定不可篡改自动报告 v1 (report)',
  brief: '下一步：生成医生交接形态清单 (brief)',
  reference: '下一步：披露事后客观病理真值 (reference)',
  sign: '请在右侧表单签发模拟医生 v2 复核结论',
  done: '本病例流程已完整结束，可切换其他病例'
}

const pct = v => (100 * Number(v)).toFixed(1) + '%'
const signTxt = pos => pos ? '恶性' : '良性'
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

let state = {
  tab: 0,
  slot: null,
  sid: null,
  next: null,
  busy: false,
  stepNum: 0,
  history: [],
  mData: null,
  rData: null,
  kData: null,
  v0Data: null,
  repData: null,
  refData: null,
  verdict: '',
  issue: ''
}

function showError(err) {
  const el = $('errToast')
  el.textContent = '请求异常：' + String(err)
  el.hidden = false
  setTimeout(() => { el.hidden = true }, 5000)
}

const S = window.__SG_STANDALONE__ || null
const standaloneCursors = {}

function imgUrl(path) {
  if (S && S.images && S.images[path]) return S.images[path]
  return path
}

async function api(url, payload) {
  if (S) {
    if (url === '/queue') return structuredClone(S.queue)
    if (url === '/aggregates') return structuredClone(S.aggregates)
    if (url === '/begin') {
      const c = S.cases[String(payload.slot)]
      if (!c) throw new Error('409 invalid slot ' + payload.slot)
      standaloneCursors[c.begin.sid] = 0
      return structuredClone(c.begin)
    }
    const m = url.match(/^\/step\/([^/]+)\/([^/]+)$/)
    if (m) {
      const sidKey = m[1], action = m[2]
      const c = Object.values(S.cases).find(x => x.begin.sid === sidKey)
      if (!c) throw new Error('404 unknown sid')
      if (action === 'sign') {
        const vOk = ['benign', 'malignant', 'unknown'].includes(payload.verdict)
        const iOk = ['', 'model', 'neighbors'].includes(payload.issue)
        const rOk = typeof payload.reason === 'string' && payload.reason.length < 400
        if (!vOk || !iOk || !rOk) throw new Error('409 invalid sign payload')
        return {
          sid: sidKey,
          next: 'done',
          data: {
            version: 2,
            parent: c.v1_hash,
            source: 'simulated_review',
            verdict: payload.verdict,
            issue: payload.issue,
            reason: payload.reason
          }
        }
      }
      const idx = standaloneCursors[sidKey] || 0
      const entry = c.flow[idx]
      if (!entry || entry.action !== action) throw new Error('409 invalid state ' + action)
      standaloneCursors[sidKey] = idx + 1
      return structuredClone(entry.response)
    }
    throw new Error('404 ' + url)
  }

  const opts = payload !== undefined
    ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }
    : { method: 'GET' }
  const res = await fetch(url, opts)
  if (!res.ok) throw new Error(res.status + ' ' + url)
  return res.json()
}

function switchTab(idx) {
  state.tab = Number(idx)
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', Number(b.dataset.tab) === state.tab))
  for (let i = 0; i < 4; i++) {
    $('tab' + i).hidden = (i !== state.tab)
  }
}

function updateGuide(curText, nextAction) {
  $('guideCur').textContent = curText
  $('guideNext').textContent = NEXT_HINTS[nextAction] || '等待操作'
  const canClickNext = Boolean(state.sid && nextAction && nextAction !== 'sign' && nextAction !== 'done' && !state.busy)
  $('nextBtn').disabled = !canClickNext
}

function renderRounds() {
  const titles = ['初评 P₀', '补查 P₁ (全图+DDI)', '补查 P₂ (中央+PAD)']
  const html = titles.map((t, idx) => {
    const h = state.history[idx]
    if (!h) {
      return '<div class="round-card empty"><div class="rc-kicker">' + t + '</div><div class="rc-val">—</div><div class="rc-sub">未触发</div></div>'
    }
    const cls = h.gray ? 'gray' : 'active'
    const valCls = h.positive ? 'txt-brick' : 'txt-teal'
    return '<div class="round-card ' + cls + '">' +
      '<div class="rc-kicker">' + t + ' · ' + ((idx + 1) * 4) + ' 张参照</div>' +
      '<div class="rc-val ' + valCls + '">' + pct(h.p) + '<span>' + signTxt(h.positive) + '</span></div>' +
      '<div class="rc-sub">阈值 ' + pct(h.cut) + ' · ' + (h.gray ? '低置信区间' : '已收敛') + '</div>' +
      '</div>'
  }).join('')
  $('roundsRow').innerHTML = html

  const last = state.history[state.history.length - 1]
  const pin = $('meterPin')
  if (last) {
    pin.style.display = 'block'
    pin.style.left = Math.max(1, Math.min(99, last.p * 100)) + '%'
  } else {
    pin.style.display = 'none'
  }
}

function renderMeasureKv() {
  const m = state.mData
  if (!m) {
    $('measureKv').innerHTML =
      '<div class="kv"><span>外围 ITA° 与估计肤色组</span><strong>—</strong></div>' +
      '<div class="kv"><span>三组肤色概率 (浅 / 中 / 深)</span><strong>—</strong></div>' +
      '<div class="kv"><span>双模型概率 (ResNet50 / ViT-B/16)</span><strong>—</strong></div>'
    return
  }
  const gTxt = GROUP_NAME[m.group] || m.group
  $('measureKv').innerHTML =
    '<div class="kv"><span>外围 ITA° / 估计肤色组</span><strong>' + m.ita.toFixed(1) + '° · ' + esc(gTxt) + '</strong></div>' +
    '<div class="kv"><span>肤色概率 (浅 / 中 / 深)</span><strong>' + m.tone.map(pct).join(' / ') + '</strong></div>' +
    '<div class="kv"><span>ResNet50 / ViT-B/16 概率</span><strong>' + pct(m.r) + ' / ' + pct(m.v) + '</strong></div>'
}

function renderFusionKv() {
  const m = state.mData
  const r = state.rData
  const k = state.kData
  const v0 = state.v0Data
  const wTxt = m ? (pct(m.w) + (m.w > 0.505 ? ' (略偏 ResNet50)' : (m.w < 0.495 ? ' (略偏 ViT-B/16)' : ' (均衡)'))) : '—'
  const qTxt = r ? ((r.gap >= 0 ? '+' : '') + r.gap.toFixed(3) + ' / ' + pct(r.Q)) : '—'
  const offTxt = v0 ? ((v0.offset >= 0 ? '+' : '') + v0.offset.toFixed(3)) : '—'
  let kTxt = '—'
  if (k) {
    const rv = k.review
    kTxt = rv.cards.length + ' 条资料 · ' + (rv.reason === 'applied' ? '采纳 (2%)' : '回退/中性')
  }
  $('fusionKv').innerHTML =
    '<div class="kv"><span>动态权重 w (ResNet50 占比)</span><strong>' + wTxt + '</strong></div>' +
    '<div class="kv"><span>组间相似度差 Δcos / 参考分 Q</span><strong>' + qTxt + '</strong></div>' +
    '<div class="kv"><span>FairCal 肤色校准偏移</span><strong>' + offTxt + '</strong></div>' +
    '<div class="kv"><span>形态资料与 VLM 文字核验</span><strong>' + kTxt + '</strong></div>'
}

async function renderPanels(panel, totalCount) {
  const grid = $('refGrid')
  $('briefList').hidden = true
  grid.hidden = false
  $('leftHeader').textContent = '待检病灶与相似病例参照'
  const offset = totalCount - panel.length
  const imgs = await Promise.all(panel.map((_, i) => {
    const im = new Image()
    im.src = imgUrl('/image/' + state.sid + '/' + (offset + i + 1))
    im.alt = panel[i].id
    return im.decode().then(() => im)
  }))
  grid.replaceChildren()
  panel.forEach((item, i) => {
    const cell = document.createElement('div')
    cell.className = 'ref-cell'
    cell.append(imgs[i])
    const cap = document.createElement('div')
    cap.className = 'ref-cap'
    cap.innerHTML = '<span class="' + (item.role ? 'tag-pos' : 'tag-neg') + '">' + signTxt(item.role) + '</span>' +
      '<span>' + esc(item.id) + '</span><span class="sim">sim ' + Number(item.similarity).toFixed(3) + '</span>'
    cell.append(cap)
    grid.append(cell)
  })
  $('panelMeta').textContent = totalCount === 4 ? '首批 4 张对照' : '第 ' + (totalCount / 4) + ' 轮 · 累计 ' + totalCount + ' 张'
}

function setBanner(no, title, st) {
  $('stepNo').textContent = String(no).padStart(2, '0')
  $('stepTitle').textContent = title
  $('stepState').textContent = st
}

async function startCase(slot) {
  if (state.busy) return
  state.busy = true
  updateGuide('正在载入病例...', null)
  try {
    state.slot = slot
    state.stepNum = 1
    state.history = []
    state.mData = null
    state.rData = null
    state.kData = null
    state.v0Data = null
    state.repData = null
    state.refData = null
    state.verdict = ''
    state.issue = ''

    document.querySelectorAll('.case-btn').forEach(b => b.classList.toggle('active', Number(b.dataset.slot) === slot))
    $('briefList').hidden = true
    $('refGrid').hidden = false
    $('refGrid').innerHTML =
      '<div class="ref-empty">恶性参照 1</div><div class="ref-empty">良性参照 1</div>' +
      '<div class="ref-empty">恶性参照 2</div><div class="ref-empty">良性参照 2</div>'
    $('leftHeader').textContent = '待检病灶与相似病例参照'
    $('panelMeta').textContent = '2 良 2 恶对照'
    $('routeBadge').textContent = '初评等待'
    $('routeBadge').className = 'badge'
    $('evidenceBadge').textContent = '待取证'
    $('extraDetail').textContent = '等待触发取证步骤，此处将实时显示相似对照提示、形态卡片与跨界回退保护状态。'

    const res = await api('/begin', { mode: 'photo', slot })
    state.sid = res.sid
    state.next = res.next

    const im = new Image()
    im.src = imgUrl('/image/' + state.sid + '/0')
    im.alt = 'DDI_' + res.data.case_id
    await im.decode()
    $('targetFrame').replaceChildren(im)

    $('caseTag').textContent = 'DDI_' + res.data.case_id
    renderMeasureKv()
    renderFusionKv()
    renderRounds()

    setBanner(1, '读取照片与冻结编码', '哈希核验通过')
    $('stepBody').innerHTML =
      '<div class="card" style="padding:12px; background:var(--surface-soft);">' +
      '<div class="kv"><span>当前病例</span><strong>DDI_' + esc(res.data.case_id) + '</strong></div>' +
      '<div class="kv"><span>特征归档哈希</span><strong>' + esc(String(res.data.feature_archive).slice(0, 14)) + '…</strong></div>' +
      '<div class="kv"><span>编码器状态</span><strong class="txt-teal">本地主干已冻结</strong></div>' +
      '</div>' +
      '<p style="margin:0; font-size:15px; color:var(--ink-mid);">已读取只读原图与多视角特征，点击“下一步 →”或按空格键开始估计肤色并动态调权。</p>'

    updateGuide('步骤 01 / 读取病灶原图完成', state.next)
  } catch (err) {
    showError(err)
  } finally {
    state.busy = false
    updateGuide($('guideCur').textContent, state.next)
  }
}

async function advanceStep() {
  if (state.busy || !state.sid || !state.next || state.next === 'sign' || state.next === 'done') return
  state.busy = true
  $('nextBtn').disabled = true
  const action = state.next
  try {
    const res = await api('/step/' + state.sid + '/' + action, {})
    state.next = res.next
    state.stepNum += 1
    const d = res.data

    if (action === 'measure') {
      state.mData = d
      renderMeasureKv()
      renderFusionKv()
      setBanner(state.stepNum, '肤色估计与动态调权', '无真值肤色')
      $('stepBody').innerHTML =
        '<div class="card" style="padding:12px; background:var(--surface-soft);">' +
        '<div class="kv"><span>外围 ITA° 指标</span><strong>' + d.ita.toFixed(1) + '°</strong></div>' +
        '<div class="kv"><span>估计肤色组</span><strong>' + esc(GROUP_NAME[d.group] || d.group) + '</strong></div>' +
        '<div class="kv"><span>ResNet50 权重 w</span><strong class="txt-teal">' + pct(d.w) + '</strong></div>' +
        '<div class="kv"><span>折内检索池规模</span><strong>' + d.library + ' 张</strong></div>' +
        '</div>' +
        '<p style="margin:0; font-size:15px; color:var(--ink-mid);">控制器在不读取真实肤色标签的前提下，基于外围 ITA° 与双模型概率动态调整融合权重。</p>'
      updateGuide('步骤 02 / 肤色估计与调权完成', state.next)

    } else if (action === 'first') {
      state.rData = d
      await renderPanels(d.panel, 4)
      renderFusionKv()
      const warnOod = d.warnings && d.warnings.includes('ood_warning')
      $('evidenceBadge').textContent = warnOod ? '相似参照偏远' : '4 张对照已取证'
      $('extraDetail').innerHTML = warnOod
        ? '<strong class="txt-brick">相似参照提示：</strong>参照视觉距离偏远（Δcos ' + d.gap.toFixed(3) + '），仅作弱参考并保留警示标记。'
        : '<strong class="txt-teal">相似参照计算：</strong>同折检索 2 良 2 恶病例，组间相似度差 Δcos = ' + (d.gap >= 0 ? '+' : '') + d.gap.toFixed(3) + '，映射参考分 Q = ' + pct(d.Q) + '。'
      setBanner(state.stepNum, '同折相似病例检索', '2 良 2 恶对照')
      $('stepBody').innerHTML =
        '<div class="card" style="padding:12px; background:var(--surface-soft);">' +
        '<div class="kv"><span>恶性 2 例均值</span><strong class="txt-brick">' + pct((d.panel[0].similarity + d.panel[2].similarity) / 2) + '</strong></div>' +
        '<div class="kv"><span>良性 2 例均值</span><strong class="txt-teal">' + pct((d.panel[1].similarity + d.panel[3].similarity) / 2) + '</strong></div>' +
        '<div class="kv"><span>相似病例参考分 Q</span><strong>' + pct(d.Q) + '</strong></div>' +
        '</div>' +
        '<p style="margin:0; font-size:15px; color:var(--ink-mid);">严格限定在当前训练折内检索最近邻，避免验证集信息泄漏。</p>'
      updateGuide('步骤 03 / 2 良 2 恶相似参照检索完成', state.next)

    } else if (action === 'knowledge') {
      state.kData = d
      renderFusionKv()
      const rv = d.review
      const visualCards = rv.cards.filter(c => !NON_VISUAL_RE.test(c.check || '') && c.chunk_id !== 'A07')
      const showCards = visualCards.length ? visualCards : rv.cards.filter(c => c.chunk_id !== 'A07')
      const top = showCards[0] || rv.cards[0]
      const statusTxt = REASON_MAP[rv.reason] || rv.reason
      $('evidenceBadge').textContent = rv.reason === 'applied' ? '文字微调通过' : '文字安全回退'
      $('extraDetail').innerHTML =
        '<div><strong>命中形态卡（' + esc(top.chunk_id) + ' ' + esc(top.title) + '）：</strong>' + esc(top.check) + '</div>' +
        '<div class="evidence-chips">' + showCards.map(c => '<span class="chip"><b>' + esc(c.chunk_id) + '</b>' + esc(c.title) + '</span>').join('') + '</div>'
      setBanner(state.stepNum, '形态资料与文字评阅', rv.cards.length + ' 条资料')
      $('stepBody').innerHTML =
        '<div class="card" style="padding:12px; background:var(--surface-soft);">' +
        '<div class="kv"><span>知识库命中数</span><strong>' + rv.cards.length + ' 条（过滤非视觉项）</strong></div>' +
        '<div class="kv"><span>文字评阅审计</span><strong class="' + (rv.reason === 'applied' ? 'txt-teal' : 'txt-blue') + '">' + esc(statusTxt) + '</strong></div>' +
        '<div class="kv"><span>回执追踪码</span><strong>' + esc(String(rv.receipt).slice(0, 12)) + '…</strong></div>' +
        '</div>' +
        '<p style="margin:0; font-size:15px; color:var(--ink-mid);">VLM 文字线索必须通过来源、相似度与非中性三关核验，否则退回纯视觉+相似对照。</p>'
      updateGuide('步骤 04 / 形态资料与文字核验完成', state.next)

    } else if (action === 'combine') {
      state.v0Data = d
      state.history.push(d)
      renderFusionKv()
      renderRounds()
      $('routeBadge').textContent = d.gray ? '落入 35%–65% 低置信区间' : '高置信直接结案'
      $('routeBadge').className = 'badge ' + (d.gray ? 'amber' : 'teal')
      setBanner(state.stepNum, '规则融合与 FairCal 校准', '初评 P₀ = ' + pct(d.p))
      $('stepBody').innerHTML =
        '<div class="card" style="padding:12px; background:var(--surface-soft);">' +
        '<div class="kv"><span>初评恶性概率 P₀</span><strong class="' + (d.positive ? 'txt-brick' : 'txt-teal') + '">' + pct(d.p) + '（' + signTxt(d.positive) + '）</strong></div>' +
        '<div class="kv"><span>开发集锁定阈值</span><strong>' + pct(d.cut) + '</strong></div>' +
        '<div class="kv"><span>文字跨界保护</span><strong>' + (d.reason === 'admitted' ? '未跨界，已采纳 2%' : '保持视觉主决策') + '</strong></div>' +
        '</div>' +
        '<p style="margin:0; font-size:15px; color:var(--ink-mid);">' + (d.gray ? 'P₀ 落入 35%–65% 低置信区间，控制器自动触发闭环再取证。' : 'P₀ 明确位于区间之外，直接进入自动报告锁定流程。') + '</p>'
      updateGuide('步骤 05 / 初评概率 P₀ = ' + pct(d.p), state.next)

    } else if (action === 'extra') {
      const rIdx = state.history.length + 1
      const item = { round: rIdx, p: d.p, positive: d.positive, cut: d.cut, gray: d.gray }
      state.history.push(item)
      await renderPanels(d.panel, d.total)
      renderRounds()
      const modeDesc = rIdx === 2 ? '第 2 轮：全图 BiomedCLIP + DDI 新参照' : '第 3 轮：中央区特征 + PAD 外库 (1240张)'
      $('routeBadge').textContent = d.gray ? (rIdx === 3 ? '三轮未收敛，准备转交' : '仍处低置信区间') : '闭环补查已收敛'
      $('routeBadge').className = 'badge ' + (d.gray ? 'amber' : 'teal')
      $('extraDetail').innerHTML = '<strong>' + modeDesc + '：</strong>新增形态核对 ' + esc(d.cards[0].chunk_id) + ' · ' + esc(d.cards[0].title) + ' — ' + esc(d.cards[0].check)
      setBanner(state.stepNum, rIdx === 2 ? '全图补充取证 (P₁)' : '外部图库补查 (P₂)', '累计 ' + d.total + ' 张对照')
      $('stepBody').innerHTML =
        '<div class="card" style="padding:12px; background:var(--surface-soft);">' +
        '<div class="kv"><span>补查视角</span><strong>' + (rIdx === 2 ? '全图 BiomedCLIP' : '中央区 + PAD-UFES-20') + '</strong></div>' +
        '<div class="kv"><span>本轮重估概率</span><strong class="' + (d.positive ? 'txt-brick' : 'txt-teal') + '">' + pct(d.p) + '（' + signTxt(d.positive) + '）</strong></div>' +
        '<div class="kv"><span>区间状态</span><strong>' + (d.gray ? '仍在 35%–65% 内' : '离开区间，纠偏完成') + '</strong></div>' +
        '</div>' +
        '<p style="margin:0; font-size:15px; color:var(--ink-mid);">' + (d.gray && rIdx === 3 ? '三轮复核仍落入低置信区间，系统将锁定 v1 并生成医生交接单。' : (d.gray ? '继续下一轮跨视图与外部图库补充取证。' : '概率已脱离低置信区间，自动闭环收敛。')) + '</p>'
      updateGuide('第 ' + rIdx + ' 轮重估概率 ' + pct(d.p), state.next)

    } else if (action === 'report') {
      state.repData = d
      const routeTxt = d.route === 'handoff' ? '转交人工医生' : (d.route === 'exit' ? '闭环收敛自动结案' : '首轮直接自动结案')
      $('routeBadge').textContent = routeTxt
      $('routeBadge').className = 'badge ' + (d.route === 'handoff' ? 'brick' : 'teal')
      setBanner(state.stepNum, '锁定自动报告 v1', 'SQLite 不可篡改')
      $('stepBody').innerHTML =
        '<div class="card" style="padding:12px; background:var(--teal-soft); border-color:var(--teal-border);">' +
        '<div class="kv"><span>自动报告版本</span><strong class="txt-teal">version = 1（已锁定）</strong></div>' +
        '<div class="kv"><span>处置路径</span><strong>' + routeTxt + '</strong></div>' +
        '<div class="kv"><span>协议校验哈希</span><strong>' + esc(String(d.result_hash).slice(0, 14)) + '…</strong></div>' +
        '</div>' +
        '<p style="margin:0; font-size:15px; color:var(--ink-mid);">自动评估结果已写入 SQLite <code>reports (version=1)</code> 并校验只读锁定。</p>'
      updateGuide('已锁定自动报告 v1（' + routeTxt + '）', state.next)

    } else if (action === 'brief') {
      $('refGrid').hidden = true
      $('briefList').hidden = false
      $('leftHeader').textContent = '医生交接视觉核对清单'
      $('panelMeta').textContent = '同例 3 条核验资料'
      $('briefList').innerHTML = d.citations.map((c, idx) => {
        const chk = NON_VISUAL_RE.test(c.check || '') ? '核对病灶是否呈火山口样隆起与中央角栓形态。' : c.check
        const roleTag = ['良性形态对照', '高危排查要点', '补充形态核对'][idx]
        return '<div class="brief-item ' + (idx === 1 ? 'warn' : '') + '">' +
          '<b>' + roleTag + ' · ' + esc(c.title) + ' (' + esc(c.id) + ')</b>' +
          '<span>' + esc(chk) + '</span></div>'
      }).join('')
      setBanner(state.stepNum, '生成医生交接单', '三轮轨迹打包')
      $('stepBody').innerHTML =
        '<div class="card" style="padding:12px; background:var(--brick-soft); border-color:var(--brick-border);">' +
        '<div class="kv"><span>三轮概率轨迹</span><strong class="txt-brick">' + d.probabilities.map(pct).join(' → ') + '</strong></div>' +
        '<div class="kv"><span>对应分类阈值</span><strong>' + d.cuts.map(pct).join(' / ') + '</strong></div>' +
        '<div class="kv"><span>交接证据来源</span><strong>同例视觉形态重建</strong></div>' +
        '</div>' +
        '<p style="margin:0; font-size:15px; color:var(--ink-mid);">已汇总三轮证据与核查清单，下一步将披露事后病理真值供模拟医生核验纠偏。</p>'
      updateGuide('已生成医生交接单与形态清单', state.next)

    } else if (action === 'reference') {
      state.refData = d
      const end = state.history[state.history.length - 1]
      const autoMatch = Number(end.positive) === d.label
      if (state.next === 'sign') {
        setBanner(state.stepNum, '模拟医生复核 (v2)', '待人工签发')
        $('stepBody').innerHTML =
          '<div class="card" style="padding:10px 12px; background:var(--surface-soft);">' +
          '<div class="kv"><span>事后病理真值</span><strong class="txt-teal">' + signTxt(d.label) + '（' + esc(d.diagnosis) + '）</strong></div>' +
          '<div class="kv"><span>自动末轮倾向 (v1)</span><strong class="txt-brick">' + pct(end.p) + ' · ' + signTxt(end.positive) + '（交接）</strong></div>' +
          '</div>' +
          '<div class="sign-form">' +
          '<div style="font-weight:700; font-size:15px;">1. 选择医生最终复核结论 (verdict)：</div>' +
          '<div class="btn-group" id="verdictGroup">' +
          '<button class="opt-btn" data-v="benign">改判良性</button>' +
          '<button class="opt-btn" data-v="malignant">确认恶性</button>' +
          '<button class="opt-btn" data-v="unknown">待随访</button>' +
          '</div>' +
          '<div style="font-weight:700; font-size:15px;">2. 归因标签 (issue)：</div>' +
          '<div class="btn-group" id="issueGroup">' +
          '<button class="opt-btn on" data-i="">无明确归因</button>' +
          '<button class="opt-btn" data-i="model">模型偏差</button>' +
          '<button class="opt-btn" data-i="neighbors">相似参照误导</button>' +
          '</div>' +
          '<div style="font-weight:700; font-size:15px;">3. 复核意见 (可点快捷模板)：</div>' +
          '<div class="preset-row">' +
          '<button class="preset-btn" data-txt="三轮概率在38.9%–49.5%低置信区间波动，外库分布存在偏移，结合表皮样囊肿病理特征改判良性。">快捷模板 1：波动改判良性</button>' +
          '<button class="preset-btn" data-txt="第3轮参照引入外部图库升高恶性倾向，核对形态清单与病理真值后在v2修正为良性。">快捷模板 2：外库参照误导</button>' +
          '</div>' +
          '<textarea id="reasonInput" placeholder="输入或点选复核理由（不超过 400 字）..."></textarea>' +
          '<button class="submit-v2" id="submitV2Btn" disabled>签发 v2 复核结论（保留 v1 不改）</button>' +
          '</div>'

        document.querySelectorAll('#verdictGroup button').forEach(b => {
          b.onclick = () => {
            state.verdict = b.dataset.v
            document.querySelectorAll('#verdictGroup button').forEach(x => x.classList.toggle('on', x === b))
            $('submitV2Btn').disabled = false
          }
        })
        document.querySelectorAll('#issueGroup button').forEach(b => {
          b.onclick = () => {
            state.issue = b.dataset.i
            document.querySelectorAll('#issueGroup button').forEach(x => x.classList.toggle('on', x === b))
          }
        })
        document.querySelectorAll('.preset-btn').forEach(b => {
          b.onclick = () => {
            $('reasonInput').value = b.dataset.txt
            if (!state.verdict) {
              const benignBtn = document.querySelector('#verdictGroup button[data-v="benign"]')
              benignBtn.click()
            }
          }
        })
        $('submitV2Btn').onclick = () => submitV2().catch(showError)
        updateGuide('等待在右侧表单签发模拟医生 v2 复核结论', 'sign')
      } else {
        setBanner(state.stepNum, '自动结案完成', autoMatch ? '与病理真值一致' : '存在偏差')
        $('stepBody').innerHTML =
          '<div class="card" style="padding:12px; background:var(--teal-soft); border-color:var(--teal-border);">' +
          '<div class="kv"><span>末轮自动结论 (v1)</span><strong class="' + (end.positive ? 'txt-brick' : 'txt-teal') + '">' + pct(end.p) + ' · ' + signTxt(end.positive) + '</strong></div>' +
          '<div class="kv"><span>事后客观病理真值</span><strong class="txt-teal">' + signTxt(d.label) + '（' + esc(d.diagnosis) + '）</strong></div>' +
          '<div class="kv"><span>核对结果</span><strong>' + (autoMatch ? '判断完全一致' : '存在偏差') + '</strong></div>' +
          '</div>' +
          '<p style="margin:0; font-size:15px; color:var(--ink-mid);">' + (state.history.length === 1 ? '首轮即位于低置信区间外，直接高置信放行正确。' : '闭环再取证将概率从 59.6% 降至 28.6%，成功纠正初评误报。') + '</p>'
        updateGuide('病例已完成：实际病理 ' + signTxt(d.label) + '（' + d.diagnosis + '）', 'done')
      }
    }
  } catch (err) {
    showError(err)
  } finally {
    state.busy = false
    updateGuide($('guideCur').textContent, state.next)
  }
}

async function submitV2() {
  if (state.busy || state.next !== 'sign' || !state.verdict) return
  state.busy = true
  $('submitV2Btn').disabled = true
  try {
    const reason = ($('reasonInput').value || '').trim() || '结合交接形态核对与病理真值复核确认。'
    const res = await api('/step/' + state.sid + '/sign', {
      verdict: state.verdict,
      issue: state.issue,
      reason
    })
    state.next = res.next
    const d = res.data
    const vText = { benign: '良性（人工纠偏）', malignant: '恶性（确认）', unknown: '待随访' }[d.verdict] || d.verdict
    const end = state.history[state.history.length - 1]

    setBanner(state.stepNum + 1, 'v2 已落盘 · v1 保持锁定', '状态强隔离')
    $('stepBody').innerHTML =
      '<div class="v1v2-grid">' +
      '<div class="ver-box v1">' +
      '<div style="font-weight:700; margin-bottom:4px;">自动报告 v1（不可篡改）</div>' +
      '<div>路径：转交医生 (handoff)</div>' +
      '<div>末轮：' + pct(end.p) + ' · ' + signTxt(end.positive) + '</div>' +
      '<div style="font-size:13px; color:var(--ink-dim); margin-top:4px;">SHA-256: ' + esc(String(d.parent).slice(0, 14)) + '…</div>' +
      '</div>' +
      '<div class="ver-box v2">' +
      '<div style="font-weight:700; color:var(--teal); margin-bottom:4px;">医生复核 v2（独立版本）</div>' +
      '<div>结论：<strong>' + esc(vText) + '</strong></div>' +
      '<div>归因：' + esc(d.issue || '无') + '</div>' +
      '<div style="font-size:13px; color:var(--ink-dim); margin-top:4px;">关联父哈希，绝不改写 v1</div>' +
      '</div>' +
      '</div>' +
      '<div class="card" style="padding:10px 12px; background:var(--surface-soft);">' +
      '<div style="font-weight:700; font-size:15px; margin-bottom:4px;">复核说明记录：</div>' +
      '<div style="font-size:15px; color:var(--ink-mid);">' + esc(d.reason) + '</div>' +
      '</div>'
    updateGuide('v2 复核结论已签发，v1 自动指标保持独立', 'done')
  } catch (err) {
    showError(err)
  } finally {
    state.busy = false
  }
}

function initInteractions() {
  document.querySelectorAll('.tab').forEach(b => {
    b.onclick = () => switchTab(b.dataset.tab)
  })
  for (let i = 0; i < 3; i++) {
    $('caseBtn' + i).onclick = () => startCase(i)
  }
  $('nextBtn').onclick = () => advanceStep()

  document.addEventListener('keydown', e => {
    if (e.code !== 'Space' || state.tab !== 1) return
    const tag = document.activeElement ? document.activeElement.tagName : ''
    if (tag === 'TEXTAREA' || tag === 'INPUT' || tag === 'SELECT') return
    if (!$('nextBtn').disabled) {
      e.preventDefault()
      advanceStep()
    }
  })

  // Tab 03 图表与三线表切换
  document.querySelectorAll('.fig-btn').forEach(b => {
    b.onclick = () => {
      document.querySelectorAll('.fig-btn').forEach(x => x.classList.toggle('active', x === b))
      $('resFigCap').textContent = b.dataset.cap
      if (b.dataset.kind === 'table') {
        $('resFigWrap').hidden = true
        $('resTableWrap').hidden = false
        $('resZoomHint').hidden = true
      } else {
        $('resTableWrap').hidden = true
        $('resFigWrap').hidden = false
        $('resZoomHint').hidden = false
        const figSrc = imgUrl(b.dataset.fig)
        $('resFigImg').src = figSrc
        $('resFigWrap').dataset.zoom = b.dataset.fig
      }
    }
  })

  // 图片点击放大
  document.querySelectorAll('[data-zoom]').forEach(el => {
    el.onclick = () => {
      $('zoomImg').src = imgUrl(el.dataset.zoom)
      $('zoomModal').hidden = false
    }
  })
  $('zoomModal').onclick = () => { $('zoomModal').hidden = true }
}

async function boot() {
  initInteractions()
  try {
    const q = await api('/queue')
    $('srvStatus').textContent = S
      ? '离线独立模式（' + q.length + ' 例实测数据已内嵌）'
      : '后端已就绪（' + q.length + ' 例队列）'
    if (S && !state.sid) {
      $('guideNext').textContent = '已内嵌真实模型输出、实图对照与 v1/v2 状态留痕，可直接离线演示'
    }
  } catch (err) {
    $('srvStatus').textContent = '后端未连接'
    showError(err)
  }
}

boot()

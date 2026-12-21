# SkinGuard 视频生成与工程交接

2026-12-17 · BME1322 · 供接手本机工程的组员或 AI 使用

**从仓库 `SkinGuard_latest_phase9` 开始。** 接手时先定画面版本，再运行第 2 节预检，按第 3 节生成一条新录制。两条线路都在同一套本地后端上跑，结果和分流相同。录屏过程中零次联网模型请求。不要把旧 `project/video.mp4` 当成第五版。

## 1　先认成片和源工程

| 使用场景 | 核对过的成片 | 工作台连续实录 | 写入入口 |
|---|---|---:|---|
| 授权本机查看，展示原图和对照图 | [第五版原片](SkinGuard_latest_phase9/submission_v5/project/video.mp4)，177.16 秒，4429 帧 | 106.76 秒 | [record.py](SkinGuard_latest_phase9/scripts/film5/record.py) → [demo_finish.py](SkinGuard_latest_phase9/scripts/film5/demo_finish.py) |
| 课程候选，隐藏原图，以真实的模型输出和相似度作图 | [课程数值版](SkinGuard_latest_phase9/.runtime/video/revision5/course17_take1/film.mp4)，177.04 秒，4426 帧 | 106.64 秒 | [course_record.py](SkinGuard_latest_phase9/.runtime/experiments/p0_neighbor_scan_20261217/media/course_record.py) → [course_finish.py](SkinGuard_latest_phase9/.runtime/experiments/p0_neighbor_scan_20261217/media/course_finish.py) |

[原片质检](SkinGuard_latest_phase9/submission_v5/project/video_checks.json) · [数值版质检](SkinGuard_latest_phase9/.runtime/video/revision5/course17_take1/course_checks.json) · [数值版资源请求检查](SkinGuard_latest_phase9/.runtime/video/revision5/course17_take1/privacy.json) · [五折与三例证据](SkinGuard_latest_phase9/submission_v5/project/evidence.md) · [可编辑流程图](SkinGuard_latest_phase9/submission_v5/project/workflow.svg)

原片 SHA-256 为 `75d4703c009edc80403cb61ad3b53e797286565625604449a80fa1b7933a6dc8`。数值版为 `dd528005523d81af7400c819cfbb5f526d312596b7d29a82c7c9991ac5abd347`。复录后的时间与哈希会变，必须以新一条的质检为准。原片母版目录为 `.runtime/video/revision5/take01`，数值版为同级 `course17_take1`。

[Stanford DDI 使用协议](https://ddi-dataset.github.io/)第 4 条要求分发数据前取得书面许可。含照片的母版、截图、试录、请求账本、病例明细留在授权环境。数值版的浏览器只收到图表，后台仍在本机读取授权图像并核对特征。该版实测 31 个图表、0 次病例图片请求。两版都用本地中文合成语音。课程任务书第 6.1 节写“人声讲解”，组内如决定用真人录音，按第 5 节替换语音。

## 2　同机预检

以下 PowerShell 块按顺序执行。`medsam2` 为 Python 3.12.13，负责服务、数据、音视频及质检。`try` 为 Python 3.14.4，带 Playwright 1.60.0，负责无头 Chrome。录制不需要打开旧网页或手动起服务。预检只读，不安装依赖，不读取密钥。

```powershell
Set-Location -LiteralPath '<COURSE_ROOT>\SkinGuard_latest_phase9'
$backend = 'E:\anaconda\envs\medsam2\python.exe'
$browser = 'E:\anaconda\envs\try\python.exe'
$env:PYTHONPATH = 'src'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$studio = '.runtime/video/revision5'
$media = '.runtime/experiments/p0_neighbor_scan_20261217/media'
$mode = 'course'
& $backend -B -X utf8 handoff_20261217/check_video_inputs.py --mode $mode --browser $browser
if ($LASTEXITCODE -ne 0) { throw '预检未通过，请先恢复所需输入' }
& $backend -B -X utf8 scripts/film5/verify5.py course17_take1
if ($LASTEXITCODE -ne 0) { throw '历史实录与回执未通过核验' }
```

需要含图工作台时，在预检前把 `$mode` 设为 `'photo'`，历史核验参数改为 `take01`。预检检查文件、5 个关键哈希、35 段语音、运行环境和 Chrome。`verify5.py` 再查真实模型回执、会话数据库和反馈隔离，其打印的请求次数是历史统计。整个过程使用 `-B`，不要用 `-O` 跳过断言。

### 必需输入与只读边界

| 位置（仓库相对路径） | 内容和依赖关系 |
|---|---|
| `.runtime/phase11/` | `features.json/npz`、`local/cv4/archive.json`、实验划分及校准参数。图像处理和病例索引在 `src/skinguard/phase11_*.py`。 |
| `.runtime/video/revision4/` | `visual_bound.json`、`sealed_paths42.json`、`guard42.json`、`optical.json`、`ddi_bio.*`、`pad_bio.*`、`analysis.json`、`joined_eval.json`、历史文字回执、`opening.jpg` 及哈希。数值版重绘也会导入共用图形模块并校验片头资产。 |
| `.runtime/video/revision5/` | `normal_paths.json`、`initial_text.json`、`requests.sqlite`、请求清单、`local_brief.json`、`voice_Melo/`、`graphics/` 及各次独立录制。 |
| `scripts/film3/`、`scripts/film4/`、`scripts/film5/`、`web/mark.svg` | 共用肤色、核验、检索、路由、界面、配音、合成和图标。第五版固定使用 `scripts/film4/clinical.json` 的 30 卡，回放已受哈希约束。 |
| `$media` | 数值版的 `course_cards.js`、`course_record.py`、`course_graphics.py`、`course_finish.py` 和单独的 `graphics/`。这些文件属于视频源工程，不能按缓存清掉。 |
| 仓库之外的授权数据 | `D:\大三上\医学统计与数据分析\project\ddi_data` 的元数据与 `Files_files` 目录，旁边 `PAD-UFES-20` 的元数据与原始 ZIP。全程只读。 |

仅克隆 Git 仓库通常缺少 `.runtime`、本地原数据和模型回执。缺失时记录文件名，向原工程持有人取回获准副本。禁止编造回执、跳过校验或自行重发模型请求。接手时也不要批量清理目录。

## 3　生成一条新实录并合成

沿用第 2 节变量。`$mode` 决定分支，默认不显示病例照片。以下四步依次执行，任何一步异常即停止。全部输出留在新目录中。

```powershell
$suffix = Get-Date -Format 'yyyyMMdd_HHmmss'
if ($mode -eq 'course') {
    $take = 'course17_' + $suffix
    $capture = "$media/course_record.py"
} elseif ($mode -eq 'photo') {
    $take = 'photo_' + $suffix
    $capture = 'scripts/film5/record.py'
} else { throw 'mode 应为 course 或 photo' }
$folder = Join-Path $studio $take
if (Test-Path -LiteralPath $folder) { throw '录制目录已存在，请换一个名字' }
& $browser -B -X utf8 $capture --take $take --backend $backend
if ($LASTEXITCODE -ne 0) { throw '请查新目录的 trace.json 或 interrupted.png' }
& $backend -B -X utf8 scripts/film5/verify5.py $take
if ($LASTEXITCODE -ne 0) { throw '证据不一致，停止合成' }
& $backend -B -X utf8 scripts/film5/timing.py $take
if ($LASTEXITCODE -ne 0) { throw '请核对旁白锚点' }
if ($mode -eq 'course') {
    & $backend -B -X utf8 "$media/course_finish.py" $take
    if ($LASTEXITCODE -ne 0) { throw '数值版合成或质检失败' }
    $check = 'course_checks.json'
} else {
    & $backend -B -X utf8 scripts/film5/demo_finish.py --take $take
    if ($LASTEXITCODE -ne 0) { throw '原片合成失败' }
    & $backend -B -X utf8 scripts/film5/demo_check.py --take $take
    if ($LASTEXITCODE -ne 0) { throw '原片质检失败' }
    $check = 'checks.json'
}
$movie = Join-Path $folder 'film.mp4'
$qa = Get-Content -LiteralPath (Join-Path $folder $check) -Raw -Encoding UTF8 | ConvertFrom-Json
if ((Get-FileHash -LiteralPath $movie -Algorithm SHA256).Hash -ne $qa.sha256) { throw '成片与质检不匹配' }
$qa | Select-Object seconds,continuous_recording_seconds,frames,minimum_ssim,cues,true_peak_dbtp,loudness_lufs
Get-Item -LiteralPath $movie
```

录制由 Playwright 启动临时本机服务并自动点击，Chrome 只访问本机随机端口。每条录制有独立的 `review_cv4` 数据库。`live.webm` 是真实的一段连续画面，`trace.json` 记录事件、路由和反馈。合成把 `intro.mp4`、`live.webm`、`outro.mp4` 顺次拼接，按画面变化校正事件时间，将 `narration.wav` 混入并烧录 `captions.ass`，同时写出 `narration.srt` 和 `timeline.json`。质检重读全部音视频，比较每帧，核对三次切换、字幕行和音频。`--probe` 仅作排版探针，无法作为正式 take 合成。

## 4　工程入口和故事顺序

1. **片头 20.40 秒**。门诊使用场景、肤色对视觉对比的影响、工具流程。SVG 使用真文字，排版和颜色在 [demo_graphics.py](SkinGuard_latest_phase9/scripts/film5/demo_graphics.py)，数值版覆盖片头和片尾部分句子。
2. **实录约 107 秒**。`screen.html` 和 `desk.css` 管布局，`run.js` 呈现每步结论，`record.py` 负责点击、等待及事件标记。`service.py` 调用 `live5.py`，从冻结特征重算分数、取参照、核验文字回执和报告。工作台有三份自动报告 v1，第三例另有一份教学模拟医生 v2。
3. **片尾 50 秒**。首轮混淆矩阵、123 例灰区的补查、20 例文字试验、准确率和分组差距、恶性漏判与后续方案。图表读 `revision4/analysis.json` 和 `revision5/initial_text.json`，请同时核对画面中手写数字和口播。

| 同为 cv4 视觉主流程 | 自动分数 | 最终画面应呈现 |
|---|---|---|
| 甲 · DDI_289 | 69.1% | 初评直接结束，判恶性，病理相符 |
| 乙 · DDI_140 | 57.7% → 39.4% → 28.6% | 两次补查后改判良性，病理相符 |
| 丙 · DDI_479 | 38.8% → 38.9% → 49.5% | 三轮仍在灰区，末轮偏恶性。系统移交，模拟医生据病理改判良性 |

**保留这几条事实。** 初评的四张参照供对照与选文，P₀ 来自四路视觉输出和组别校准。补查用新的 DDI、PAD 近邻相似度差。35%–65% 两端都包含，只决定补查。分类阈值为开发集锁定值。20 例的真实文字试验中仅 2 例改变辅助分。丙的这次交接回复未通过核验，程序用同例历史核验过的 D01、S04、A05 顺序和当前证据重建摘要。不要把演示改写成现场联网 LLM 成功。对外数值版只显示甲、乙、丙。

## 5　接手改片时改哪里

| 需求 | 可编辑源与联动 |
|---|---|
| 改一句旁白 | [demo_narration.py](SkinGuard_latest_phase9/scripts/film5/demo_narration.py) 中 `INTRO / LIVE / OUTRO`。`\|` 表示字幕换行，末项可写专供 TTS 朗读的读音。`LIVE` 行由事件名加秒偏移定位。勿只改导出的 SRT，画面字幕由 ASS 烧录。 |
| 调整配音 | [demo_voice.py](SkinGuard_latest_phase9/scripts/film5/demo_voice.py) 读取 `.runtime/video/vendor` 的 sherpa-onnx 和 `neural/vits-melo-tts-zh_en`，还校验 `neural/melo.tar.bz2`。可只合成改动的句号 ID。真人录音同样按 ID 命名，单声道、16 位 PCM WAV，用新版本独立语音目录，并同步更改音源声明。 |
| 改流程节奏 | 先改 `record.py` 中等待时长与 `mark` 锚点，同步检查 `demo_narration.py`、`demo_finish.py`、`demo_check.py` 的切换点。改变界面几何位置时，帧对齐所用的像素区域也要重新定位。 |
| 改案例、模型、阈值或知识库 | 开新实验版本，先冻结同一折的真实路径与匹配回执，再更新画面、讲稿、统计和校验。新卡改变检索或提示后，旧回执只适用旧输入。不得改掉哈希断言来复用。 |
| 流程图 | [flowchart_recorded.py](SkinGuard_latest_phase9/scripts/film5/flowchart_recorded.py) 产出 A3 PDF、SVG、PNG 到 `.runtime/video/revision5/verified_diagram`。`--preview` 只做预览。交付复制另做。 |

**改稿、语音与画面生成命令只在独立编辑版本运行。** 这些入口会写共享素材，正式复录若沿用素材直接跳过本段。编辑版本应复制工程源并调整其统一的 `STUDIO` 输出位置，同时保留原输入的路径和只读哈希。改动 `demo_graphics.py` 的输出位置时同步调整 `demo_finish.py` 的素材读取位置，数值版使用自己的 `$media/graphics`。

```powershell
$ff = & $backend -B -X utf8 -c "import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())"
& $backend -B -X utf8 scripts/film5/demo_narration.py
& $backend -B -X utf8 scripts/film5/demo_voice.py a5 a6
& $browser -B -X utf8 scripts/film5/demo_graphics.py --preview --ffmpeg $ff
& $browser -B -X utf8 scripts/film5/demo_graphics.py --part both --ffmpeg $ff
& $browser -B -X utf8 "$media/course_graphics.py" --part both --ffmpeg $ff
& $browser -B -X utf8 scripts/film5/flowchart_recorded.py --preview
```

上面的 `a5 a6` 是只改两句的例子，去掉句号 ID 将重做全部语音。按实际画面类型选择一条正式图形生成命令。字幕每行最多 16 个非空白字符，每句最多两行、每秒不超过 6 字符。单句需要提速超过 1.22 倍时，先压缩原稿再合成。`timing.py` 的感叹号用于提前提示读速。

## 6　交付前检查和失败处理

- 1920×1080，25 fps，H.264 + AAC 48 kHz，MP4，总时长 ≤180 秒，真实实录 ≥30 秒。片头与片尾共 70.40 秒，实录最多 109.60 秒。当前两版各只余约 3 秒。
- 质检检查实录上方 1920×912 区域，逐帧 SSIM 最低值要超过 0.975。另查字幕画面、声音、案件切换和医生反馈。人工抽看第一例工具链、第二例补查、第三例转交及片尾统计。
- `trace.json` 报错时先定位失败的真实工具。输入缺失查绝对路径和哈希，Chrome 失败查 `try` 与本机浏览器，图形合成失败查 `master.log`。复录使用新名字，保留失败现场。不要对历史 take 执行合成，原片脚本有覆盖参数，数值版也会在检查前重写音轨和时间轴。
- 数值版使用 `course_finish.py <take> --only-check` 可重新检查既有成片，仍会写质检日志，需保护原档。不要给数值版执行原片的 `demo_check.py --deliver`。不要把 `trace.json`、SQLite、原始照片、病例清单、密钥或探针截图装入课程包。
- 校验通过后只将选定的 `film.mp4` 作为新候选目录的 `project/video.mp4`，配套保存同一次的质检和字幕，复制后复核哈希。已有成片留存。没有成员确认和授权时不上传或覆盖正式提交。

下一位接手者回报时列明用的画面版本、录制名、输入是否变更、成片路径与哈希、时长、连续实录、模型调用次数和核验结果。

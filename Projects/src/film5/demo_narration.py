"""Chinese narration script. '|' is a line break, and the optional last field is the TTS reading."""
from pathlib import Path
import json
import re

STUDIO = Path(__file__).resolve().parents[2] / ".runtime" / "video" / "revision5"
# Scene, anchor (seconds within a graphic, or the click/event name in the real recording),
# line break aware captions, optionally explicit Mandarin pronunciation for speech synthesis.
HEAD = 20.40
ENDING = 50.00
INTRO = [
    ("q1", .23, "皮肤科医生看一张照片，|要判断病变更像良性还是恶性。"),
    ("q2", 5.72, "除了颜色和纹理，|周围的肤色也会影响视觉对比。"),
    ("s1", 10.74, "我们的复核智能体分析图像，|提取肤色特征，检索相似病例。"),
    ("s2", 16.06, "它根据每轮结果，|选择结束、补查或转交医生。"),
]
LIVE = [
    ("a1","queue",.10,"先看第一例。"),
    ("a2","open289",.07,"两个模型分别分析原图和增强图，|系统得到四路判断。"),
    ("a3","tone289",.06,"系统测量照片外围的颜色，|结合图像特征估计肤色。"),
    ("a4","refs289",.08,"系统从训练库找出相似病例，|良性、恶性各两张。"),
    ("a5","blend289",.06,"初评时，系统融合四路判断，|参照图供对比。"),
    ("a6","knowledge289",.06,"系统检索本地医学资料。|这里回放 LLM 的文字评阅。","系统检索本地医学资料。这里回放大语言模型的文字评阅。"),
    ("a7","knowledge289",5.14,"通过核验的文字意见，|只占初评辅助分的 2%。","通过核验的文字意见，只占初评辅助分的百分之二。"),
    ("a8","first289",.05,"校准后，恶性概率为 69.1%。","校准后，恶性概率为百分之六十九点一。"),
    ("a9","first289",3.95,"35% 到 65% 是补查灰区。","百分之三十五到百分之六十五是补查灰区。"),
    ("a10","report289",.97,"这例直接判为恶性，|与病理一致。"),
    ("b1","pick140",.41,"第二例的初评结果是 57.7%。|分数在灰区，系统自动补查。","第二例的初评结果是百分之五十七点七。分数在灰区，系统自动补查。"),
    ("b2","round2_140",.04,"系统用医学图像模型分析全图，|再查四张参照，结果仍在灰区。"),
    ("b3","round3_140",.04,"系统再看中央区域，加入外部参照，|分数降到 28.6%。","系统再看中央区域，加入外部参照，分数降到百分之二十八点六。"),
    ("b4","report140",.24,"病理是皮赘。|系统纠正了误报。"),
    ("c1","pick479",.35,"第三例的文字意见是中性。|视觉概率落入灰区，系统补查。"),
    ("c2","round2_479",.06,"系统在训练库里找到的|最相似病例是良性。"),

    ("c4","round3_479",.05,"在外部图库，恶性参照更相似。|三轮都在灰区。"),
    ("c5","report479",.12,"系统转交医生。|这次的交接摘要没通过校验。"),
    ("c6","report479",4.92,"系统复用 LLM 上次为同一病例|选出的三条资料，在本地重建摘要。","系统复用大语言模型上次为同一病例选出的三条资料，在本地重建摘要。"),
    ("c7","review",.09,"现在模拟医生查看病理记录。"),
    ("c8","written",.25,"模型三次都倾向恶性，|病理记录显示，这是表皮样囊肿。"),
    ("c9","saved",.08,"模拟医生改判为良性。"),
]
OUTRO = [
    ("r1", .18, "五折验证共 651 例。|系统在初评后直接完成 528 例。","五折验证共六百五十一例。系统在初评后直接完成五百二十八例。"),
    ("r2", 6.48, "这部分准确率为 82.2%，|有 77 例恶性被判成良性。","这部分准确率为百分之八十二点二，有七十七例恶性被判成良性。"),
    ("r3", 13.15, "同样的 123 例疑难病例里，|离开灰区的从 18 例增至 72 例。","同样的一百二十三例疑难病例里，离开灰区的从十八例增至七十二例。"),
    ("r4", 19.52, "其中 52 例判对，|准确率提高到 72.2%。","其中五十二例判对，准确率提高到百分之七十二点二。"),
    ("r5",24.79,"另外，20 例试用文字评阅，|其中 2 例的初评辅助分有调整。","另外，二十例试用文字评阅，其中两例的初评辅助分有调整。"),
    ("f1",30.85,"相比单个模型，视觉流程的|准确率提高了 4.3 个百分点。","相比单个模型，视觉流程的准确率提高了四点三个百分点。"),
    ("f2", 36.02, "三个肤色组的准确率差距，|缩小到 6.5 个百分点。","三个肤色组的准确率差距，缩小到六点五个百分点。"),
    ("f3", 40.99, "但离开灰区的病例中，|恶性漏判从 1 例增到 11 例。","但离开灰区的病例中，恶性漏判从一例增到十一例。"),
    ("f4", 45.94, "下一步，我们会优先复核|从恶性改判良性的病例。"),
]


def cues():
    for part, rows in (("intro", INTRO), ("live", LIVE), ("outro", OUTRO)):
        for row in rows:
            index = 3 if part == "live" else 2
            caption = row[index]
            text = row[index+1] if len(row) > index + 1 else caption.replace("|", "")
            yield dict(id=row[0], part=part, anchor=row[1], offset=row[2] if index == 3 else 0,
                       caption=caption.replace("|", "\n"), text=text)


if __name__ == "__main__":
    STUDIO.mkdir(parents=True, exist_ok=True)
    rows = list(cues())
    items = [dict(id=r["id"], text=r["text"]) for r in rows]
    for r in rows:
        for line in r["caption"].splitlines():
            if len(line.replace(" ", "")) > 16:
                print("Check wraps:", r["id"], line)
    (STUDIO / "lines.json").write_text(json.dumps(items, indent=2, ensure_ascii=False), "utf8")
    print("Speech", len(items), sum(len(re.sub(r"\W", "", x["text"])) for x in items))

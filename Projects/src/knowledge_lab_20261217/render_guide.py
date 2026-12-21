from __future__ import annotations
import csv
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

BASE = Path(__file__).resolve().parent
OUT = BASE / "guide.md"


def read_psv(name: str) -> list[dict[str, str]]:
    with (BASE / name).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="|"))
    if not rows or any(not all(value for value in row.values()) for row in rows):
        raise ValueError(f"Incomplete records in {name}")
    return rows


def anchor(condition_id: str) -> str:
    return f"d{condition_id}"


def citation(source_id: str, sources: dict[str, dict[str, str]]) -> str:
    item = sources[source_id]
    if urlsplit(item["url"]).scheme != "https":
        raise ValueError(f"Non-HTTPS source {source_id}")
    # Each title links directly to its original page. No source text is copied here.
    return f"[{item['title']} ({item['source']})]({item['url']})"


def main() -> None:
    conditions = read_psv("conditions.psv")
    comparisons = read_psv("contrasts.psv")
    sources = json.loads((BASE / "sources.json").read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in conditions}
    if len(by_id) != 78 or len(comparisons) != 18 or len(sources) != 93:
        raise ValueError("Unexpected knowledge base counts")

    lines = [
        "# 皮肤病变离线证据索引",
        "",
        "本索引把常见皮肤表现、需要区分的线索和待核实信息整理成可浏览目录。它用于课程演示和证据检索，不提供诊断结论。每条资料都链接到原始公开页面或论文摘要。",
        "",
        "## 快速导航",
        "",
        "- [18 个表现对照主题](#表现对照主题)",
        "- [78 个病种、亚型与宽泛标签](#条目索引)",
        "- [使用边界](#使用边界)",
        "",
        "## 表现对照主题",
        "",
        "下列主题从相似外观出发列出可比较的可能性。它们用于提示查看差异和补问信息，不能把相似外观直接当作诊断。",
        "",
    ]

    linked_citations = 0
    for group in comparisons:
        lines.extend([f"### {group['id']} · {group['title']}", "", "可比较条目"])
        for condition_id in group["cases"].split():
            item = by_id[condition_id]
            lines.append(f"- [{item['name']}](#{anchor(condition_id)})")
        lines.extend(["", f"**如何区分**　{group['compare']}", "", f"**还需核实**　{group['question']}", "", "**相关原文与资料**"])
        source_ids: list[str] = []
        for condition_id in group["cases"].split():
            source_ids.extend(by_id[condition_id]["sources"].split())
        for source_id in dict.fromkeys(source_ids):
            lines.append(f"- {citation(source_id, sources)}")
            linked_citations += 1
        lines.append("")

    lines.extend([
        "## 条目索引",
        "",
        "每个条目都提供可见表现、区分重点和待核实信息。相似表现可以重叠，条目不能替代面诊、皮肤镜检查或病理检查。",
        "",
    ])
    for item in conditions:
        condition_id = item["id"]
        lines.extend([
            f"<a id=\"{anchor(condition_id)}\"></a>",
            f"### {item['name']}",
            "",
            f"**范围**　{item['scope']}　　**索引号**　D{condition_id}",
            "",
            f"**可见表现**　{item['appearance']}",
            "",
            f"**区分重点**　{item['distinguish']}",
            "",
            f"**需核实信息**　{item['verify']}",
            "",
            "**相关条目**",
        ])
        for other_id in item["compare"].split():
            other = by_id[other_id]
            lines.append(f"- [{other['name']}](#{anchor(other_id)})")
        lines.extend(["", "**原文与资料**"])
        for source_id in item["sources"].split():
            lines.append(f"- {citation(source_id, sources)}")
            linked_citations += 1
        lines.append("")

    lines.extend([
        "## 参考来源目录",
        "",
        "每项均链接到来源的公开原始页面或论文记录。",
        "",
    ])
    for source_id, source in sources.items():
        lines.append(f"- {citation(source_id, sources)}　登记日期 {source['accessed']}")
    lines.append("")

    lines.extend([
        "## 使用边界",
        "",
        "- 文字描述是公开资料的中文归纳，原始页面可能更新，具体适用性需由专业人员结合病史、检查和病理判断。",
        "- 图像相似度、颜色或纹理等统计量只能帮助组织检索线索，不能单独确认病种或排除恶性病变。",
        "- 本库没有患者个体诊疗建议，也不输出自动诊断。未知输入应保留为未匹配。",
        "- 本索引不复制来源页面的长段原文。请通过紧随条目的链接查看出版方或作者的完整内容。",
        "",
    ])
    text = "\n".join(lines)
    if len({sources[key]["url"] for key in sources}) != 93 or text.count("https://") < 93 or text.count('<a id="d') != 78:
        raise ValueError("Rendered guide is missing citations or anchors")
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {OUT.name}: {len(conditions)} entries, {len(comparisons)} comparison themes, {len(sources)} sources, {linked_citations} citation links")


if __name__ == "__main__":
    main()

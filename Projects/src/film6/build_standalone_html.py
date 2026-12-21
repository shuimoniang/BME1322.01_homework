"""Bundle interactive6.html + interactive6.js + live station6 data into a standalone offline HTML."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FINAL_ROOT = ROOT.parent
OUT_HTML = FINAL_ROOT / "SkinGuard_V6_演示工作台.html"
TMP_DB = ROOT / ".runtime" / "video" / "revision6" / "standalone_build.sqlite"


def to_data_uri(raw: bytes) -> str:
    mime = "image/png" if raw.startswith(b"\x89PNG\r\n\x1a\n") else "image/jpeg"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def main() -> None:
    TMP_DB.parent.mkdir(parents=True, exist_ok=True)
    if TMP_DB.exists():
        TMP_DB.unlink()

    os.environ["SG6_DB"] = str(TMP_DB)
    sys.path[:0] = [str(ROOT / "src"), str(HERE)]

    import station6
    from fastapi.testclient import TestClient

    images: dict[str, str] = {}
    cases: dict[str, dict] = {}

    with TestClient(station6.APP) as client:
        r_queue = client.get("/queue")
        r_queue.raise_for_status()
        queue_data = r_queue.json()

        r_agg = client.get("/aggregates")
        r_agg.raise_for_status()
        agg_data = r_agg.json()

        for slot in (0, 1, 2):
            rb = client.post("/begin", json={"mode": "photo", "slot": slot})
            rb.raise_for_status()
            begin_data = rb.json()
            sid = begin_data["sid"]
            nxt = begin_data["next"]

            ri0 = client.get(f"/image/{sid}/0")
            ri0.raise_for_status()
            images[f"/image/{sid}/0"] = to_data_uri(ri0.content)

            flow: list[dict] = []
            v1_hash = ""
            fetched_pos = {0}

            while nxt not in ("sign", "done"):
                rs = client.post(f"/step/{sid}/{nxt}", json={})
                rs.raise_for_status()
                step_data = rs.json()
                flow.append({"action": nxt, "response": step_data})

                if nxt == "first":
                    for pos in range(1, 5):
                        if pos not in fetched_pos:
                            rp = client.get(f"/image/{sid}/{pos}")
                            rp.raise_for_status()
                            images[f"/image/{sid}/{pos}"] = to_data_uri(rp.content)
                            fetched_pos.add(pos)
                elif nxt == "extra":
                    total = int(step_data["data"]["total"])
                    for pos in range(total - 3, total + 1):
                        if pos not in fetched_pos:
                            rp = client.get(f"/image/{sid}/{pos}")
                            rp.raise_for_status()
                            images[f"/image/{sid}/{pos}"] = to_data_uri(rp.content)
                            fetched_pos.add(pos)
                elif nxt == "report":
                    encoded = station6.encode(step_data["data"])
                    v1_hash = hashlib.sha256(encoded.encode("utf-8")).hexdigest()

                nxt = step_data["next"]

            cases[str(slot)] = {
                "begin": begin_data,
                "flow": flow,
                "v1_hash": v1_hash,
            }

    fig_dir = ROOT / "submission_v6" / "project" / "figures"
    for fig_name in (
        "fig1_architecture.png",
        "fig2_baseline_comparison.png",
        "fig3_closed_loop_flow.png",
        "fig4_case_trajectories.png",
    ):
        fig_path = fig_dir / fig_name
        assert fig_path.is_file(), f"Missing figure: {fig_path}"
        images[f"/figures/{fig_name}"] = to_data_uri(fig_path.read_bytes())

    bundle = {
        "queue": queue_data,
        "aggregates": agg_data,
        "cases": cases,
        "images": images,
    }
    bundle_json = json.dumps(bundle, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    html_txt = (HERE / "interactive6.html").read_text(encoding="utf-8")
    js_txt = (HERE / "interactive6.js").read_text(encoding="utf-8").replace("</script>", "<\\/script>")

    for fig_name in (
        "fig1_architecture.png",
        "fig2_baseline_comparison.png",
        "fig3_closed_loop_flow.png",
        "fig4_case_trajectories.png",
    ):
        key = f"/figures/{fig_name}"
        html_txt = html_txt.replace(f'src="{key}"', f'src="{images[key]}"')

    marker = '<script src="/interactive.js"></script>'
    assert marker in html_txt, "Missing interactive.js script tag"
    inline_scripts = (
        f"<script>window.__SG_STANDALONE__={bundle_json};</script>\n"
        f"<script>\n{js_txt}\n</script>"
    )
    out_txt = html_txt.replace(marker, inline_scripts)
    OUT_HTML.write_text(out_txt, encoding="utf-8")

    if TMP_DB.exists():
        TMP_DB.unlink()

    print(f"Built standalone HTML: {OUT_HTML} ({OUT_HTML.stat().st_size} bytes, {len(images)} embedded images)")


if __name__ == "__main__":
    main()

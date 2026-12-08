"""A table of every request in the "גבר גבר" tab, by date, as a PDF (and a JPEG of the same table).

    python3 tools/gever_report.py [out.pdf]       default: ~/Documents/בקשות גבר גבר של כרמית.pdf

Reads the gever collection like gever.py does (Ori's gcloud token), lays the table out as HTML in
Hebrew, and prints it with Chromium through Playwright. Asked for by Ori on 8/12/2026.
"""
import asyncio
import html
import pathlib
import sys
from datetime import datetime, timezone, timedelta

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import gever  # noqa: E402

ISRAEL = timezone(timedelta(hours=2))
WHO = {"orimosenzon@gmail.com": "אורי", "carmitconsari@gmail.com": "כרמית"}
STATUS = {"new": "חדש", "working": "בעבודה", "done": "בוצע", "question": "שאלה"}


def when(iso):
    if not iso:
        return ""
    t = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(ISRAEL)
    return t.strftime("%d/%m/%Y"), t.strftime("%H:%M")


def esc(text):
    return html.escape(text or "").replace("\n", "<br>")


def page(rows):
    by_id = {g["id"]: g for g in rows}
    body = []
    for n, g in enumerate(rows, 1):
        day, hour = when(g.get("created"))
        who = WHO.get(g.get("by"), g.get("by") or "")
        follow = by_id.get(g.get("followUp")) if g.get("followUp") else None
        text = esc(g.get("text"))
        if g.get("image"):
            text += '<div class="tag">📷 צורף צילום מסך</div>'
        if follow:
            text = f'<div class="tag">המשך לבקשה מ-{when(follow.get("created"))[0]}</div>' + text
        reply = esc(g.get("reply"))
        rday = when(g.get("replied"))
        if rday:
            reply += f'<div class="tag">נענה ב-{rday[0]} {rday[1]}</div>'
        body.append(f"""<tr>
      <td class="n">{n}</td>
      <td class="when">{day}<br><span class="hour">{hour}</span></td>
      <td class="who">{who}</td>
      <td class="text">{text}</td>
      <td class="status s-{g.get('status')}">{STATUS.get(g.get('status'), g.get('status'))}</td>
      <td class="reply">{reply}</td>
    </tr>""")
    made = datetime.now(ISRAEL).strftime("%d/%m/%Y %H:%M")
    return f"""<!doctype html><html lang="he" dir="rtl"><head><meta charset="utf-8">
<style>
  @page {{ size: A4; margin: 14mm 12mm; }}
  body {{ font-family: Rubik, "Noto Sans Hebrew", sans-serif; color: #222; margin: 0; }}
  h1 {{ margin: 0 0 4px; font-size: 22px; }}
  .sub {{ margin: 0 0 14px; color: #666; font-size: 12.5px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; line-height: 1.45; }}
  th {{ background: #1f3a5f; color: #fff; font-weight: 600; padding: 7px 8px; text-align: right; font-size: 12px; }}
  td {{ padding: 7px 8px; vertical-align: top; border-bottom: 1px solid #d9d9d9; }}
  tr:nth-child(even) td {{ background: #f6f7fa; }}
  td.n {{ color: #999; width: 18px; }}
  td.when {{ white-space: nowrap; width: 70px; font-weight: 600; }}
  .hour {{ color: #777; font-weight: 400; }}
  td.who {{ width: 44px; font-weight: 600; }}
  td.text {{ width: 38%; }}
  td.status {{ width: 44px; white-space: nowrap; font-weight: 600; }}
  .s-done {{ color: #1b7f3b; }} .s-question {{ color: #b26a00; }} .s-new, .s-working {{ color: #1f3a5f; }}
  td.reply {{ color: #444; font-size: 10.5px; }}
  .tag {{ display: inline-block; margin: 3px 0 0; padding: 1px 7px; border-radius: 9px; background: #e9eef6; color: #1f3a5f; font-size: 10px; }}
  tr {{ break-inside: avoid; }}
</style></head><body>
<h1>גבר גבר: הבקשות של כרמית</h1>
<p class="sub">כל הבקשות בלשונית "גבר גבר" של אפליקציית החידות, לפי תאריך. {len(rows)} בקשות. הופק {made}.</p>
<table><thead><tr><th></th><th>תאריך</th><th>מי</th><th>הבקשה</th><th>מצב</th><th>מה נעשה (התשובה של קלוד)</th></tr></thead>
<tbody>{''.join(body)}</tbody></table>
</body></html>"""


async def render(doc, pdf_path, jpeg_path):
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        pg = await browser.new_page(viewport={"width": 1100, "height": 800}, device_scale_factor=2)
        await pg.set_content(doc)
        await pg.wait_for_timeout(300)
        await pg.pdf(path=str(pdf_path), format="A4", print_background=True)
        await pg.screenshot(path=str(jpeg_path), full_page=True, type="jpeg", quality=88)
        await browser.close()


def main():
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path.home() / "Documents" / "בקשות גבר גבר של כרמית.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = gever.load_all()
    jpeg = out.with_suffix(".jpg")
    asyncio.run(render(page(rows), out, jpeg))
    print(f"{len(rows)} requests -> {out}\n{jpeg}")


if __name__ == "__main__":
    main()

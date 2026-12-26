"""Builds the downloadable report: one HTML file that opens in any browser and prints to PDF."""
import base64
import io
from datetime import date
from html import escape

STYLE = """body{font:16px/1.5 system-ui,sans-serif;max-width:800px;margin:2rem auto;padding:0 1rem;color:#1a1a1a}
img{width:48%;margin-right:1%}table{border-collapse:collapse;width:100%}td{border:1px solid #ccc;padding:.4rem .6rem}
.box{border:2px solid #b45309;padding:.8rem 1rem;margin:1rem 0}section{white-space:pre-wrap;break-inside:avoid}"""


def image_tag(image, alt):
    data = io.BytesIO()
    image.save(data, "PNG")
    return f'<img alt="{alt}" src="data:image/png;base64,{base64.b64encode(data.getvalue()).decode()}">'


def build_html(photo, heatmap, facts, documents):
    rows = {k.replace("_", " ").capitalize(): v for k, v in facts.items() if k not in ("history", "next_step")}
    rows["Trusted"] = "Yes" if facts["trusted"] else "No, treat as ungraded"
    rows["Photo problems"] = ", ".join(facts["photo_problems"]) or "None found"
    rows |= facts["history"]
    table = "".join(f"<tr><td>{escape(str(k))}</td><td>{escape(str(v))}</td></tr>" for k, v in rows.items())
    texts = "".join(f"<h2>{escape(name)}</h2><section>{escape(text)}</section>" for name, text in documents.items())
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Retina photo report</title>
<style>{STYLE}</style></head><body><h1>Retina photo report</h1><p>{date.today():%d %B %Y}</p>
<div class="box"><b>Student project, not a medical device. This is not a diagnosis.</b><br>{escape(facts['next_step'])}</div>
{image_tag(photo, "Retina photo")}{image_tag(heatmap, "Heatmap")}
<h2>Measured result</h2><table>{table}</table>{texts}</body></html>"""

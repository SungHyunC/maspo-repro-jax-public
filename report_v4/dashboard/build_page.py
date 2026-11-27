"""Inline dash_data.json into template.html -> index.html (one self-contained page)."""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
data = json.dumps(json.load(open(os.path.join(H, "dash_data.json"))), ensure_ascii=False).replace("</", "<\\/")
page = open(os.path.join(H, "template.html")).read().replace("/*__DATA__*/", data)
open(os.path.join(H, "index.html"), "w").write(page)
print("index.html", len(page), "bytes")

"""A4 PDF of the explainer (user 11-17: "pdf로도 제작해줘 깔끔하게"), from out_white/index.html (build_explainer.py first).
WeasyPrint does not apply the page's stylesheet to inline SVG and has no light-dark(), so this resolves every var(--x) to its
colour, turns the SVG classes of the PPO/SPO plot into attributes, gives SVG text an explicit fill, and adds print CSS:
cover page, table of contents with page numbers, one section per page, no breaks inside figures, equations or boxes,
Noto Sans CJK KR (WeasyPrint breaks Korean words with word-break: keep-all, so it is reset).
usage: <python with weasyprint> report_v4/explainer/build_pdf.py [out.pdf]"""
import os
import re
import sys

import weasyprint

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "out_white", "index.html")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "MA-SPO_재현연구_해설.pdf")

PRINT_CSS = """
@page{size:A4;margin:20mm 17mm 20mm 17mm;
  @top-left{content:"MA-SPO 공중전 강화학습 재현 연구 해설";font:8.5pt "Noto Sans CJK KR";color:#6b7480}
  @top-right{content:string(sec);font:8.5pt "Noto Sans CJK KR";color:#6b7480}
  @bottom-center{content:counter(page) " / " counter(pages);font:8.5pt "Noto Sans CJK KR";color:#6b7480}}
@page cover{margin:16mm 16mm 16mm 16mm;@top-left{content:none}@top-right{content:none}@bottom-center{content:none}}
html{font-size:10pt}
body{font-family:"Noto Sans CJK KR",sans-serif;font-size:10pt;line-height:1.62;word-break:normal;overflow:visible;background:#fff;color:#141a22}
p,li{max-width:none;orphans:2;widows:2}
.top{page:cover;background:#e2edf7;padding:14mm 12mm 12mm;margin:0;min-height:257mm}
.topin{display:block}
h1{font-size:25pt;line-height:1.15;margin:0 0 10pt}
.lede{font-size:11pt}
.facts{display:flex;flex-wrap:wrap;gap:6pt;margin-top:10pt}
.facts div{flex:1 1 30%;padding:6pt 8pt}
.facts b{font-size:14pt}
.facts span{font-size:8.5pt}
.hero{display:flex;gap:8pt;margin-top:12pt}
.hero figure{flex:2;padding:6pt;overflow:visible}
.hero figure:last-child{flex:1}
.hero svg{min-width:0!important;width:100%}
.hero figcaption{font-size:8.5pt}
.covermeta{margin:12pt 0 0;font-size:9pt;color:#4d5866;page:cover}
nav.toc,script{display:none}
.ptoc{break-before:page;padding:0}
.ptoc h2{font-size:18pt;margin:0 0 10pt}
.ptoc table{font-size:9.4pt;margin:0;width:100%}
.ptoc td{border-bottom:0.5pt dotted #c7cdd4;padding:4.2pt 4pt;vertical-align:top}
.ptoc td.l{width:46mm;font-weight:700}
.ptoc td.l a{color:#1d5bc4;text-decoration:none}
.ptoc td.t{color:#141a22}
.ptoc td.pn{width:10mm;text-align:right;white-space:nowrap}
.ptoc a.pg{color:#4d5866;text-decoration:none}
.ptoc a.pg::after{content:target-counter(attr(href), page)}
main{max-width:none;padding:0;margin:0}
section{break-before:page;border-top:0;margin-top:0;padding-top:0}
h2{font-size:17pt;line-height:1.3;margin:0 0 8pt;break-after:avoid}
h2 small{font-size:10pt;margin-bottom:3pt;string-set:sec content(text)}
h3{font-size:12.5pt;margin:16pt 0 5pt;break-after:avoid}
h4{font-size:11pt;margin:12pt 0 4pt;break-after:avoid}
table{font-size:8.6pt;margin:4pt 0 10pt;table-layout:auto}
th,td{padding:3.5pt 5pt}
tr{break-inside:avoid}
caption{font-size:9pt}
tr.hl td{background:#e8eff9}
tr.pp td{background:#fbecea}
.scroll{overflow:visible}
.plate{break-inside:avoid;margin:8pt 0 12pt}
.plate .scroll{padding:4pt;border-color:#d5dbe2}
.plate img{max-width:100%;max-height:150mm;width:auto}
figcaption{font-size:8.6pt;max-width:none}
figure.dg{break-inside:avoid;overflow:visible}
figure.dg svg{min-width:0!important;max-width:100%;width:100%}
.eqb{break-inside:avoid;padding:6pt 10pt;margin:8pt 0 12pt}
.eq svg{max-width:100%;height:auto}
.eqnote{font-size:9.2pt}
.why,.easy{break-inside:avoid;max-width:none;padding:8pt 11pt;margin:9pt 0}
.rows{break-inside:avoid}
.legend{break-after:avoid}
.easy+ul,.legend+.rows{break-before:avoid}
.row,.axis{grid-template-columns:30mm 1fr 22mm;font-size:8.8pt}
.heat{font-size:9pt}
footer{border-top:0.5pt solid #d5dbe2;padding:8pt 0 0;font-size:8.5pt}
code{font-size:8.5pt}
"""


def css_vars(page):
    root = re.search(r":root\{([^}]*)\}", page).group(1)
    return dict(re.findall(r"--([\w-]+):([^;]+)", root))


def main():
    page = open(SRC, encoding="utf-8").read()
    v = css_vars(page)
    for _ in range(3):                                     # nested var() in values
        page = re.sub(r"var\(--([\w-]+)\)", lambda m: v.get(m.group(1), "#141a22"), page)
    page = re.sub(r"color-mix\([^()]*\([^()]*\)[^()]*\)|color-mix\([^()]*\)", "#eef2f6", page)
    page = re.sub(r"<script>.*?</script>", "", page, flags=re.S)
    page = re.sub(r'<link[^>]+fonts\.(googleapis|gstatic)[^>]*>', "", page)
    page = page.replace("fill:currentColor", "fill:#141a22")
    # PPO/SPO plot: classes -> attributes (the SVG renderer ignores the page's stylesheet)
    for cls, attrs in {"grid": 'stroke="#d5dbe2" stroke-width="1"', "trust": 'stroke="#4d5866" stroke-dasharray="4 4"',
                       "ppo": 'fill="none" stroke="#c8372a" stroke-width="2.5"',
                       "spo": 'fill="none" stroke="#1d5bc4" stroke-width="2.5"',
                       "tick": 'font-size="13" fill="#4d5866"'}.items():
        page = page.replace(f'class="{cls}"', attrs)
    page = page.replace('class="lab ppo-t"', 'font-size="14" font-weight="600" fill="#c8372a"')
    page = page.replace('class="lab spo-t"', 'font-size="14" font-weight="600" fill="#1d5bc4"')
    page = page.replace('class="cone" ', "")
    # every SVG <text> without its own colour gets the ink colour and the Korean font
    page = re.sub(r"<text(?![^>]*\bfill=)(?![^>]*style=\"fill)", '<text fill="#141a22"', page)
    page = page.replace("<text ", '<text font-family="Noto Sans CJK KR" ')
    # table of contents (page numbers by target-counter)
    secs = re.findall(r'<section id="([^"]+)">\s*<h2><small>([^<]*)</small>([^<]*)</h2>', page)
    toc = ['<div class="ptoc"><h2>목차</h2><table>']
    for sid, lab, title in secs:
        toc.append(f'<tr><td class="l"><a href="#{sid}">{lab}</a></td><td class="t">{title}</td>'
                   f'<td class="pn"><a class="pg" href="#{sid}"></a></td></tr>')
    toc.append("</table></div>")
    page = page.replace("</header>", '<p class="covermeta">2026년 11월 24일 기준. 숫자는 모두 실험 결과 파일에서 읽었고, '
                        '진행 중인 실험의 수치는 시드가 늘면 바뀔 수 있다.</p></header>', 1)
    page = page.replace("<main>", "<main>" + "".join(toc), 1)
    page = page.replace("</style>", PRINT_CSS + "</style>", 1)
    doc = weasyprint.HTML(string=page, base_url=os.path.join(HERE, "out_white") + "/")
    doc.write_pdf(OUT)
    print(OUT, os.path.getsize(OUT) // 1024, "KB,", len(secs), "sections")


if __name__ == "__main__":
    main()

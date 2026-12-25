"""Render the project summary and actual plot files as a local, script-free reading guide."""
from pathlib import Path
from html import escape
import re
import csv
import os
import json

ROOT=Path(__file__).resolve().parents[2]
TARGET=ROOT/'docs/RESULTS.html'
GROUPS=[
    ['nominal_peaks','normal_seed_contrasts','risk_cost_local'],
    ['cost_gap_comparison','grid_cap_comparison','ieee33_summary'],
    ['Figure_N11_stress_grid_difference'],
    ['market_gap_and_rejections','coverage'],
    ['Figure_R2_EV_event_model_comparison','Figure_R2_EV_event_reliability'],
    ['synchronized_replay/Figure_R06_Synchronized_Replay','native_2020/Figure_R06_Synchronized_Replay'],
    ['fault_completion','noise_and_gas','receipt_replay'],
    [],
]
LABELS=['Operating results','AC screening','Stress','Market','EV forecasts','Calendars','Delivery','Checks']
STYLE="""
*{box-sizing:border-box} body{margin:0;background:#f3f6f5;color:#173242;font:16px/1.62 system-ui,Arial,sans-serif}
main,header>div,nav>div{max-width:1110px;padding:0 28px;margin:auto}
header{background:#103443;color:white;padding:44px 0 32px;border-bottom:5px solid #2ca48f}
header p{max-width:900px;color:#e1f0ed}h1,h2{line-height:1.2;letter-spacing:-.025em}
h1{font-size:clamp(30px,4.5vw,45px);margin:16px 0 20px}h2{font-size:27px;margin:0 0 18px}
small{letter-spacing:.14em;text-transform:uppercase;color:#a0e5d6;font-weight:700}
nav{background:white;border-bottom:1px solid #c9d9d6}nav>div,.links{display:flex;gap:9px 18px;flex-wrap:wrap;padding-top:15px;padding-bottom:15px}
nav a{font-size:14px;text-decoration:none}a{font-weight:600;color:#006656;text-underline-offset:3px}a:focus,a:hover{color:#ad4d20}
section{margin:25px 0;background:white;padding:32px 38px;border:1px solid #d8e4e2;border-radius:6px}
p{margin:12px 0;max-width:95ch}.scroll{overflow-x:auto;margin:20px 0}table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse;font-size:15px}
td,th{border-bottom:1px solid #d5e1e0;text-align:right;padding:10px 12px}td:first-child,th:first-child{text-align:left}
th{color:white;background:#205166;line-height:1.3}tbody tr:nth-child(even){background:#f2f7f6}
.links{font-size:14px;border-top:1px solid #dbe5e3;margin:22px 0 0}
.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,290px),1fr));gap:14px}
figure{margin:4px 0;border:1px solid #d8e4e2;padding:8px}img{display:block;width:100%;height:220px;object-fit:contain}
figure:only-child img{height:auto;max-height:460px}figcaption{border-top:1px solid #dbe5e3;font-size:12px;padding:8px;overflow-wrap:anywhere}
footer{font-size:14px;padding:10px 0 40px}strong{color:#084d5b}
@media(max-width:680px){main,header>div,nav>div{padding-left:12px;padding-right:12px}section{padding:22px 14px}td,th{padding:7px}}
@media print{header,main,section,body{padding:0;background:white;color:black}section{border:0;break-before:page}nav,footer{display:none}
header p,small,th{color:black}figure,tr{break-inside:avoid}a{text-decoration:none;color:#174d56}}
"""


def rel(name):
    target=ROOT/name
    if not target.is_file():
        raise FileNotFoundError(target)
    return escape(os.path.relpath(target,TARGET.parent).replace(os.sep,'/'),quote=True)


def link(m):
    text,path=m.groups()
    url=escape(path,quote=True) if path.startswith('https://') else rel(path)
    return f'<a href="{url}">{escape(text)}</a>'


def write_table(block):
    records=[r.strip('|').split('|') for r in block.splitlines()]
    def row(r,tag):
        return '<tr>'+''.join(f'<{tag}>{escape(v.strip())}</{tag}>' for v in r)+'</tr>'
    return ('<div class="scroll"><table><thead>'+row(records[0],'th')+'</thead><tbody>'+
            ''.join(row(r,'td') for r in records[2:])+'</tbody></table></div>')


def main():
    raw=(ROOT/'UPDATED_RESULTS.md').read_text(encoding='utf-8').strip()
    if 'STRESS_RESULTS' in raw or 'TEST_RESULTS' in raw:
        raise ValueError('summary incomplete')
    lead,*sections=raw.split('\n## ')
    heading,*paragraphs=lead.strip().split('\n\n')
    pictures=list(csv.DictReader((ROOT/'results_targeted/integrity/plot_index.csv').open(encoding='utf-8')))
    out=['<!doctype html><html lang="en"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>SVTChain | Experiment results</title><style>'+STYLE+'</style>',
        '<header id="top"><div><small>Research record &nbsp; / &nbsp; 17 December 2026</small>',
        '<h1>'+escape(heading.strip('# '))+'</h1>',
        ''.join('<p>'+escape(p)+'</p>' for p in paragraphs),'</div></header><nav><div>',
        ''.join(f'<a href="#s{i}">{title}</a>' for i,title in enumerate(LABELS)),'</div></nav><main>']
    for i,(section,images) in enumerate(zip(sections,GROUPS,strict=True)):
        title,*blocks=section.strip().split('\n\n')
        out.append(f'<section id="s{i}"><h2>'+escape(title)+'</h2>')
        for b in blocks:
            if b.startswith('|'):
                out.append(write_table(b))
            elif b.startswith('['):
                out.append('<div class="links">'+''.join(link(m) for m in re.finditer(
                    r'\[([^\]]+)\]\(([^)]+)\)',b))+'</div>')
            else:
                out.append('<p>'+escape(b)+'</p>')
        if images:
            out.append('<div class="gallery">')
        for name in images:
            matches=[x for x in pictures if x['path'].endswith('/'+name+'.png')]
            if len(matches)!=1:
                raise ValueError(name)
            data=matches[0]
            src=rel(data['path'])
            caption=escape(name.replace('_',' ').replace('/',' • '))
            altpdf=(' · <a href="'+rel(data['companion_pdf'])+'">PDF</a>') if data['companion_pdf'] else ''
            out.append(f'<figure><a href="{src}"><img loading="lazy" src="{src}" alt="{caption}"></a>'
                       f'<figcaption><a href="{src}">{caption}</a>{altpdf}</figcaption></figure>')
        if images:
            out.append('</div>')
        out.append('</section>')
    out.append('<footer><a href="#top">Back to the top</a> &nbsp; All project evidence links open local files.</footer></main></html>')
    TARGET.write_text('\n'.join(out),encoding='utf-8')
    print('Created docs/RESULTS.html and validated local links',len(sections),'sections',sum(map(len,GROUPS)),'illustrations')


if __name__=='__main__':
    main()

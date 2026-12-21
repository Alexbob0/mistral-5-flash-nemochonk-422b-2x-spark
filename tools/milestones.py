"""Generate the three comparisons on the landing pages from archived counters."""
import csv
from html import escape
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def read(file):
    with (ROOT / 'results' / file).open() as f:
        return list(csv.DictReader(f))


def comparisons():
    rows = read('prefill.csv')
    def prefill(version):
        selected = [r for r in rows if r['version'] == version]
        assert len(selected) == 11 and sum(int(r['input_tokens']) for r in selected) == 117379
        assert all(int(r['cached_tokens']) == 0 for r in selected)
        return sum(float(r['prefill_s']) for r in selected)

    groups = read('q26/groups.csv')
    def batch(name):
        g = [r for r in groups if r['group'] == name]
        assert len(g) == 4 and len({r['group_s'] for r in g}) == 1
        assert all(r['input'] == '25242' and r['passed'] == '1' for r in g)
        return float(g[0]['group_s'])

    sessions = read('q45/sessions.csv')
    def restored(version):
        g = [r for r in sessions if r['version'] == version and r['phase'] == 'first']
        assert len(g) == len({r['project'] for r in g}) == 10
        return sum(r['cached'] == r['prompt'] for r in g)

    return [(prefill('P5.2'), prefill('P24')),
            (batch('split-7000-fork0-stage0'), batch('split-7001-fork1-stage0')),
            (restored('Q44'), restored('Q45'))]


def draw(fr):
    ink, dim, line, orange = '#fff9ef', '#b1bdcc', '#303c4e', '#ff9356'
    def tr(en, french):
        return french if fr else en
    def number(x):
        return f'{x:.2f}'.replace('.', ',' if fr else '.')
    def label(x, y, value, size, color=ink, bold=False, align='start', mono=False):
        font = 'DejaVu Sans Mono,monospace' if mono else 'DejaVu Sans,sans-serif'
        out.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                   f'font-family="{font}" font-weight="{700 if bold else 400}" fill="{color}">{escape(value)}</text>')
    def rect(x, y, w, h, fill, r=0):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')
    title = tr('Mistral 5 Flash on two GB10s', 'Mistral 5 Flash sur deux GB10')
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900" role="img" aria-labelledby="title">',
           f'<title id="title">{title}</title>',
           '<defs><pattern id="vents" width="8" height="7" patternUnits="userSpaceOnUse"><circle cx="4" cy="3" r="2.1" fill="#141e2e"/></pattern></defs>']
    rect(0,0,1600,900,'#101722')
    rect(65,49,32,8,orange)
    label(113,61,'TENSORFOLD   /   422B A24B   /   TP2',24,orange,True,mono=True)
    label(61,144,title,62,bold=True)
    label(67,196,tr('Two ASUS Ascent GX10 systems connected over RoCE','Deux ASUS Ascent GX10 reliés en RoCE'),31,dim)
    # Two linked GB10 systems, with separate top panels and perforated fronts.
    for x in (1160,1363):
        out.append(f'<path d="M{x} 117 l34 -33 h158 l-34 33Z" fill="#515f74"/>')
        out.append(f'<path d="M{x+158} 117 l34 -33 v67 l-34 33Z" fill="#2e3a4b"/>')
        rect(x,117,158,67,'#8493a7',5)
        rect(x+7,124,144,53,'url(#vents)',3)
        rect(x+129,130,16,6,orange,2)
    out.append('<path d="M1239 184v19h203v-19" fill="none" stroke="#ff9356" stroke-width="4"/>')
    data = comparisons()
    descriptions = [
        (tr('Cold prefill','Préremplissage'),tr('11 prompts  ·  117,379 tokens','11 requêtes  ·  117 379 tokens'),('P5.2','P24')),
        (tr('Prefix sharing','Préfixe partagé'),tr('Q26  ·  4 × 25,242 tokens','Q26  ·  4 × 25 242 tokens'),tr(('Off','On'),('Sans','Avec'))),
        (tr('Full restores','Reprises complètes'),tr('First pass after restart','Premier passage après relance'),('Q44','Q45'))]
    for i, ((a,b), (heading, detail, tags)) in enumerate(zip(data, descriptions)):
        y = 241 + 190*i
        rect(66,y,1468,2,line)
        label(66,y+84,heading,37,bold=True)
        label(67,y+128,detail,25,dim)
        for j, v in enumerate([a,b]):
            cy = y+65+61*j
            label(625,cy+9,tags[j],26,ink,True,'end',True)
            color = orange if j else '#8095b3'
            if i == 2:
                for k in range(10):
                    rect(653+k*57,cy-16,50,32,color if k<v else line,4)
                value = f'{v}/10'
            else:
                rect(653,cy-15,round(563*v/a),30,color,4)
                value = number(v)+' s'
            label(1378,cy+9,value,26,ink,False,'end',True)
        big = number(a/b)+'×' if i < 2 else '+'+str(b-a)
        label(1538,y+108,big,38,orange,True,'end')
    rect(66,811,1468,2,line)
    label(66,863,tr('Separate tests  ·  One run per setting  ·  Q45 saves active prompts before shutdown',
                    'Tests distincts  ·  Un essai par réglage  ·  Q45 sauvegarde les préfixes avant arrêt'),24,dim)
    out.append('</svg>')
    return '\n'.join(out)+'\n'


if __name__ == '__main__':
    for fr in (False, True):
        dest = ROOT / '.github' / ('milestones.fr.svg' if fr else 'milestones.svg')
        if '--write' in sys.argv:
            dest.write_text(draw(fr))
        assert dest.read_text() == draw(fr), dest
    print('Milestones checked', comparisons())

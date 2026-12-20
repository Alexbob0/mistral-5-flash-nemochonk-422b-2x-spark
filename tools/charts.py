"""Generate bilingual SVGs from the checked-in measurements using only Python."""
import argparse
from contextlib import redirect_stdout
from html import escape
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".github"
WHITE, MUTED, TEAL, GOLD, BLUE = "#f3f6fa", "#b8c6d6", "#68e1c4", "#ffba74", "#92bfff"
GRID = "#2c3b4e"


def read(path):
    return json.loads((ROOT / "results" / path).read_text())


class Plot:
    def __init__(self, fr, height, title, note, tag):
        self.fr = fr
        self.height = height
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{height}" viewBox="0 0 1040 {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(note)}</desc>',
            f'<rect width="1040" height="{height}" rx="18" fill="#101925"/>',
            '<g font-family="DejaVu Sans, Arial, sans-serif">',
        ]
        self.text(32, 48, title, 30, bold=True)
        self.text(1008, 46, tag, 18, TEAL, "end", True)
        self.text(32, 83, note, 19, MUTED)
        self.line(32, 105, 1008, 105)

    def text(self, x, y, value, size=21, color=WHITE, align="start", bold=False):
        self.items.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                          f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(value))}</text>')

    def line(self, x, y, x2, y2, color=GRID, width=1):
        self.items.append(f'<path d="M{x} {y}L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')

    def rect(self, x, y, w, h, color, radius=4):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{color}"/>')

    def dot(self, x, y, color):
        self.items.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{color}"/>')

    def number(self, value, digits=0):
        s = f"{value:,.{digits}f}"
        return s.replace(",", " ").replace(".", ",") if self.fr else s

    def finish(self):
        return "\n".join(self.items + ["</g></svg>", ""])


def prefill(fr):
    data = {x["name"]: x for x in read("p25/7d.json")["results"]}
    p = Plot(fr, 363, "Préremplissage P25" if fr else "P25 prefill",
             "Moteur chaud, sans préfixe réutilisé · Deux créneaux · MTP local" if fr else
             "Warm engine, zero prefix hits · Two resident slots · Local MTP", "7d   /   2 × GB10")
    for x, en, loc, anchor in [(32, "Clients", "Clients", "start"), (245, "Input tokens", "Entrée", "end"),
                               (282, "Input tok/s", "Tokens/s en entrée", "start"),
                               (1008, "First token", "Premier token", "end")]:
        p.text(x, 140, loc if fr else en, 18, MUTED, anchor)
    for i, key in enumerate(("cold_prefill_12k", "cold_prefill_20k", "cold4_long")):
        row = data[key]
        assert row["cached"] == 0
        y = 185 + 55 * i
        p.text(32, y, len(row["hashes"]), 23, bold=True)
        p.text(245, y, p.number(row["prompt"]), 23, align="end")
        length = round(row["pf_tps"] * .178)
        p.rect(282, y-20, length, 22, TEAL)
        p.text(295+length, y, p.number(row["pf_tps"]), 23, TEAL, bold=True)
        p.text(1008, y, p.number(row["ttft_avg"], 2)+" s", 23, align="end")
    p.text(32, 338, "Entrées cumulées par lot · Délai moyen avant le premier token" if fr else
           "Total input tokens across clients · Mean time to first token, including queueing", 18, MUTED)
    return p.finish()


def history(scores, fr=False):
    versions = ["P5.2", "P6 V3", "P8", "P9", "P12", "P14 large", "P18 small", "P20", "P23", "P24"]
    p = Plot(fr, 390, "Historique du préremplissage" if fr else "Prefill history",
             "11 entrées identiques · 117 379 tokens · Aucun préfixe réutilisé" if fr else
             "Same 11 prompts · 117,379 input tokens · Zero prefix hits", "P5.2 → P24   /   tok/s")
    p.text(32, 143, "Ancien modèle quantifié" if fr else "Earlier local quant", 19, BLUE, bold=True)
    p.text(1008, 143, "MiaAI Lab EXL3", 19, GOLD, "end", True)
    p.line(811, 119, 811, 367)
    for i, v in enumerate(versions):
        x = 70 + 99*i + (8 if i >= 8 else 0)
        h = round(scores[v]*.092)
        color = BLUE if i < 8 else GOLD
        p.rect(x-28, 334-h, 56, h, color)
        p.text(x, 323-h, p.number(scores[v]), 21, WHITE, "middle", True)
        p.text(x, 365, v.replace("large", "L").replace("small", "S"), 18, color, "middle", True)
    return p.finish()


def http_rates():
    rows = read("p25/7d.json")["results"]
    rates = {}
    for mode in ("greedy", "sample"):
        rates[mode] = []
        for clients in (1, 2):
            subset = [r for r in rows if r["name"].startswith(f"c{clients}_{mode}_")]
            assert len(subset) * clients == 4 and sum(r["gen"] for r in subset) == 512
            rates[mode].append(512 / sum(r["wall"] for r in subset))
    return rates


def clients(fr):
    p = Plot(fr, 384, "Débit HTTP cumulé" if fr else "Aggregate HTTP throughput",
             "Quatre réponses de 128 tokens · File, préremplissage et génération inclus" if fr else
             "Four 128-token replies · Includes queueing, prefill and generation", "P25 7d   /   tok/s")
    for i, (mode, values) in enumerate(http_rates().items()):
        y = 156 + i*112
        title = ("Glouton" if fr else "Greedy") if mode == "greedy" else ("Échantillonnage" if fr else "Sampled")
        p.text(32, y+15, title, 21, bold=True)
        for j, v in enumerate(values):
            color = TEAL if j else BLUE
            yy = y+36*j
            p.text(334, yy, ["1 client", "2 clients"][j], 19, color, "end")
            width = round(v*10)
            p.rect(356, yy-18, width, 20, color)
            p.text(370+width, yy, p.number(v, 2), 21, color, bold=True)
    p.text(32, 358, "512 tokens par mesure · Un passage par configuration · Avant le correctif de graine" if fr else
           "512 output tokens per setting · One pass per configuration · Before the seed fix", 18, MUTED)
    return p.finish()


def policy(fr):
    report = read("p25/pairs.json")["summary"]
    p = Plot(fr, 436, "Plafond de profondeur MTP" if fr else "MTP draft depth cap",
             "Décodage glouton sur préfixe en cache · 4 paires par tâche · 127 tokens par réponse" if fr else
             "Cached greedy decode · Four pairs per task · 127 timed tokens per reply", "P25   /   tok/s")
    p.text(32, 144, "Médianes" if fr else "Medians", 18, MUTED)
    for x, label, c in [(832, "Sans plafond" if fr else "Default", TEAL), (1006, "Avec plafond" if fr else "Capped", GOLD)]:
        p.text(x, 144, label, 18, c, "end", True)
    for tick in range(35, 61, 5):
        x = 225+18*(tick-35)
        p.line(x, 158, x, 327)
        p.text(x, 144, tick, 17, MUTED, "middle")
    names = ["Français", "Anglais", "Python", "Copie de code"] if fr else ["French", "English", "Python", "Code copy"]
    for i, key in enumerate(("fr", "en", "code", "copy")):
        y = 185 + 44*i
        p.text(32, y, names[i])
        for j, (mode, color) in enumerate([("off", TEAL), ("on", GOLD)]):
            rate = report[key][mode]
            yy = y-16+j*16
            p.line(225, yy, 675, yy)
            p.dot(round(225+(rate-35)*18), yy, color)
            p.text([832, 1006][j], y, p.number(rate, 2), 22, color, "end", True)
    p.line(32, 341, 1008, 341)
    t = report["all"]
    p.text(32, 378, "Débit cumulé" if fr else "Aggregate rate", 22, bold=True)
    p.text(832, 378, p.number(t["off"], 2), 23, TEAL, "end", True)
    p.text(1006, 378, p.number(t["on"], 2), 23, GOLD, "end", True)
    p.text(32, 411, "Même texte pour les 16 paires · Plafond désactivé par défaut" if fr else
           "Identical text in all 16 pairs · Cap disabled by default", 18, MUTED)
    return p.finish()


def quality(fr):
    data = read("quality/checkpoints.json")
    data["P25 7d"] = read("p25/kl.json")["overall"]
    w = read("wave8/summary.json")["quality"]["groups"]["overall"]
    data["Wave 8"] = dict(kl=w["kl_compact"], top1=w["top1_compact"], n=w["n"])
    p = Plot(fr, 430, "Accord avec le MXFP4" if fr else "Agreement with MXFP4",
             "204 cas · 6 536 positions imposées · Même référence pour toutes les versions" if fr else
             "204 cases · 6,536 teacher-forced positions · Same reference across versions",
             "P22 → Wave 8")
    p.text(32, 144, "Version" if fr else "Build", 18, MUTED)
    p.text(218, 144, "KL moyenne en nats · Plus bas = mieux" if fr else
           "Mean KL in nats · Lower is better", 18, MUTED)
    p.text(1008, 144, "Accord top 1" if fr else "Top-1 match", 18, MUTED, "end")
    for i, key in enumerate(("P22", "P23", "P24", "P25 7d", "Wave 8")):
        r = data[key]
        assert r["n"] == 6536
        color = [BLUE, BLUE, BLUE, TEAL, GOLD][i]
        y = 188 + 45*i
        p.text(32, y, key, 21, color, bold=True)
        width = round(r["kl"]*17000)
        p.rect(218, y-18, width, 20, color)
        p.text(232+width, y, p.number(r["kl"], 6), 20)
        p.text(1008, y, p.number(100*r["top1"], 2)+("%" if not fr else " %"), 22, color, "end", True)
    p.text(32, 406, "P22 utilise l’ancien modèle quantifié · MiaAI Lab dès P23 · Wave 8 expérimentale" if fr else
           "P22 used the earlier quant · MiaAI Lab from P23 onward · Wave 8 is experimental", 18, MUTED)
    return p.finish()


def wave8(fr):
    r = read("wave8/summary.json")["performance"]
    p = Plot(fr, 511, "Wave 8 · Temps par paire" if fr else "Wave 8 · Paired prefill times",
             "Même bloc de 12 288 tokens · Temps du rang le plus lent · Plus bas = mieux" if fr else
             "Same 12,288-token block · Slower rank per trial · Lower is better", "L12 + L16   /   ms")
    p.text(32, 145, "Paire" if fr else "Pair", 18, MUTED)
    for x, label, c in [(790, "P25 7d", TEAL), (1006, "Compact", GOLD)]:
        p.text(x, 145, label, 19, c, "end", True)
    def coord(ms):
        return 126 + round((ms-4500)*.35)
    for tick in range(4500, 6001, 500):
        p.line(coord(tick), 162, coord(tick), 394)
        p.text(coord(tick), 145, p.number(tick), 18, MUTED, "middle")
    for i, (a, b) in enumerate(zip(r["control_ms"], r["compact_ms"])):
        y = 188 + 39*i
        p.text(32, y, f"{i+1:02d}", 20, MUTED)
        p.line(coord(a), y-14, coord(b), y, "#8190a3", 2)
        p.dot(coord(a), y-14, TEAL)
        p.dot(coord(b), y, GOLD)
        p.text(790, y, p.number(a, 1), 21, TEAL, "end", True)
        p.text(1006, y, p.number(b, 1), 21, GOLD, "end", True)
    p.line(32, 407, 1008, 407)
    for i, (key, label) in enumerate([("median", "Débit médian" if fr else "Median rate"),
                                      ("aggregate", "Débit cumulé" if fr else "Aggregate rate")]):
        x = 32 + 509*i
        p.text(x, 449, label, 21, bold=True)
        value = r[key+"_gain_pct"]
        change = ("+" if value>=0 else "−") + p.number(abs(value), 2) + (" %" if fr else "%")
        p.text(x+423, 449, change, 25, TEAL if value>=0 else GOLD, "end", True)
    p.text(32, 487, "Le cache compact gagne 5 paires sur 6 · Les deux pics sont inclus" if fr else
           "Compact cache wins 5 of 6 pairs · Both slow trials included", 18, MUTED)
    return p.finish()


def render(write=False):
    from history import overview
    from progress import measure
    from wave8 import verify
    verify()
    with redirect_stdout(io.StringIO()):
        scores = measure()
    plots = {"p25": prefill, "prefill": lambda fr: history(scores, fr), "throughput": clients,
             "policy": policy, "quality": quality, "wave8": wave8,
             "history-prefill": lambda fr: overview(fr, False), "history-decode": lambda fr: overview(fr, True)}
    for fr in (False, True):
        for name, plot in plots.items():
            dest = OUT / (name + (".fr.svg" if fr else ".svg"))
            svg = plot(fr)
            if write:
                dest.write_text(svg)
            elif not dest.exists() or dest.read_text() != svg:
                sys.exit(f"{dest.name} differs from the measurements. Run python3 tools/charts.py --write")
    print(f'{"Wrote" if write else "Verified"} {len(plots)*2} SVGs.')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update all checked-in figures.")
    render(parser.parse_args().write)

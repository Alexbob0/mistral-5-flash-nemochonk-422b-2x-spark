"""Full-stage prefill and decode charts. A new panel denotes a different protocol."""
import csv
import json
from pathlib import Path
from statistics import median

from charts import Plot, BLUE, GOLD, TEAL, WHITE, MUTED, GRID

ROOT = Path(__file__).resolve().parents[1] / "results"
LILAC = "#c3adff"
TASKS = ("fr", "en", "code", "copy")


def records(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def groups(rows):
    result = {}
    for row in rows:
        result.setdefault(row["build"], []).append(row)
    return result


def pooled(values):
    # Every generation in these panels contributes 127 timed tokens.
    return len(values) / sum(1 / t for t in values)


def request_rates(batch):
    def rate(rows, prefill):
        tokens = sum(int(r["input_tokens"]) if prefill else int(r["output_tokens"]) - 1 for r in rows)
        return tokens / sum(float(r["prefill_s" if prefill else "decode_s"]) for r in rows)
    # The second and third prompts are the same in all four- and eleven-prompt runs.
    return [[rate(batch, phase), rate(batch[1:2], phase), rate(batch[2:3], phase)] for phase in (True, False)]


def short_rates(batch):
    assert len(batch) == 8
    values = []
    for task in TASKS:
        pair = [r for r in batch if r["task"] == task]
        assert sorted(r["repeat"] for r in pair) == ["0", "1"]
        assert all(int(r["output_tokens"]) == 128 for r in pair)
        values.append(254 / sum(float(r["decode_s"]) for r in pair))
    return [pooled(values), *values]


def load():
    early = json.loads((ROOT / "history/early.json").read_text())
    raw = groups(records("history/requests.csv"))
    assert len(raw) == 33 and len(early) == 7
    fixed = {}
    for name, batch in raw.items():
        lengths = [int(x["input_tokens"]) for x in batch]
        assert len(batch) in (4, 11)
        assert lengths == [3602,10988,20175,11010,10973,4365,4336,4348,15859,15885,15838][:len(batch)]
        assert [int(r["output_tokens"]) for r in batch] == ([10]*5+[8]*6)[:len(batch)]
        fixed[name] = request_rates(batch)
    for r in records("prefill.csv"):
        saved = raw[r["version"]][int(r["prompt_id"])-1]
        assert saved["input_tokens"] == r["input_tokens"] and saved["prefill_s"] == r["prefill_s"]
    short = groups(records("history/greedy.csv"))
    for r in records("decode.csv"):
        if r["case"] in TASKS:
            pair = short[r["version"]]
            assert any(x["task"] == r["case"] and x["repeat"] == r["run"] and
                       x["decode_s"] == r["decode_s"] for x in pair)
    http = records("history/http.csv")
    assert len(http) == 13
    base = {r["name"]: r for r in json.loads((ROOT / "p25/7d.json").read_text())["results"]}
    for key in TASKS:
        assert float(http[-1]["stream_"+key]) == base["c1_greedy_"+key]["per_req_dec_tps"][0]
    for key, name in (("12k", "cold_prefill_12k"), ("25k", "cold_prefill_20k"), ("c4", "cold4_long")):
        assert float(http[-1]["prefill_"+key]) == base[name]["pf_tps"]
    return early, fixed, short, http


class History(Plot):
    def __init__(self, fr, title, caption, scale, digits):
        super().__init__(fr, "__HEIGHT__", title, caption, "2 × GB10   /   tok/s")
        self.y = 107
        self.scale = scale
        self.digits = digits

    def panel(self, title, subtitle, headers, color):
        self.color = color
        self.rect(20, self.y+10, 1000, 68, "#1a293b", 8)
        self.rect(20, self.y+10, 5, 68, color, 2)
        self.text(38, self.y+38, title, 22, color, bold=True)
        self.text(38, self.y+64, subtitle, 17, MUTED)
        self.y += 105
        self.text(36, self.y, "Version" if self.fr else "Build", 17, MUTED)
        self.text(217, self.y, headers[0], 17, color, bold=True)
        self.xcols = {2: [844, 1000], 3: [773, 887, 1000], 4: [708, 805, 903, 1000]}[len(headers)-1]
        for x, name in zip(self.xcols, headers[1:]):
            self.text(x, self.y, name, 17, MUTED, "end")
        self.y += 30

    def value(self, v):
        if isinstance(v, str):
            return v
        return self.number(v, self.digits) if v is not None else "—"

    def row(self, name, values, emphasis=False, color=None):
        y = self.y
        c = color or self.color
        assert len(values) == len(self.xcols)+1
        if emphasis:
            self.rect(24, y-23, 992, 30, "#203447", 5)
        self.text(36, y, name, 19, WHITE, bold=emphasis)
        v = values[0]
        self.rect(217, y-15, 320, 15, GRID)
        if v is not None:
            assert 0 < v <= self.scale
            self.rect(217, y-15, round(320*v/self.scale), 15, c)
            self.text(632, y, self.value(v), 19, c, "end", True)
        else:
            self.text(632, y, "—", 19, MUTED, "end")
        for x, value in zip(self.xcols, values[1:]):
            self.text(x, y, self.value(value), 18, WHITE if emphasis else MUTED, "end")
        self.y += 32

    def note(self, label):
        self.text(36, self.y-1, label, 17, MUTED)
        self.y += 25

    def finish(self):
        return super().finish().replace("__HEIGHT__", str(self.y + 6))


def overview(fr, decode):
    early, fixed, short, http = load()
    def tr(en, french):
        return french if fr else en

    if decode:
        p = History(fr, tr("Decode · MXFP4 to P25", "Décodage · de MXFP4 à P25"),
                    tr("Output tok/s · One stream · Compare rows within each test", "Tokens/s en sortie · Un flux · Comparer les lignes de chaque test"), 55, 2)
        p.panel(tr("01   Original W1 MXFP4, then W1 K3", "01   W1 MXFP4, puis W1 K3"),
                tr("Reported task rates · French prose in bars · RoCE shows the low end of each range",
                   "Débits relevés · Barres pour le français · Borne basse des mesures RoCE"),
                [tr("French", "Français"), "EN", "Code", "IDE"], GOLD)
        for i, r in enumerate(early):
            values = [r[k] for k in ("fr","en","code","ide")]
            p.row(r["build"], [v[0] if isinstance(v, list) else v for v in values], i==0, GOLD if i<3 else BLUE)
    else:
        p = History(fr, tr("Prefill · MXFP4 to Wave 8", "Préremplissage · de MXFP4 à la wave 8"),
                    tr("Input tok/s · No prefix hits · Compare rows within each test",
                       "Tokens/s en entrée · Aucun préfixe réutilisé · Comparer les lignes de chaque test"), 2800, 1)
        p.panel(tr("01   P4 MXFP4 to P5.2", "01   De P4 MXFP4 à P5.2"),
                tr("First timed prefill with W1 MXFP4 and W2 K3 · Single prompts of varying lengths",
                   "Première mesure avec W1 MXFP4 et W2 K3 · Une requête par longueur"),
                ["11–12k", "3–4k", "20–22k"], GOLD)
        for r in early[2:]:
            p.row(r["build"], [r["prefill"][i][1] for i in [1,0,2]], r==early[2], GOLD if r==early[2] else BLUE)
    for n in (4, 11):
        if n == 4:
            title = tr("02   P6 pilots · four prompts", "02   Pilotes P6 · quatre requêtes")
            count = tr("45,775 input tokens", "45 775 tokens en entrée")
        else:
            title = tr("03   Fixed workload · eleven prompts", "03   Série fixe · onze requêtes")
            count = tr("117,379 input tokens", "117 379 tokens en entrée")
        suffix = tr("8–10 token replies, first token excluded", "Réponses de 8 à 10 tokens, premier exclu") if decode else tr("Total input divided by total prefill time", "Total des tokens divisé par la durée totale")
        p.panel(title, count+"  ·  "+suffix, [tr("Pooled rate", "Débit global"),p.number(10988),p.number(20175)], BLUE)
        for i, (name, rates) in enumerate(fixed.items()):
            if (i<4) != (n==4):
                continue
            if name == "P23":
                p.note(tr("MiaAI Lab EXL3 from P23 onward", "Poids EXL3 de MiaAI Lab à partir de P23"))
            p.row(name, rates[int(decode)], name in ("P5.2","P9","P20","P24"), TEAL if name.startswith(("P23","P24")) else BLUE)
    p.note(tr("P15, P19 and P21 have kernel timings only. TC denotes a separate BF16 attention path.",
              "P15, P19 et P21 mesurent des noyaux isolés. TC désigne l’attention BF16."))
    headers = [tr("Four tasks", "Quatre tâches"), "FR", "EN", "Code", tr("Copy", "Copie")]
    if decode:
        p.panel(tr("04   Greedy · 128 tokens per reply", "04   Génération gloutonne · 128 tokens par réponse"),
                tr("Server decode time · Two runs per task · 127 timed tokens per reply",
                   "Temps serveur · Deux passages par tâche · 127 tokens chronométrés par réponse"), headers, LILAC)
        for name, batch in short.items():
            p.row(name, short_rates(batch), name=="P24")
        p.panel(tr("05   P25 trials · streamed output", "05   Essais P25 · génération en flux"),
                tr("First to last content fragment · One 128-token reply per task · No cached prefix",
                   "Du premier au dernier fragment · Une réponse de 128 tokens par tâche · Sans cache"), headers, TEAL)
        for r in http:
            if not r["stream_fr"]:
                continue
            values = [float(r["stream_"+k]) for k in TASKS]
            p.row(r["build"], [pooled(values), *values], r["build"]=="P25 v7d")
        p.panel(tr("06   P25 with seed fix · cached prompts", "06   P25 avec graine corrigée · entrées en cache"),
                tr("Server decode time · 16 replies per mode · Per-task columns show medians",
                   "Temps serveur · 16 réponses par mode · Médianes par tâche"), headers, TEAL)
        q = json.loads((ROOT/"p25/pairs.json").read_text())["summary"]
        for key, title in (("off",tr("Default","Par défaut")), ("on",tr("Nano cap","Plafond Nano"))):
            p.row(title, [q[k][key] for k in ("all", *TASKS)], key=="off", TEAL if key=="off" else GOLD)
        p.note(tr("Wave 8 tested prefill only. No new decode rate was measured.",
                  "La wave 8 a testé le préremplissage seul. Aucun nouveau débit de décodage."))
    else:
        p.panel(tr("04   P25 trials · HTTP", "04   Essais P25 · HTTP"),
                tr("One client at 12k and 25k · Four clients at 50k total · GPU column uses rank 0 timings",
                   "Un client à 12k et 25k · Quatre clients à 50k au total · Temps GPU du rang 0"),
                ["≈ 12k", "≈ 25k", "≈ 50k", "GPU"], TEAL)
        for r in http:
            times = list(map(float,r["rank0_12288_ms"].split()))
            rates = [float(r["prefill_"+k]) if r["prefill_"+k] else None for k in ("12k","25k","c4")]
            failed = "0" in (r["pass_12k"],r["pass_25k"])
            gpu = 12288000/median(times) if times else None
            p.row(r["build"]+(" *" if failed else ""), [*rates, gpu], r["build"]=="P25 v7d", GOLD if failed else TEAL)
        p.note(tr("* Retrieval failed at 25k on Turbo and at 12k on v3. GPU uses the median 12,288-token block.",
                  "* Échec à 25k sur Turbo et 12k sur v3. GPU utilise le temps médian d’un bloc de 12 288 tokens."))
        p.note(tr("The 7d GPU column uses three calibration passes. Other GPU times come from HTTP runs.",
                  "GPU en 7d utilise trois passages de calibration. Les autres temps GPU proviennent des essais HTTP."))
        p.panel(tr("05   Wave 8 · fixed block of 12,288 tokens", "05   Wave 8 · bloc fixe de 12 288 tokens"),
                tr("Six pairs · Slower rank per pass · Both outliers retained · GPU time only",
                   "Six paires · Rang le plus lent de chaque passage · Pics inclus · Temps GPU seul"),
                [tr("Median rate","Débit médian"),tr("Pooled","Global"),tr("Passes","Passages")], LILAC)
        t = json.loads((ROOT/"wave8/summary.json").read_text())["performance"]
        for i,key in enumerate(("control","compact")):
            p.row(tr("P25 control","Témoin P25") if not i else "Wave 8", [t[key+"_tps"],t["aggregate_tps"][i],str(len(t[key+"_ms"]))], not i)
        p.note(tr("The compact cache remains experimental. The public engine stays on P25.",
                  "Le cache compact reste expérimental. Le moteur public reste en P25."))
    return p.finish()

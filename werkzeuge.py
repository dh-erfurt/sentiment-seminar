"""
Werkzeuge für das Notebook „Sentiment- und Emotionslexika“.

Diese Datei enthält die Technik hinter dem Notebook. Sie müssen sie nicht
lesen oder verstehen, um das Notebook zu benutzen. Wer neugierig ist, findet
hier, wie ein lexikonbasiertes Verfahren Schritt für Schritt arbeitet:

    1. Text in Wörter zerlegen (Tokenisierung)
    2. Jedes Wort auf seine Grundform bringen (Lemmatisierung)
    3. Jedes Wort im Lexikon nachschlagen
    4. Die Werte aller gefundenen Wörter mitteln
    5. Den Mittelwert in ein Ergebnis übersetzen: positiv, neutral, negativ

Vereinfachte Fassung des lexikonbasierten Ansatzes aus dem Projekt
„Sentimentanalyse zwischen Erkenntnisgewinn und Verfälschung?“. Die Zahlen
weichen deshalb leicht von den Projektergebnissen ab.
"""

import csv
import html
import io
import statistics
import urllib.request
import zipfile
from collections import Counter, defaultdict
from functools import wraps
from pathlib import Path

from IPython.display import HTML, display

ORDNER = Path(__file__).resolve().parent
LEXIKA_ORDNER = ORDNER / "lexika"
DATEN_ORDNER = ORDNER / "daten"

NRC_DOWNLOADS = {
    "emolex": {
        "url": "https://saifmohammad.com/WebDocs/Lexicons/NRC-Emotion-Lexicon.zip",
        "datei_im_zip": "NRC-Emotion-Lexicon/OneFilePerLanguage/German-NRC-EmoLex.txt",
        "ziel": LEXIKA_ORDNER / "nrc" / "German-NRC-EmoLex.txt",
        "name": "NRC Emotion Lexicon (EmoLex)",
    },
    "vad": {
        "url": "https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon.zip",
        "datei_im_zip": "NRC-VAD-Lexicon/OneFilePerLanguage/German-NRC-VAD-Lexicon.txt",
        "ziel": LEXIKA_ORDNER / "nrc" / "German-NRC-VAD-Lexicon.txt",
        "name": "NRC Valence, Arousal, and Dominance Lexicon (NRC-VAD)",
    },
}

# Die acht Emotionen nach Plutchik, so benannt wie im Annotationsschema
EMOTIONEN = {
    "angst": "Angst, Schrecken",
    "wut": "Wut, Zorn",
    "freude": "Freude, Ekstase",
    "traurigkeit": "Traurigkeit, Kummer",
    "vertrauen": "Akzeptanz, Vertrauen",
    "ekel": "Ekel, Abscheu",
    "erwartung": "Erwartung, Vorfreude",
    "überraschung": "Überraschung, Erstaunen",
}
EMOLEX_SPALTEN = {
    "anger": "wut", "anticipation": "erwartung", "disgust": "ekel", "fear": "angst",
    "joy": "freude", "sadness": "traurigkeit", "surprise": "überraschung", "trust": "vertrauen",
}

VERNEINUNGEN = {"nicht", "kein", "keine", "keinen", "keinem", "keiner", "keines",
                "nie", "niemals", "nichts", "ohne", "weder"}

LEXIKON_NAMEN = {
    "sentiws": "SentiWS",
    "emolex": "EmoLex",
    "emolex-emotionen": "EmoLex-Emotionen",
    "nrc-vad": "NRC-VAD",
}

# Leeres eigenes Lexikon, damit Teil 3 auch funktioniert, wenn 3.1 übersprungen wurde
meine_woerter = {}

GRUEN, ROT, GRAU, BLAU = "#b7e4c7", "#f4b6b6", "#e6e6e6", "#c9daf8"


STIL = ("<style>table.lex{border-collapse:collapse;margin:6px 0}"
        "table.lex th,table.lex td{text-align:left!important;vertical-align:top;"
        "padding:4px 10px;border-bottom:1px solid #ddd}</style>")


def _zeige(inhalt):
    display(HTML(STIL + inhalt))


# ---------------------------------------------------------------------------
# Freundliche Fehlermeldungen statt langer Fehlertexte
# ---------------------------------------------------------------------------

class Hinweis(Exception):
    """Ein Fehler, den wir verständlich erklären können."""


def _hinweis_box(text, farbe="#fff3cd", rand="#e0b000"):
    _zeige((
        f'<div style="background:{farbe};border-left:5px solid {rand};'
        f'padding:8px 12px;margin:6px 0;color:#222">{text}</div>'))


def _freundlich(funktion):
    @wraps(funktion)
    def wrapper(*args, **kwargs):
        try:
            return funktion(*args, **kwargs)
        except Hinweis as h:
            _hinweis_box("⚠️ " + str(h), farbe="#fde2e2", rand="#c0392b")
    return wrapper


def _lexikon_name(name):
    schluessel = str(name).strip().lower().replace(" ", "-").replace("_", "-")
    if schluessel in ("nrcvad", "vad"):
        schluessel = "nrc-vad"
    if schluessel in ("emolex-emotion", "emotionen"):
        schluessel = "emolex-emotionen"
    if schluessel not in LEXIKON_NAMEN:
        moeglich = ", ".join(f'"{n}"' for n in LEXIKON_NAMEN.values())
        raise Hinweis(f'Das Lexikon <b>"{html.escape(str(name))}"</b> kenne ich nicht. '
                      f"Möglich sind: {moeglich}. Achten Sie auf die Anführungszeichen.")
    return LEXIKON_NAMEN[schluessel]


def _zahl(x, stellen=2):
    return f"{x:+.{stellen}f}".replace(".", ",")


# ---------------------------------------------------------------------------
# Sprachmodell (spaCy) für Tokenisierung und Lemmatisierung
# ---------------------------------------------------------------------------

_nlp = None
_token_cache = {}


def _sprachmodell():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load("de_core_news_sm", exclude=["ner", "parser"])
        if "senter" in _nlp.disabled:
            _nlp.enable_pipe("senter")
    return _nlp


def _woerter(text):
    """Zerlegt einen Text in Wörter. Ergebnis: Liste von (Wort, Grundform)."""
    if text not in _token_cache:
        doc = _sprachmodell()(text)
        _token_cache[text] = [(t.text, t.lemma_) for t in doc if t.is_alpha]
    return _token_cache[text]


def _woerter_viele(texte):
    neu = [t for t in dict.fromkeys(texte) if t not in _token_cache]
    for text, doc in zip(neu, _sprachmodell().pipe(neu, batch_size=256)):
        _token_cache[text] = [(t.text, t.lemma_) for t in doc if t.is_alpha]


def _saetze(text):
    doc = _sprachmodell()(text)
    return [s.text.strip() for s in doc.sents if s.text.strip()]


# ---------------------------------------------------------------------------
# Lexika laden
# ---------------------------------------------------------------------------

_lexika = {}


def _lade_nrc(art):
    info = NRC_DOWNLOADS[art]
    if not info["ziel"].exists():
        _hinweis_box(f"Lade {info['name']} von der Website des National Research Council "
                     f"Canada herunter. Das dauert beim ersten Mal ein paar Sekunden …",
                     farbe="#e8f0fe", rand="#4a7bd0")
        try:
            anfrage = urllib.request.Request(info["url"], headers={"User-Agent": "sentimentanalyse-notebook/1.0"})
            with urllib.request.urlopen(anfrage, timeout=120) as antwort:
                daten = antwort.read()
            with zipfile.ZipFile(io.BytesIO(daten)) as z:
                inhalt = z.read(info["datei_im_zip"])
        except Exception as fehler:
            raise Hinweis(f"{info['name']} konnte nicht heruntergeladen werden ({fehler}). "
                          'Ist das Internet erreichbar? Mit "SentiWS" funktioniert das Notebook '
                          "trotzdem.")
        info["ziel"].parent.mkdir(parents=True, exist_ok=True)
        info["ziel"].write_bytes(inhalt)
    return info["ziel"]


def _lexikon(name):
    if name in _lexika:
        return _lexika[name]

    if name == "SentiWS":
        lex = {}
        for datei in ["SentiWS_v2.0_Positive.txt", "SentiWS_v2.0_Negative.txt"]:
            with open(LEXIKA_ORDNER / "sentiws" / datei, encoding="utf-8") as f:
                for zeile in f:
                    teile = zeile.strip().split("\t")
                    grundform = teile[0].split("|")[0]
                    wert = float(teile[1])
                    formen = [grundform] + (teile[2].split(",") if len(teile) > 2 else [])
                    for form in formen:
                        if form:
                            lex[form.lower()] = wert

    elif name in ("EmoLex", "EmoLex-Emotionen"):
        pfad = _lade_nrc("emolex")
        polar, emo = {}, {}
        with open(pfad, encoding="utf-8") as f:
            kopf = f.readline().rstrip("\n").split("\t")
            for zeile in f:
                teile = zeile.rstrip("\n").split("\t")
                if len(teile) != len(kopf):
                    continue
                zeile_d = dict(zip(kopf, teile))
                wort = zeile_d["German Word"].strip().lower()
                if not wort:
                    continue
                pos, neg = int(zeile_d["positive"]), int(zeile_d["negative"])
                if pos or neg:
                    polar[wort] = float(pos - neg)
                gefuehle = [EMOLEX_SPALTEN[s] for s in EMOLEX_SPALTEN if zeile_d[s] == "1"]
                if gefuehle:
                    emo.setdefault(wort, set()).update(gefuehle)
        _lexika["EmoLex"] = polar
        _lexika["EmoLex-Emotionen"] = {w: sorted(g) for w, g in emo.items()}
        return _lexika[name]

    elif name == "NRC-VAD":
        pfad = _lade_nrc("vad")
        sammeln = defaultdict(list)
        with open(pfad, encoding="utf-8") as f:
            f.readline()
            for zeile in f:
                teile = zeile.rstrip("\n").split("\t")
                if len(teile) != 5:
                    continue
                v, a, d = (float(x) for x in teile[1:4])
                sammeln[teile[4].strip().lower()].append((v, a, d))
        # Auf die Skala −1 bis +1 bringen (0,5 = Mitte wird 0)
        lex = {}
        for wort, werte in sammeln.items():
            if wort:
                lex[wort] = tuple(round((statistics.mean(x) - 0.5) * 2, 3) for x in zip(*werte))

    _lexika[name] = lex
    return lex


# ---------------------------------------------------------------------------
# Kern: ein Text wird bewertet
# ---------------------------------------------------------------------------

def _pruefe_eigene_woerter(eigene_woerter, name):
    if eigene_woerter is None:
        return {}
    if not isinstance(eigene_woerter, dict):
        raise Hinweis("<code>eigene_woerter</code> muss in geschweiften Klammern stehen, "
                      'zum Beispiel: <code>{"transport": -0.8, "heim": -0.5}</code>')
    sauber = {}
    for wort, wert in eigene_woerter.items():
        wort = str(wort).strip().lower()
        if name == "EmoLex-Emotionen":
            gefuehl = str(wert).strip().lower()
            if gefuehl in ("keine", "0", ""):
                sauber[wort] = None  # Wort streichen
                continue
            if gefuehl not in EMOTIONEN:
                raise Hinweis(f'Bei "{html.escape(wort)}" steht "{html.escape(str(wert))}". '
                              "Für Emotionen schreiben Sie eine dieser Emotionen in "
                              "Anführungszeichen: " + ", ".join(f'"{e.capitalize()}"' for e in EMOTIONEN)
                              + ' oder "keine", um das Wort zu streichen.')
            sauber[wort] = [gefuehl]
        else:
            if isinstance(wert, str):
                raise Hinweis(f'Bei "{html.escape(wort)}" steht ein Text statt einer Zahl. '
                              "Schreiben Sie eine Zahl zwischen -1 und 1 ohne Anführungszeichen, "
                              "mit Punkt statt Komma, z. B. -0.8")
            wert = float(wert)
            if not -1 <= wert <= 1:
                raise Hinweis(f'Der Wert für "{html.escape(wort)}" ist {wert}. '
                              "Bitte eine Zahl zwischen -1 und 1 verwenden.")
            if wert == 0:
                sauber[wort] = None  # Wort streichen
            elif name == "NRC-VAD":
                sauber[wort] = (wert, 0.0, 0.0)
            else:
                sauber[wort] = wert
    return sauber


def _pruefe_schwelle(schwelle):
    if isinstance(schwelle, tuple):
        raise Hinweis("Bei der Schwelle steht ein Komma. Schreiben Sie Zahlen mit Punkt, "
                      "also <code>0.2</code> statt <code>0,2</code>.")
    if isinstance(schwelle, str):
        raise Hinweis("Die Schwelle ist eine Zahl und steht ohne Anführungszeichen, z. B. <code>0.2</code>.")
    if not 0 <= schwelle <= 1:
        raise Hinweis("Die Schwelle muss zwischen 0 und 1 liegen, z. B. <code>0.2</code>.")
    return schwelle


def _pruefe_ja_nein(wert, name):
    if wert not in (True, False):
        raise Hinweis(f"<code>{name}</code> kann nur <code>True</code> (ja) oder <code>False</code> (nein) sein, "
                      "ohne Anführungszeichen und mit großem Anfangsbuchstaben.")
    return wert


def _bewerte(text, name, schwelle=0.0, eigene_woerter=None, verneinung=False):
    """Bewertet einen Text. Gibt ein dict mit allen Zwischenschritten zurück."""
    schwelle = _pruefe_schwelle(schwelle)
    verneinung = _pruefe_ja_nein(verneinung, "verneinung")
    lex = _lexikon(name)
    eigene = _pruefe_eigene_woerter(eigene_woerter, name)
    woerter = _woerter(text)
    treffer = []  # (position, wort, grundform, wert, quelle)
    for i, (wort, grundform) in enumerate(woerter):
        quelle, wert = None, None
        kandidaten = (grundform.lower(), wort.lower())
        eigener = next((k for k in kandidaten if k in eigene), None)
        if eigener is not None:
            if eigene[eigener] is None:
                continue  # mit 0 bzw. "keine" gestrichen
            quelle, wert = "eigene Wörter", eigene[eigener]
        else:
            gefunden = next((k for k in kandidaten if k in lex), None)
            if gefunden is None:
                continue
            quelle, wert = "Lexikon", lex[gefunden]
        if verneinung and name != "EmoLex-Emotionen":
            davor = {w.lower() for w, _ in woerter[max(0, i - 3):i]}
            if davor & VERNEINUNGEN:
                if name == "NRC-VAD":
                    wert = (-wert[0],) + tuple(wert[1:])
                else:
                    wert = -wert
                quelle += ", umgedreht wegen Verneinung"
        treffer.append((i, wort, grundform, wert, quelle))

    ergebnis = {"text": text, "lexikon": name, "woerter": woerter, "treffer": treffer}
    if name == "EmoLex-Emotionen":
        zaehler = Counter(g for *_, wert, _q in treffer for g in wert)
        ergebnis["zaehler"] = zaehler
        if zaehler:
            hoechst = max(zaehler.values())
            gewinner = [g for g in EMOTIONEN if zaehler.get(g) == hoechst]
            ergebnis["emotion"] = EMOTIONEN[gewinner[0]]
            ergebnis["gleichstand"] = gewinner if len(gewinner) > 1 else []
        else:
            ergebnis["emotion"] = "keine"
            ergebnis["gleichstand"] = []
        return ergebnis

    if name == "NRC-VAD":
        valenz = [w[0] for *_, w, _q in treffer]
        ergebnis["arousal"] = statistics.mean(w[1] for *_, w, _q in treffer) if treffer else 0.0
        ergebnis["dominanz"] = statistics.mean(w[2] for *_, w, _q in treffer) if treffer else 0.0
    else:
        valenz = [w for *_, w, _q in treffer]
    ergebnis["mittelwert"] = statistics.mean(valenz) if valenz else 0.0
    m = ergebnis["mittelwert"]
    ergebnis["label"] = 1 if m > schwelle else (-1 if m < -schwelle else 0)
    return ergebnis


LABEL_TEXT = {1: "positiv (+1)", 0: "neutral (0)", -1: "negativ (−1)"}
LABEL_KURZ = {1: "+1", 0: "0", -1: "−1"}


def _farbe(wert, name):
    if name == "EmoLex-Emotionen":
        return BLAU
    v = wert[0] if name == "NRC-VAD" else wert
    return GRUEN if v > 0 else (ROT if v < 0 else GRAU)


def _wert_text(wert, name):
    if name == "EmoLex-Emotionen":
        return ", ".join(g.capitalize() for g in wert)
    if name == "NRC-VAD":
        return f"V {_zahl(wert[0])} · A {_zahl(wert[1])} · D {_zahl(wert[2])}"
    if name == "EmoLex" and float(wert).is_integer():
        return _zahl(wert, 0)
    return _zahl(wert, 3 if name == "SentiWS" else 2)


def _markiere(ergebnis):
    """Gibt den Text als HTML zurück, gefundene Wörter farbig hinterlegt."""
    text, name = ergebnis["text"], ergebnis["lexikon"]
    treffer_woerter = {}
    for _i, wort, _g, wert, _q in ergebnis["treffer"]:
        treffer_woerter.setdefault(wort, (wert, _q))
    # Wörter im Originaltext nacheinander suchen und markieren
    teile, pos = [], 0
    for wort, _g in ergebnis["woerter"]:
        start = text.find(wort, pos)
        if start < 0:
            continue
        teile.append(html.escape(text[pos:start]))
        if wort in treffer_woerter:
            wert, quelle = treffer_woerter[wort]
            rahmen = "border-bottom:2px dashed #333;" if "eigene" in quelle else ""
            teile.append(f'<span title="{html.escape(_wert_text(wert, name))}" '
                         f'style="background:{_farbe(wert, name)};padding:0 2px;'
                         f'border-radius:3px;{rahmen}">{html.escape(wort)}</span>')
        else:
            teile.append(html.escape(wort))
        pos = start + len(wort)
    teile.append(html.escape(text[pos:]))
    return "".join(teile)


def _ergebnis_text(e):
    if e["lexikon"] == "EmoLex-Emotionen":
        txt = e["emotion"]
        if e["gleichstand"]:
            txt += " (Gleichstand mit " + ", ".join(g.capitalize() for g in e["gleichstand"][1:]) + ")"
        return txt
    return LABEL_TEXT[e["label"]]


# ---------------------------------------------------------------------------
# Funktionen für das Notebook
# ---------------------------------------------------------------------------

@_freundlich
def schlage_nach(wort):
    """Zeigt, was die Lexika zu einem Wort sagen."""
    wort = str(wort).strip()
    if not wort:
        raise Hinweis("Bitte ein Wort zwischen die Anführungszeichen schreiben.")
    grundformen = _woerter(wort)
    grundform = grundformen[0][1] if grundformen else wort
    kandidaten = list(dict.fromkeys([grundform.lower(), wort.lower()]))

    zeilen = []
    for name, erklaerung in [
        ("SentiWS", "Polarität von −1 bis +1"),
        ("EmoLex", "positiv (+1) oder negativ (−1)"),
        ("EmoLex-Emotionen", "Emotionen nach Plutchik"),
        ("NRC-VAD", "Valenz, Arousal, Dominanz, je −1 bis +1"),
    ]:
        try:
            lex = _lexikon(name)
        except Hinweis as h:
            zeilen.append((name, erklaerung, f"<i>{h}</i>"))
            continue
        gefunden = next((k for k in kandidaten if k in lex), None)
        if gefunden is None:
            zeilen.append((name, erklaerung, "<i>nicht im Lexikon</i>"))
        else:
            zusatz = f" (als „{gefunden}“)" if gefunden != wort.lower() else ""
            zeilen.append((name, erklaerung, html.escape(_wert_text(lex[gefunden], name)) + zusatz))

    kopf = f"<p><b>„{html.escape(wort)}“</b>"
    if grundform.lower() != wort.lower():
        kopf += f" · Grundform laut Sprachmodell: <b>„{html.escape(grundform)}“</b>"
    kopf += "</p>"
    tabelle = "".join(f"<tr><td><b>{n}</b></td><td>{e}</td><td>{w}</td></tr>" for n, e, w in zeilen)
    _zeige((kopf + '<table class="lex"><tr><th>Lexikon</th><th>misst</th><th>Eintrag</th></tr>'
                 + tabelle + "</table>"))


@_freundlich
def analysiere(text, lexikon="SentiWS", schwelle=0, eigene_woerter=None, verneinung=False):
    """Zeigt Schritt für Schritt, wie ein Lexikon einen Text bewertet."""
    if not str(text).strip():
        raise Hinweis("Der Text ist leer. Schreiben Sie etwas zwischen die Anführungszeichen.")
    name = _lexikon_name(lexikon)
    e = _bewerte(str(text), name, schwelle, eigene_woerter, verneinung)

    teile = [f'<p style="font-size:1.15em;line-height:1.8">{_markiere(e)}</p>']
    n_woerter, n_treffer = len(e["woerter"]), len(e["treffer"])
    if e["treffer"]:
        zeilen = "".join(
            f"<tr><td>{html.escape(w)}</td><td>{html.escape(g)}</td>"
            f"<td>{html.escape(_wert_text(v, name))}</td><td>{q}</td></tr>"
            for _i, w, g, v, q in e["treffer"])
        teile.append("<table class=\"lex\"><tr><th>Wort</th><th>Grundform</th><th>Wert</th>"
                     f"<th>Quelle</th></tr>{zeilen}</table>")

    teile.append(f"<p>Lexikon: <b>{name}</b> · gefunden: <b>{n_treffer} von {n_woerter}</b> Wörtern")
    if name == "EmoLex-Emotionen":
        if e["zaehler"]:
            teile.append(" · gezählt: " + ", ".join(
                f"{g.capitalize()} {n}×" for g, n in e["zaehler"].most_common()))
    else:
        teile.append(f" · Durchschnitt: <b>{_zahl(e['mittelwert'])}</b>")
        if schwelle:
            teile.append(f" · Schwelle: ±{str(schwelle).replace('.', ',')}")
        if name == "NRC-VAD":
            teile.append(f" · Arousal: {_zahl(e['arousal'])} · Dominanz: {_zahl(e['dominanz'])}")
    teile.append("</p>")
    teile.append(f'<p style="font-size:1.2em">➜ Ergebnis: <b>{_ergebnis_text(e)}</b></p>')
    _zeige(("".join(teile)))

    if n_treffer == 0:
        _hinweis_box("Kein einziges Wort wurde im Lexikon gefunden. Das Ergebnis ist deshalb "
                     "„neutral“ oder „keine“. Das heißt nicht, dass der Text neutral ist, sondern nur, "
                     "dass das Lexikon nichts dazu sagen kann.")


@_freundlich
def vergleiche_lexika(text, schwelle=0, eigene_woerter=None, verneinung=False):
    """Bewertet einen Text mit allen Lexika nebeneinander."""
    if not str(text).strip():
        raise Hinweis("Der Text ist leer. Schreiben Sie etwas zwischen die Anführungszeichen.")
    zeilen = []
    for name in LEXIKON_NAMEN.values():
        try:
            eigene = eigene_woerter if name != "EmoLex-Emotionen" else None
            e = _bewerte(str(text), name, schwelle, eigene, verneinung)
        except Hinweis as h:
            zeilen.append(f"<tr><td><b>{name}</b></td><td colspan=3><i>{h}</i></td></tr>")
            continue
        gefunden = ", ".join(html.escape(w) for _i, w, *_ in e["treffer"]) or "–"
        zeilen.append(f"<tr><td><b>{name}</b></td><td>{_markiere(e)}</td>"
                      f"<td>{gefunden}</td><td><b>{_ergebnis_text(e)}</b></td></tr>")
    _zeige(("<table class=\"lex\"><tr><th>Lexikon</th><th>Text</th><th>gefundene Wörter</th>"
                 "<th>Ergebnis</th></tr>" + "".join(zeilen) + "</table>"))


# ---------------------------------------------------------------------------
# Martha Glass: Übungsauszug mit Goldstandard
# ---------------------------------------------------------------------------

_uebung = None
_meine_annotation = {}
_letzte_ergebnisse = {}


def _lade_uebung():
    global _uebung
    if _uebung is None:
        with open(DATEN_ORDNER / "uebung.csv", encoding="utf-8") as f:
            _uebung = list(csv.DictReader(f))
        _woerter_viele([z["text"] for z in _uebung])
    return _uebung


@_freundlich
def zeige_martha_glass():
    """Zeigt den Übungsauszug aus dem Theresienstädter Tagebuch."""
    zeilen = "".join(f"<tr><td>{z['nr']}</td><td>{html.escape(z['text'])}</td></tr>"
                     for z in _lade_uebung())
    _zeige(("<table class=\"lex\"><tr><th>Nr.</th><th>Chunk</th></tr>" + zeilen + "</table>"))


def martha_glass_chunk(nr):
    """Gibt den Text eines Chunks aus dem Übungsauszug zurück (Nr. 1 bis 35)."""
    daten = _lade_uebung()
    try:
        nr = int(nr)
        assert 1 <= nr <= len(daten)
    except (ValueError, AssertionError):
        _hinweis_box(f"Bitte eine Nummer zwischen 1 und {len(daten)} angeben.",
                     farbe="#fde2e2", rand="#c0392b")
        return ""
    return daten[nr - 1]["text"]


@_freundlich
def lade_meine_annotation(datei="Uebung-Theresienstadt_annotiert.xml"):
    """Lädt die eigene Annotation aus dem Annotationsdashboard (Sitzung 23.11.)."""
    import xml.etree.ElementTree as ET
    pfad = ORDNER / datei
    if not pfad.exists():
        raise Hinweis(f"Die Datei <b>{html.escape(datei)}</b> wurde nicht gefunden. Ziehen Sie Ihre "
                      "exportierte Datei aus der Sitzung am 23.11. links in die Dateiliste "
                      "(oder: Pfeil-Symbol „Upload“) und prüfen Sie, ob der Dateiname hier genau "
                      "übereinstimmt.")
    try:
        wurzel = ET.parse(pfad).getroot()
    except ET.ParseError:
        raise Hinweis("Die Datei ließ sich nicht lesen. Ist es die XML-Datei aus dem Annotationsdashboard?")
    _meine_annotation.clear()
    for chunk in wurzel.iter("chunk"):
        _meine_annotation[chunk.attrib["id"]] = {
            "sentiment": chunk.attrib.get("sentiment", "0"),
            "emotion": chunk.attrib.get("emotion", ""),
        }
    ids = {z["chunk_id"] for z in _lade_uebung()}
    n = len(ids & set(_meine_annotation))
    if n == 0:
        _meine_annotation.clear()
        raise Hinweis("In der Datei sind keine Chunks aus dem Übungsauszug. "
                      "Ist es die Übungsdatei (nicht die Hausaufgabe)?")
    _hinweis_box(f"✔ Ihre Annotation ist geladen ({n} Chunks). Sie erscheint ab jetzt bei "
                 "<code>martha_glass(...)</code> in der Spalte „Sie“.", farbe="#e3f4e8", rand="#2e8b57")


def _emotion_kurz(e):
    e = (e or "").strip()
    return e.split(",")[0] if e else "keine"


@_freundlich
def martha_glass(lexikon="SentiWS", schwelle=0, eigene_woerter=None, verneinung=False,
                 nur_abweichungen=False):
    """Bewertet den Übungsauszug und vergleicht mit dem Goldstandard."""
    name = _lexikon_name(lexikon)
    nur_abweichungen = _pruefe_ja_nein(nur_abweichungen, "nur_abweichungen")
    daten = _lade_uebung()
    emotion = name == "EmoLex-Emotionen"
    mit_mir = bool(_meine_annotation)

    zeilen, gleich, ohne_treffer, ich_gleich = [], 0, 0, 0
    an_mg_gleich = 0
    for z in daten:
        e = _bewerte(z["text"], name, schwelle, eigene_woerter, verneinung)
        if emotion:
            vorhersage = _emotion_kurz(e["emotion"])
            gold = _emotion_kurz(z["gold_emotion"])
        else:
            vorhersage = LABEL_KURZ[e["label"]]
            gold = LABEL_KURZ[int(z["gold_sentiment"])]
            an_mg_gleich += z["an_sentiment"] == z["mg_sentiment"]
        passt = vorhersage == gold
        gleich += passt
        ohne_treffer += not e["treffer"]
        ich = ""
        if mit_mir:
            m = _meine_annotation.get(z["chunk_id"], {})
            ich = _emotion_kurz(m.get("emotion")) if emotion else LABEL_KURZ.get(int(m.get("sentiment", 0)), "")
            ich_gleich += ich == gold
        if nur_abweichungen and passt:
            continue
        zeichen = '<span style="color:#2e8b57">✔</span>' if passt else '<span style="color:#c0392b">✘</span>'
        ich_zelle = f"<td>{ich}</td>" if mit_mir else ""
        zeilen.append(f"<tr><td>{z['nr']}</td><td>{_markiere(e)}</td><td><b>{vorhersage}</b></td>"
                      f"<td>{gold}</td>{ich_zelle}<td>{zeichen}</td></tr>")

    n = len(daten)
    prozent = round(100 * gleich / n)
    vorher = _letzte_ergebnisse.get(name)
    _letzte_ergebnisse[name] = gleich

    kopf = ("<tr><th>Nr.</th><th>Chunk (gefundene Wörter farbig)</th>"
            f"<th>{name}</th><th>Gold</th>" + ("<th>Sie</th>" if mit_mir else "") + "<th></th></tr>")
    zusammenfassung = [f'<p style="font-size:1.15em">Übereinstimmung von <b>{name}</b> mit dem '
                       f"Goldstandard: <b>{gleich} von {n} Chunks ({prozent} %)</b>"]
    if vorher is not None and vorher != gleich:
        diff = gleich - vorher
        zusammenfassung.append(f' <span style="color:{"#2e8b57" if diff > 0 else "#c0392b"}">'
                               f"({'+' if diff > 0 else ''}{diff} gegenüber Ihrem letzten Durchlauf)</span>")
    if emotion:
        immer_neutral = sum(_emotion_kurz(z["gold_emotion"]) == "keine" for z in daten)
        neutral_text = "immer „keine Emotion“"
    else:
        immer_neutral = sum(int(z["gold_sentiment"]) == 0 for z in daten)
        neutral_text = "immer „neutral“"
    zusammenfassung.append("</p><ul>")
    zusammenfassung.append(f"<li>Bei <b>{ohne_treffer}</b> Chunks hat das Lexikon kein einziges Wort gefunden.</li>")
    zusammenfassung.append(f"<li>Wer einfach {neutral_text} sagt, ohne den Text zu lesen, liegt bei "
                           f"<b>{immer_neutral} von {n}</b> Chunks richtig.</li>")
    if not emotion:
        zusammenfassung.append(f"<li>Die beiden Annotator*innen AN und MG stimmen untereinander bei "
                               f"<b>{an_mg_gleich} von {n}</b> Chunks überein.</li>")
    if mit_mir:
        zusammenfassung.append(f"<li>Sie selbst stimmen bei <b>{ich_gleich} von {n}</b> Chunks mit dem "
                               "Goldstandard überein.</li>")
    zusammenfassung.append("</ul>")
    if nur_abweichungen:
        zusammenfassung.append("<p><i>Angezeigt werden nur die Chunks, bei denen Lexikon und "
                               "Goldstandard nicht übereinstimmen.</i></p>")
    _zeige(("".join(zusammenfassung) + "<table class=\"lex\">" + kopf + "".join(zeilen) + "</table>"))


# ---------------------------------------------------------------------------
# Eigene Texte
# ---------------------------------------------------------------------------

@_freundlich
def analysiere_text(text, lexikon="SentiWS", schwelle=0, eigene_woerter=None, verneinung=False):
    """Bewertet einen längeren Text Satz für Satz."""
    if not str(text).strip():
        raise Hinweis("Der Text ist leer. Fügen Sie Ihren Text zwischen die dreifachen Anführungszeichen ein.")
    name = _lexikon_name(lexikon)
    saetze = _saetze(str(text))
    zeilen, labels = [], Counter()
    for i, satz in enumerate(saetze, 1):
        e = _bewerte(satz, name, schwelle, eigene_woerter, verneinung)
        erg = _ergebnis_text(e)
        labels[erg] += 1
        zeilen.append(f"<tr><td>{i}</td><td>{_markiere(e)}</td><td><b>{erg}</b></td></tr>")
    uebersicht = " · ".join(f"{k}: {v}" for k, v in labels.most_common())
    _zeige((f"<p><b>{len(saetze)} Sätze</b>, bewertet mit <b>{name}</b> · {uebersicht}</p>"
                 "<table class=\"lex\"><tr><th>Nr.</th><th>Satz</th><th>Ergebnis</th></tr>"
                 + "".join(zeilen) + "</table>"))


# ---------------------------------------------------------------------------
# Das ganze Theresienstädter Tagebuch: Zeitverlauf und wichtigste Wörter
# ---------------------------------------------------------------------------

_tagebuch = None


def _lade_tagebuch():
    global _tagebuch
    if _tagebuch is None:
        _hinweis_box("Das Tagebuch (rund 2.700 Chunks) wird einmal aufbereitet. "
                     "Das dauert beim ersten Mal einen Moment …",
                     farbe="#e8f0fe", rand="#4a7bd0")
        with open(DATEN_ORDNER / "theresienstadt.csv", encoding="utf-8") as f:
            _tagebuch = list(csv.DictReader(f))
        _woerter_viele([z["text"] for z in _tagebuch])
    return _tagebuch


@_freundlich
def zeitverlauf(lexikon="SentiWS", schwelle=0, eigene_woerter=None, verneinung=False,
                mit_gold=True):
    """Zeichnet den Sentimentverlauf des Theresienstädter Tagebuchs Monat für Monat."""
    import matplotlib.pyplot as plt
    name = _lexikon_name(lexikon)
    if name == "EmoLex-Emotionen":
        raise Hinweis('Der Zeitverlauf funktioniert nur mit Sentiment-Lexika: "SentiWS", "EmoLex" oder "NRC-VAD".')
    monate = defaultdict(list)
    for z in _lade_tagebuch():
        e = _bewerte(z["text"], name, schwelle, eigene_woerter, verneinung)
        monate[z["datum"][:7]].append(e["label"])
    gold = {}
    with open(DATEN_ORDNER / "gold_monate.csv", encoding="utf-8") as f:
        for zeile in csv.DictReader(f):
            gold[zeile["monat"]] = float(zeile["gold_sentiment_mittel"])

    x = sorted(monate)
    y = [statistics.mean(monate[m]) for m in x]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.axhline(0, color="#999", lw=0.8)
    ax.plot(x, y, marker="o", color="#d08c00", lw=2, label=f"{name} (Lexikon)")
    text_r = ""
    if mit_gold:
        g = [gold.get(m, float("nan")) for m in x]
        ax.plot(x, g, marker="s", color="#555", lw=2, ls="--", label="Goldstandard (Menschen)")
        try:
            r = statistics.correlation(y, g)
            text_r = f"Ähnlichkeit der beiden Kurven (Korrelation): {r:.2f}".replace(".", ",")
        except statistics.StatisticsError:
            pass
    duenn = [m for m in x if len(monate[m]) < 30]
    for m in duenn:
        ax.axvspan(x.index(m) - 0.5, x.index(m) + 0.5, color="#eee", zorder=0)
    ax.set_ylim(-1, 1)
    ax.set_ylabel("durchschnittliches Sentiment\n(−1 negativ … +1 positiv)")
    ax.set_title("Theresienstädter Tagebuch von Martha Glass, Sentiment pro Monat")
    ax.set_xticks(range(len(x)))
    ax.set_xticklabels([f"{m[5:7]}/{m[2:4]}" for m in x], rotation=90, fontsize=8)
    ax.legend(loc="upper left")
    fig.tight_layout()
    plt.show()
    hinweis = ("Grau hinterlegt: Monate mit weniger als 30 Chunks. Dort reichen schon wenige "
               "Sätze, um die Kurve stark ausschlagen zu lassen.")
    if text_r:
        hinweis = text_r + " (1 = gleicher Verlauf, 0 = kein Zusammenhang). " + hinweis
    _hinweis_box(hinweis, farbe="#f4f4f4", rand="#999")


@_freundlich
def wichtigste_woerter(lexikon="SentiWS", anzahl=15, eigene_woerter=None, verneinung=False):
    """Zeigt, welche Wörter im ganzen Tagebuch das Ergebnis am stärksten prägen."""
    import matplotlib.pyplot as plt
    name = _lexikon_name(lexikon)
    if name == "EmoLex-Emotionen":
        zaehler = Counter()
        for z in _lade_tagebuch():
            for _i, wort, grundform, wert, _q in _bewerte(z["text"], name, 0, eigene_woerter)["treffer"]:
                for g in wert:
                    zaehler[(grundform.lower(), g)] += 1
        zeilen = "".join(f"<tr><td>{html.escape(w)}</td><td>{g.capitalize()}</td><td>{n}</td></tr>"
                         for (w, g), n in zaehler.most_common(int(anzahl)))
        _zeige(("<p>Häufigste Emotionswörter im Theresienstädter Tagebuch</p>"
                     "<table class=\"lex\"><tr><th>Wort</th><th>Emotion</th><th>wie oft</th></tr>"
                     + zeilen + "</table>"))
        return

    beitrag, haeufig = Counter(), Counter()
    for z in _lade_tagebuch():
        for _i, wort, grundform, wert, _q in _bewerte(z["text"], name, 0, eigene_woerter, verneinung)["treffer"]:
            v = wert[0] if name == "NRC-VAD" else wert
            beitrag[grundform.lower()] += v
            haeufig[grundform.lower()] += 1
    anzahl = int(anzahl)
    pos = [w for w, v in beitrag.most_common() if v > 0][:anzahl]
    neg = [w for w, v in sorted(beitrag.items(), key=lambda kv: kv[1]) if v < 0][:anzahl]

    fig, achsen = plt.subplots(1, 2, figsize=(11, max(3, anzahl * 0.32)))
    for ax, woerter, farbe, titel in [(achsen[0], neg, "#c0392b", "am stärksten negativ"),
                                       (achsen[1], pos, "#2e8b57", "am stärksten positiv")]:
        woerter = woerter[::-1]
        ax.barh([f"{w} ({haeufig[w]}×)" for w in woerter], [abs(beitrag[w]) for w in woerter], color=farbe)
        ax.set_title(titel)
        ax.set_xlabel("Gewicht im ganzen Tagebuch (Wert × Häufigkeit)")
    fig.suptitle(f"Welche Wörter bestimmen das Ergebnis von {name}?")
    fig.tight_layout()
    plt.show()


@_freundlich
def finde_im_tagebuch(wort, anzahl=10):
    """Zeigt Stellen im Tagebuch, an denen ein Wort vorkommt."""
    wort = str(wort).strip().lower()
    if not wort:
        raise Hinweis("Bitte ein Wort zwischen die Anführungszeichen schreiben.")
    funde = []
    for z in _lade_tagebuch():
        if any(wort in (w.lower(), g.lower()) for w, g in _woerter(z["text"])):
            funde.append(z)
    zeilen = "".join(f"<tr><td>{z['datum']}</td><td>{html.escape(z['text'])}</td></tr>"
                     for z in funde[:int(anzahl)])
    _zeige((f"<p>„{html.escape(wort)}“ kommt in <b>{len(funde)}</b> Chunks vor. "
                 f"Die ersten {min(len(funde), int(anzahl))}:</p>"
                 "<table class=\"lex\"><tr><th>Datum</th><th>Chunk</th></tr>" + zeilen + "</table>"))

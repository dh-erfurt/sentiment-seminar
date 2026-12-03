# Sentiment- und Emotionslexika ausprobieren

Jupyter-Notebook für das Seminar »Sentiment- und Emotionsanalyse von Selbstzeugnissen zum Holocaust« (Professur für Digital Humanities, FH Erfurt, WiSe 2026/27).

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/OWNER/REPO/HEAD?urlpath=lab/tree/Sentiment-Lexika.ipynb)

Ein Klick auf den Binder-Knopf öffnet das Notebook im Browser, ohne Installation. Beim allerersten Start kann das einige Minuten dauern.

## Inhalt

- `Sentiment-Lexika.ipynb`: das Notebook (Teil 1 und 2 für die Sitzung am 7.12., Teil 3 für den 14.12.)
- `werkzeuge.py`: die Technik hinter dem Notebook (vereinfachter lexikonbasierter Ansatz: Tokenisierung, Lemmatisierung mit spaCy, Nachschlagen, Mitteln)
- `daten/uebung.csv`: 35 Chunks aus dem Theresienstädter Tagebuch von Martha Glass mit Goldstandard
- `daten/theresienstadt.csv`: alle Chunks des Theresienstädter Tagebuchs (nur Text und Datum)
- `daten/gold_monate.csv`: Goldstandard-Sentiment je Monat (aggregiert)
- `lexika/sentiws/`: SentiWS 2.0 (CC BY-NC-SA 3.0)

Die NRC-Lexika (EmoLex, NRC-VAD) sind nicht enthalten, weil sie nicht weitergegeben werden dürfen. Das Notebook lädt sie beim ersten Gebrauch von https://saifmohammad.com herunter.

## Lokal starten

```bash
pip install -r requirements.txt jupyterlab
jupyter lab Sentiment-Lexika.ipynb
```

## Quellen

- Daten aus dem Projekt „Sentimentanalyse zwischen Erkenntnisgewinn und Verfälschung? Eine Fallstudie zu Selbstzeugnissen zum Holocaust und seiner Nachgeschichte“
- SentiWS: Remus/Quasthoff/Heyer, LREC 2010
- This notebook makes use of the NRC Emotion Lexicon and the NRC VAD Lexicon, created by Saif M. Mohammad (and Peter D. Turney) at the National Research Council Canada: http://saifmohammad.com/WebPages/lexicons.html

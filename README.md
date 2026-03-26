# Streamlit Sentiment Deployment

Diese Anwendung ist aus dem Notebook `jupiter-notebooks/distilbert-sentiment.ipynb` entstanden.
Das Ziel war, den Notebook-Workflow in ein uebersichtliches Streamlit-Deployment zu ueberfuehren, damit Training, Evaluierung, Inferenz und API-Nutzung nicht nur zellenweise im Notebook, sondern als durchgaengige Anwendung nutzbar sind.

## Zweck

Die App bietet einen besseren Ueberblick ueber den DistilBERT-Sentiment-Workflow und bringt die wichtigsten Schritte des Notebooks in ein Streamlit-Framework:

- Datensatz laden und Klassenverteilung pruefen
- DistilBERT-Modell vorbereiten oder lokal geladenes Modell verwenden
- Training direkt in der UI starten und bei Bedarf stoppen
- Trainingsfortschritt mit Kennzahlen und Verlaufsgrafiken verfolgen
- Evaluierung mit Bericht, Klassenmetriken und Konfusionsmatrizen ausfuehren
- Eigene Texte interaktiv klassifizieren
- lokalen API-Dienst fuer `/health` und `/classify` bereitstellen

## Bezug zum Notebook

Das ursprüngliche Notebook `jupiter-notebooks/distilbert-sentiment.ipynb` enthaelt den fachlichen Kern:

- Laden und Filtern des Datensatzes `dair-ai/emotion`
- Label-Mapping auf die Zielklassen `aergerlich`, `freude`, `normal`, `angst`
- Fine-Tuning von `distilbert-base-uncased`
- Evaluierung des trainierten Modells
- Inferenz auf eigenen Texten
- Bereitstellung einer API

Die Streamlit-App uebernimmt diese Logik und strukturiert sie in eine bedienbare Oberflaeche mit getrennten Bereichen fuer Training, Evaluierung, Inferenz und API.

## Was das Streamlit-Deployment verbessert

Im Vergleich zum Notebook bietet die App einen klareren operativen Ablauf:

- zentrale Konfiguration in der Seitenleiste
- wiederverwendbarer Modellordner fuer lokales Arbeiten
- optionales Training statt verpflichtendem Retraining
- Fortschrittsanzeige fuer laufendes Training
- Stop-Funktion fuer das Training
- editierbare API-Test-Payload direkt in der UI
- API-Status, API-Neustart und API-Stop in der Anwendung

Damit eignet sich die App besser fuer wiederholte Tests, Demonstrationen und lokale Deployments als das ursprüngliche Notebook.

## Funktionsumfang

- Daten- und Klassenueberblick
- DistilBERT-Training und Speichern
- Evaluierung mit Klassifikationsbericht
- absolute und normalisierte Konfusionsmatrix
- interaktive Inferenz fuer eigene Saetze
- heuristische Zusatzklasse `luege`
- lokaler Ray-Serve-API-Dienst mit `/health` und `/classify`
- Streamlit-Oberflaeche als kompakter Einstieg in den Notebook-Workflow

## Bedienablauf

1. Streamlit-App starten
2. Modellpfad und Trainingsparameter in der Seitenleiste setzen
3. Daten und Modell vorbereiten
4. optional Training ausfuehren oder vorhandenes Modell laden
5. Evaluierung aufrufen
6. eigene Texte im Inferenz-Tab testen
7. API-Tab fuer Health-Check, Klassifikation und API-Verwaltung nutzen

## Start der Streamlit-App

Starte den Befehl aus dem App-Ordner:

```bash
streamlit run app.py
```

## Start des API-Diensts

Die App kann den API-Dienst automatisch mitstarten. Alternativ kann der Dienst separat gestartet werden:

```bash
.venv/bin/python serve_api.py
```

## Wichtige UI-Optionen

In der Seitenleiste koennen unter anderem folgende Werte gesetzt werden:

- Modellpfad
- `Max Token Laenge`
- Anzahl der Epochen
- `Train Batch Size`
- `Eval Batch Size`
- optionales Training
- erzwungenes Retraining
- automatischer API-Start

`Max Token Laenge` bestimmt, wie viele Tokens ein Text maximal nach der Tokenisierung enthalten darf. Laengere Texte werden abgeschnitten, kuerzere Texte aufgefuellt. Hoehere Werte behalten mehr Inhalt, brauchen aber mehr Speicher und Rechenzeit.

`Learning Rate` steuert, wie stark die Modellgewichte pro Trainingsschritt angepasst werden. Bei vortrainierten Transformer-Modellen wie DistilBERT sind kleine Werte wie `2e-5` ueblich, damit das gelernte Vorwissen beim Fine-Tuning nicht zu stark ueberschrieben wird. Im code "learning_rate": 2e-5 festgelegt.

## Modellpfad

Standardmaessig wird das Modell unter `models/sentiment-model` gespeichert.
Optional kann die Umgebungsvariable `SENTIMENT_MODEL_DIR` auf einen anderen schreibbaren Pfad gesetzt werden.

## Projektstruktur

- `app.py`
	Streamlit-Oberflaeche fuer Training, Evaluierung, Inferenz und API-Verwaltung.

- `sentiment_app/core.py`
	Kernlogik aus dem Notebook: Daten, Tokenisierung, Training, Evaluierung und Inferenz.

- `serve_api.py`
	Separater API-Dienst auf Basis von Ray Serve und FastAPI.

- `requirements.txt`
	Python-Abhaengigkeiten fuer das Deployment.

## Geeignet fuer

Diese Umsetzung ist sinnvoll, wenn der Notebook-Inhalt nicht nur explorativ, sondern als lokale Anwendung nutzbar sein soll:

- fuer Demos
- fuer wiederholte Trainingslaeufe
- fuer schnellere Evaluierung verschiedener Parameter
- fuer lokale API-Tests
- fuer einen besseren Ueberblick ueber den gesamten DistilBERT-Workflow

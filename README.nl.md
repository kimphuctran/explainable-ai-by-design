# AI die vanaf het ontwerp uitlegbaar is

[English](README.md) · [Français](README.fr.md) · **Nederlands** · [Tiếng Việt](README.vi.md)

## Statistische en meetkundige grondslagen

**Kim Phuc Tran** · ENSAIT – Université de Lille · GEMTEX

Hoe bouwt u een voorspeller waarvan de getoonde onderdelen ook echt in de berekening voorkomen? Dit materiaal combineert additieve modellen, vormbeperkingen, meetkundige voorbeelden en een aanpak voor tabelgegevens. De twee reproduceerbare toepassingen zijn industriële oppervlakte-inspectie en classificatie van patiënten en controlepersonen op basis van biochemische metingen.

De software, notebooks, schema’s, referentiegegevens met bronvermelding en numerieke resultaten staan hier. Het manuscript, de bewerkbare boekbestanden en de volledige uitwerkingen worden apart verspreid.

## Eerste toepassing

Gebruik Python 3.12 vanuit de projectmap. Activeer de omgeving in Windows met `.venv\Scripts\activate`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
python code/csv_workflow.py fit --data code/examples/coimbra.csv --schema code/examples/coimbra.schema.json --output runs/coimbra
python code/csv_workflow.py predict --data code/examples/coimbra.csv --bundle runs/coimbra/model.json --output runs/coimbra_reload
```

Met `fit` past u de opgegeven procedure toe en beoordeelt u die. Met `predict` laadt u het model opnieuw. Voorspellingen op trainingsrijen controleren de interoperabiliteit en leveren geen nieuwe onafhankelijke evaluatie op.

Kopieer voor eigen gegevens een schema uit [`code/examples/`](code/examples/). Geef het doel, de meeteenheden en een splitsing op die past bij het voorspelmoment. Raadpleeg het [formele schema](code/domain.schema.json) en de [toepassingsgids](APPLICATION_GUIDE.md).

## Materiaal

| Materiaal | Onderwerp |
|---|---|
| [Interactieve score](https://kimphuctran.github.io/explainable-ai-by-design/?lang=nl) | Metingen, ontbrekende waarden en restterm met teken in een gesimuleerde score |
| [01 · Werkelijke gegevens](code/01_Real_Data_Comparison.ipynb) | Gelijke splitsingen, modelvergelijking en opbouw van de score |
| [02 · Vormbeperkingen](code/02_Shape_Constraints.ipynb) | Juiste en verkeerd gekozen beperkingen |
| [03 · Meetkunde](code/03_Manifold_Design.ipynb) | Coördinaten, raakrichtingen en gedrag buiten het gegevensbereik |
| [04 · Overdracht](code/04_Transfer_Workflow.ipynb) | CSV-schema’s, herladen, ontbrekende waarden en splitsen naar groep of tijd |
| [Python-programma’s](code/) | Schatters, opdrachten en controles |
| [Resultaten](results/) | Uitkomsten per deelverzameling, instellingen, diagnostiek en figuren |

Het [rekenprotocol](code/README.md) beschrijft de vergelijkingen en beoordelingscriteria.

## Lokale toepassing

Start vanuit de projectmap een server voor `docs/`.

```bash
python -m http.server 8000 --directory docs
```

Open `http://localhost:8000`. De gesimuleerde industriële score heeft expliciete eenheden, een regel voor een ontbrekende sensor en een deterministische grens voor meettoleranties. De modellen voor de referentiegegevens staan hier los van. Controleer de berekening met Node.js 20 of hoger.

```bash
node docs/model.test.js
```

De tests controleren de reconstructie, de restterm, ontbrekende waarden, invoer en variaties binnen de meetgrenzen. Er zijn geen npm-pakketten of bouwstappen nodig. GitHub Pages kan `docs/` rechtstreeks publiceren.

## Controleren en herhalen

Controleer de opgeslagen resultaten zonder de modellen opnieuw te schatten.

```bash
python code/run_all.py --verify-only
```

Voer alle numerieke studies opnieuw uit.

```bash
python code/run_all.py
```

Voer alle vier de notebooks uit.

```bash
python code/run_all.py --notebooks
```

Het eerste notebook toont standaard opgeslagen resultaten. Schakel `RUN_FULL_BENCHMARK` in voor de veel langere, volledige geneste vergelijking. De volgende twee herhalen de kleinere studies. Het vierde traint twee modellen op CSV-gegevens en controleert de overdracht. Na installatie van de vastgelegde versies werken de berekeningen offline. Houd `code/` en `results/` naast elkaar.

## Resultaten interpreteren

De constante en de componenten van een additief model reconstrueren de score tot op numerieke precisie. Voorspelkwaliteit, stabiliteit bij opnieuw schatten, wetenschappelijke betekenis en bruikbaarheid voor mensen vragen elk een aparte beoordeling. Soms voorspelt een minder transparant model beter.

Steel Plates Faults bevat zeven foutklassen en geen klasse voor foutvrije platen. Breast Cancer Coimbra bevat 116 geselecteerde patiënt- en controlewaarnemingen. Het positieve label duidt de patiëntengroep aan. De kansen uit deze retrospectieve vergelijking zijn niet gevalideerd voor prospectieve screening.

## Licenties en bronvermelding

De oorspronkelijke code valt onder de [MIT-licentie](LICENSE). Voor de UCI-gegevens geldt **CC BY 4.0**. Behoud de bronvermeldingen uit [`code/data/`](code/data/) ook in afgeleide tabellen. Externe pakketten hebben eigen licenties.

Gebruik [CITATION.cff](CITATION.cff) en vermeld de gebruikte commit. De [literatuurlijst](REFERENCES.md) bevat vijf mede door de auteur geschreven XAI-artikelen die de onderzoeksvragen hebben geïnspireerd. De experimenten uit die artikelen worden hier niet herhaald.

[Website van de auteur](https://sites.google.com/view/kim-phuc-tran) · [ORCID](https://orcid.org/0000-0002-6005-1497) · [Probleem melden](https://github.com/kimphuctran/explainable-ai-by-design/issues)

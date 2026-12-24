# Une IA explicable dès sa conception

[English](README.md) · **Français** · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

## Fondements statistiques et géométriques

**Kim Phuc Tran** · ENSAIT – Université de Lille · GEMTEX

Comment construire un prédicteur dont les composantes affichées participent réellement au calcul ? Ce complément informatique réunit modèles additifs, contraintes de forme, exemples géométriques et traitement de tableaux de données. Deux applications reproductibles portent sur l’inspection de surfaces industrielles et la classification cas-témoins à partir de mesures biochimiques.

Le dépôt contient les logiciels, notebooks, schémas, données de référence avec leurs sources et résultats numériques. Le manuscrit, les fichiers éditables du livre et le corrigé complet sont diffusés séparément.

## Première application

Utilisez Python 3.12 depuis le répertoire du projet. Sous Windows, activez l’environnement avec `.venv\Scripts\activate`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
python code/csv_workflow.py fit --data code/examples/coimbra.csv --schema code/examples/coimbra.schema.json --output runs/coimbra
python code/csv_workflow.py predict --data code/examples/coimbra.csv --bundle runs/coimbra/model.json --output runs/coimbra_reload
```

La commande `fit` ajuste et évalue la procédure déclarée. La commande `predict` recharge le modèle. Réutiliser des lignes d’entraînement vérifie l’interopérabilité sans fournir de nouvelle évaluation indépendante.

Pour vos données, copiez un schéma de [`code/examples/`](code/examples/). Précisez la cible, les unités et une séparation des données adaptée au moment de la prédiction. Consultez le [schéma formel](code/domain.schema.json) et le [guide d’application](APPLICATION_GUIDE.md).

## Ressources

| Ressource | Objet |
|---|---|
| [Score interactif](https://kimphuctran.github.io/explainable-ai-by-design/?lang=fr) | Mesures, valeurs manquantes et reste signé d’un score simulé |
| [01 · Données réelles](code/01_Real_Data_Comparison.ipynb) | Mêmes partitions, comparaison des modèles et décomposition du score |
| [02 · Contraintes de forme](code/02_Shape_Constraints.ipynb) | Contraintes correctes ou mal spécifiées |
| [03 · Géométrie](code/03_Manifold_Design.ipynb) | Coordonnées, tangentes et comportement hors du support |
| [04 · Transfert](code/04_Transfer_Workflow.ipynb) | Schémas CSV, rechargement, valeurs manquantes et séparation par groupe ou date |
| [Programmes Python](code/) | Estimateurs, commandes et vérifications |
| [Résultats](results/) | Scores par partition, configuration, diagnostics et figures |

Le [protocole de calcul](code/README.md) détaille les comparaisons et les critères d’évaluation.

## Application locale

Servez le dossier `docs/` depuis la racine du projet.

```bash
python -m http.server 8000 --directory docs
```

Ouvrez `http://localhost:8000`. Le score industriel synthétique précise les unités, la règle applicable à un capteur manquant et une borne déterministe liée aux tolérances de mesure. Les modèles ajustés aux données de référence sont distincts. Vérifiez le calcul avec Node.js 20 ou plus récent.

```bash
node docs/model.test.js
```

Les tests couvrent la reconstruction, le reste signé, les valeurs absentes, la validation des entrées et les perturbations dans les limites de mesure. Aucun paquet npm ni compilation préalable n’est nécessaire. GitHub Pages peut servir le dossier `docs/` directement.

## Vérification et reproduction

Vérifiez les résultats enregistrés sans réajuster les modèles.

```bash
python code/run_all.py --verify-only
```

Relancez toutes les études numériques.

```bash
python code/run_all.py
```

Exécutez les quatre notebooks.

```bash
python code/run_all.py --notebooks
```

Le premier notebook affiche par défaut les résultats enregistrés. Activez `RUN_FULL_BENCHMARK` pour répéter la comparaison imbriquée complète, beaucoup plus longue. Les deux suivants relancent les petites études et le quatrième effectue deux ajustements CSV avec tests de transfert. Après installation des versions indiquées, les calculs fonctionnent hors ligne. Gardez `code/` et `results/` côte à côte.

## Interpréter les résultats

La constante et les composantes d’un modèle additif permettent de reconstruire son score à la précision numérique près. La qualité prédictive, la stabilité après réajustement, le sens scientifique et l’utilité pour une personne doivent être évalués séparément. Un modèle moins transparent prédit parfois mieux.

Steel Plates Faults distingue sept classes de défauts sans classe de pièces intactes. Breast Cancer Coimbra rassemble 116 observations sélectionnées dans une étude cas-témoins. La classe positive désigne les patientes. Ces probabilités issues d’une comparaison rétrospective ne sont pas validées pour un dépistage prospectif.

## Licences et citation

Le code original est sous [licence MIT](LICENSE). Les données UCI conservent la licence **CC BY 4.0** et les mentions de source de [`code/data/`](code/data/), y compris pour les tableaux dérivés. Les paquets externes ont leurs propres licences.

Citez le logiciel avec [CITATION.cff](CITATION.cff) et précisez le commit. Les [références](REFERENCES.md) comprennent cinq articles coécrits sur l’IA explicable qui ont inspiré les questions étudiées. Le dépôt ne reproduit pas leurs expériences.

[Site de l’auteur](https://sites.google.com/view/kim-phuc-tran) · [ORCID](https://orcid.org/0000-0002-6005-1497) · [Signaler un problème](https://github.com/kimphuctran/explainable-ai-by-design/issues)

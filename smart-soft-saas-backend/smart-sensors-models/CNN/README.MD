# CNN 1D — régression des concentrations de gaz

## Objectif

Ce module entraîne un réseau convolutif 1D (`GasCNN`) pour estimer la concentration d’un gaz à partir de mesures de capteurs et de variables calendaires. Une entrée est une fenêtre de 24 observations horaires qui se termine à l’heure prédite. Dans le benchmark partagé, la cible est la concentration du gaz à cette même heure (`prediction_horizon = 0`).

Les tâches disponibles sont `co`, `nox`, `so2` et `o3`. CO et NOx utilisent AirQualityUCI ; SO2 et O3 utilisent les données PRSA, avec une station identifiée séparément.

## Architecture

`GasCNN` reçoit un tenseur de forme `(batch, n_features, window_size)`. Le nombre de variables et la taille de fenêtre sont lus dans la préparation et le checkpoint ; ils ne sont pas fixés dans le réseau.

L’architecture de départ, configurée par `conv_channels=(32, 64)`, est :

1. `Conv1D(n_features → 32, kernel_size=3, padding=1)` puis ReLU ;
2. `MaxPool1D(kernel_size=2)` pour réduire de moitié la résolution temporelle ;
3. `Conv1D(32 → 64, kernel_size=3, padding=1)` puis ReLU ;
4. `AdaptiveAvgPool1D(1)` pour résumer les activations sur l’axe temporel ;
5. une couche linéaire `64 → 1`, sans activation finale, pour la régression.

La sortie a la forme `(batch,)` et représente une valeur continue. L’entraînement utilise l’erreur quadratique moyenne (`MSELoss`) et Adam.

## Données et protocole commun

Le CNN utilise `prepare_dataset()` et `adapt_for_model(..., "cnn")` dans `utils/`. Il ne refait ni le nettoyage, ni le découpage, ni la normalisation. La configuration de référence est [`configs/shared_benchmark.json`](../../../configs/shared_benchmark.json) :

- fenêtres de 24 heures, pas de 1 heure, cible à l’heure courante ;
- séparation chronologique 70 % / 15 % / 15 % sur l’axe temporel partagé, avant le filtrage des cibles ;
- frontières temporelles communes aux stations PRSA ;
- transformations et scaler ajustés uniquement sur l’entraînement ; contexte remis à zéro entre partitions ;
- variables optionnelles de l’ingénierie de features désactivées.

Les fenêtres incomplètes, les ruptures horaires, les frontières de station ou de partition et les entrées non résolues ne sont pas mélangées silencieusement. Le jeu de test ne sert ni à choisir les hyperparamètres ni à arrêter l’entraînement.

Les variables d’entrée par défaut sont au nombre de 14 pour CO/NOx et de 18 pour SO2/O3. La direction du vent PRSA est encodée par les utilitaires partagés. L’ordre exact et le schéma sont sauvegardés avec le run.

## Environnement et commandes

Les commandes ci-dessous sont à exécuter depuis la racine du dépôt, dans PowerShell. Elles exposent `utils/` via `PYTHONPATH`, selon la convention du README du projet.

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')
```

### Entraînement

`train.py` accepte `--dataset` (une ou plusieurs tâches), `--epochs`, `--batch-size`, `--learning-rate` et `--patience`. Par défaut, il entraîne les quatre tâches avec 20 époques maximum, des lots de 64, un taux d’apprentissage de 0,001 et une patience de 5 époques. Les canaux convolutionnels restent `(32, 64)` dans l’interface CLI.

```powershell
.\.venv\Scripts\python.exe smart-soft-saas-backend\smart-sensors-models\CNN\train.py --dataset co nox so2 o3
```

Par exemple, pour entraîner CO avec des valeurs explicites :

```powershell
.\.venv\Scripts\python.exe smart-soft-saas-backend\smart-sensors-models\CNN\train.py --dataset co --epochs 20 --batch-size 64 --learning-rate 0.001 --patience 5
```

Après chaque époque, la perte de validation est calculée. Le meilleur `state_dict` est choisi selon cette perte ; l’entraînement s’arrête si elle ne s’améliore pas pendant `patience` époques. La perte d’entraînement est MSE et l’optimiseur est Adam.

### Optimisation des hyperparamètres

`optimize.py` effectue une recherche aléatoire déterministe sans remise : 8 configurations distinctes sont tirées parmi les 36 combinaisons possibles de taux d’apprentissage, taille de lot et patience. Les espaces sont `learning_rate ∈ {0.0001, 0.0005, 0.001, 0.002}`, `batch_size ∈ {32, 64, 128}` et `patience ∈ {3, 5, 7}`. Les époques restent fixées à 20 et les canaux à `(32, 64)`. La graine de recherche vaut 2026 par défaut et peut être changée avec `--optimization-seed`.

La sélection minimise la meilleure MSE de validation enregistrée par chaque entraînement. Le code prépare le dataset une fois puis réutilise le même objet préparé pour les essais. Le jeu de test n’est pas utilisé par la recherche.

```powershell
.\.venv\Scripts\python.exe smart-soft-saas-backend\smart-sensors-models\CNN\optimize.py --dataset co --optimization-seed 2026
```

### Évaluation finale

`evaluate.py` exige un run explicite (`--run`) : identifiant unique ou chemin du dossier du run. `--batch-size` est facultatif et vaut 256 par défaut.

```powershell
.\.venv\Scripts\python.exe smart-soft-saas-backend\smart-sensors-models\CNN\evaluate.py --run "<identifiant-ou-chemin-du-run-CNN>" --batch-size 256
```

L’évaluation reconstruit et vérifie les données et artefacts du run source, charge son meilleur checkpoint, puis prédit uniquement sur la partition test, par lots. Elle calcule les métriques de régression partagées : MAE, MSE, RMSE, NRMSE, R², corrélation de Pearson, erreur moyenne signée (`actual - predicted`), erreur absolue médiane et maximale, ainsi que la couverture des prédictions. Pour SO2 et O3, elle calcule aussi les métriques par station. Le test mesure la performance finale après les choix effectués avec l’entraînement et la validation ; il ne sert pas à sélectionner ces choix.

## Inférence en flux

`CNNInference` charge un run CNN réel terminé, vérifie son architecture et l’ordre des features, puis recharge le prétraitement et le scaler sauvegardés. Il ne réentraîne pas le modèle.

Chaque appel à `update()` reçoit un timestamp sans fuseau, aligné sur l’heure, et un dictionnaire `measurements` contenant les colonnes prédictrices brutes configurées pour la tâche. La concentration réelle cible n’est pas requise et n’est pas une entrée du réseau. Pour PRSA, fournir aussi `station`; les historiques de fenêtres sont isolés par station. AirQualityUCI correspond à un flux unique par instance.

```python
from pathlib import Path
import sys

# Exécuter cet exemple depuis la racine du dépôt.
CNN_DIRECTORY = (Path.cwd() / "smart-soft-saas-backend" / "smart-sensors-models" / "CNN").resolve()
sys.path.insert(0, str(CNN_DIRECTORY))

from inference import CNNInference

# Remplacer par l'identifiant d'un run CO terminé, affiché par train.py.
run_directory = CNN_DIRECTORY / "results" / "co" / "<identifiant-du-run>"
sensor = CNNInference(run_directory)
result = sensor.update(
    timestamp="2024-01-01 00:00",
    measurements={
        "PT08.S1(CO)": 1000.0,
        "PT08.S2(NMHC)": 900.0,
        "PT08.S3(NOx)": 800.0,
        "PT08.S4(NO2)": 700.0,
        "PT08.S5(O3)": 600.0,
        "T": 15.0,
        "RH": 50.0,
        "AH": 0.7,
    },
)
```

Cet exemple ajoute le dossier CNN au chemin d’import Python et utilise les huit entrées CO dans l’ordre de `utils.config.AIR_FEATURES`. L’ordre du dictionnaire n’est pas utilisé pour réordonner le modèle — le pipeline sélectionne les colonnes à partir du schéma sauvegardé — mais cette présentation reprend l’ordre canonique du dataset. Remplacer `<identifiant-du-run>` par un run réel de `CNN/results/co/` dont le statut est `COMPLETED`.

Pour SO2, utiliser un run `so2`, fournir une station PRSA et les colonnes brutes dans l’ordre configuré :

```python
from pathlib import Path
import sys

# Exécuter cet exemple depuis la racine du dépôt.
CNN_DIRECTORY = (Path.cwd() / "smart-soft-saas-backend" / "smart-sensors-models" / "CNN").resolve()
sys.path.insert(0, str(CNN_DIRECTORY))

from inference import CNNInference

run_directory = CNN_DIRECTORY / "results" / "so2" / "<identifiant-du-run>"
sensor_so2 = CNNInference(run_directory)
result_so2 = sensor_so2.update(
    timestamp="2024-01-01 00:00",
    station="Aotizhongxin",
    measurements={
        "PM2.5": 80.0,
        "PM10": 100.0,
        "NO2": 40.0,
        "CO": 1.2,
        "O3": 30.0,
        "TEMP": 10.0,
        "PRES": 1010.0,
        "DEWP": 2.0,
        "RAIN": 0.0,
        "wd": "N",
        "WSPM": 2.0,
    },
)
```

Pour la tâche O3, le schéma PRSA remplace le prédicteur `O3` de SO2 par `SO2` ; consulter le run ou `utils.config.get_dataset_config("o3").feature_columns` pour le contrat exact. L’application doit appeler `update()` une fois par observation horaire et par station. Les 23 premiers appels réchauffent la fenêtre ; le 24e peut produire une prédiction. Jusqu’à disposer de 24 observations horaires consécutives, le résultat indique `status="warming_up"` et `prediction=None`. Une rupture temporelle recommence la fenêtre de la station ; si une fenêtre complète contient encore une entrée non finie, le statut est `input_unavailable`. Une prédiction disponible est renvoyée sous `prediction`, avec le dataset, la cible, l’unité et le timestamp. La sortie du réseau n’est pas écrêtée ni remplacée par un fallback. `reset()` efface les historiques de flux de l’instance, sans recharger les poids.

## Artefacts produits

Les runs d’entraînement et d’évaluation sont créés sous :

```text
smart-soft-saas-backend/smart-sensors-models/CNN/results/<dataset_id>/<run_id>/
```

Un run d’entraînement contient notamment :

- `manifest.json` et `config.json` : identité, configuration, schéma et provenance ;
- `checkpoints/model.pt` : `state_dict` et configuration de l’architecture ;
- `preprocessing/preparation.joblib`, `preprocessing/scaler.joblib`, `preprocessing/feature_schema.json` et `preprocessing/metadata.json` ;
- `history.csv` : pertes d’entraînement et de validation par époque ;
- `training_summary.json` : époque retenue, meilleure perte de validation et résumé d’entraînement.

Un run d’évaluation est distinct du run source. Il enregistre `predictions.csv`, `metrics.json`, la provenance et la configuration d’évaluation, ainsi qu’un rapport `report.md`. Pour SO2/O3, `station_metrics.json` contient les résultats globaux et par station. Les artefacts source utiles (checkpoint, préparation et historique) sont également copiés dans ce nouveau run.

Les résumés d’optimisation sont séparés des runs :

```text
smart-soft-saas-backend/smart-sensors-models/CNN/optimization_results/<dataset_id>/<optimization_id>/optimization_summary.json
```

## Tests

Depuis la racine du dépôt, avec l’environnement `.venv` :

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')
.\.venv\Scripts\python.exe -m pytest smart-soft-saas-backend\smart-sensors-models\CNN -q
```

La suite comprend les tests du modèle, de l’entraînement, de l’évaluation, de l’optimisation et de l’inférence, avec des tests synthétiques pour les contrats qui ne nécessitent pas les datasets réels.

## R?sultats de r?f?rence et analyse finale

Les r?sultats ci-dessous correspondent aux quatre runs de r?f?rence conserv?s dans `results/`.
Les m?triques sont calcul?es sur la partition de test. La couverture des pr?dictions est de 100 % pour les quatre exp?riences.

| Gaz | Run de r?f?rence | Unit? | MAE | RMSE | NRMSE | R? |
|---|---|---:|---:|---:|---:|---:|
| CO | `20261201T175923-ad8334b212cf` | mg/m? | 0.341 | 0.485 | 0.0656 | 0.8514 |
| NOx | `20261201T202157-0a91e017ad0a` | ppb | 111.846 | 141.397 | 0.1514 | 0.3604 |
| SO2 | `20261201T233726-636889c227fc` | ?g/m? | 9.072 | 14.696 | 0.0491 | -0.1078 |
| O3 | `20261202T060541-2d9efe16daaa` | ?g/m? | 12.617 | 18.531 | 0.0371 | 0.8324 |

### Interpr?tation

- **CO** : bonne capacit? explicative sur le jeu de test, avec un R? d'environ 0.85.
- **NOx** : performance plus limit?e, avec un R? d'environ 0.36. Une am?lioration du mod?le et des variables d'entr?e reste possible.
- **SO2** : le R? n?gatif indique que le mod?le fait moins bien, sur cette partition, qu'une pr?diction constante ?gale ? la moyenne des valeurs r?elles. Ce r?sultat doit ?tre consid?r? comme une limite importante.
- **O3** : bonne capacit? explicative, avec un R? d'environ 0.83.

Les NRMSE sont des ratios et non des pourcentages dans les rapports produits. Les MAE et RMSE sont exprim?es dans l'unit? propre ? chaque cible. Il ne faut donc pas comparer directement leurs valeurs absolues entre les gaz.

Les r?sultats par station sont disponibles dans `station_metrics.json` pour SO2 et O3. Les rapports CO et NOx ne disposent pas de m?triques par station.

### Notebook d'analyse

Le notebook `notebooks/CNN_Complete_Analysis.ipynb` regroupe l'analyse des quatre exp?riences de r?f?rence : comparaison des valeurs mesur?es et pr?dites, courbes de perte, erreurs et r?sidus, ainsi que les visualisations par station lorsqu'elles sont disponibles.

Une version HTML export?e est ?galement disponible :
`notebooks/CNN_Complete_Analysis.html`.

Ces fichiers pr?sentent les r?sultats d?j? enregistr?s. Leur consultation ne lance pas de nouvel entra?nement ni de campagne de pr?diction.

### Inf?rence et persistance

Le module d'inf?rence permet de charger un run termin?, de v?rifier ses artefacts et de produire des estimations ? partir d'observations horaires successives. La gestion des historiques est s?par?e par station pour les datasets PRSA.

Le module de persistance v?rifie notamment les manifestes, les chemins d'artefacts et leurs empreintes, et prend en charge la sauvegarde et la r?cup?ration des r?sultats et de leur provenance.

### Supervision et simulation de d?fauts

Le projet comprend des m?canismes de supervision et des outils de simulation de d?fauts, accompagn?s de tests d?di?s. Les exp?riences de simulation ne sont pas assimil?es ? des mesures r?elles sur des capteurs physiques.

### Validation logicielle

Derni?re ex?cution compl?te de la suite de tests :

- 201 tests collect?s ;
- 200 tests r?ussis ;
- 1 test ignor? ;
- 0 ?chec.

Le test ignor? concerne la v?rification du rejet d'un chemin symbolique et d?pend des permissions de cr?ation de liens symboliques sous Windows.

Les tests couvrent notamment le mod?le, l'entra?nement, l'?valuation, l'optimisation, l'inf?rence, la simulation de d?fauts, la supervision et la persistance.

### Limites et perspectives

Les performances diff?rent selon le gaz et le dataset. Les r?sultats NOx et particuli?rement SO2 montrent qu'une architecture commune ne garantit pas des performances ?quivalentes sur toutes les cibles.

Les pistes d'am?lioration comprennent l'analyse des erreurs par station et par p?riode, l'?tude des variables d'entr?e, l'optimisation des hyperparam?tres et l'?valuation de variantes d'architecture. Toute comparaison future doit conserver le protocole de s?paration temporelle partag? et ?viter d'utiliser le jeu de test pour s?lectionner les mod?les.

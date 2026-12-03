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

## Résultats de référence et analyse finale

Les résultats ci-dessous correspondent aux quatre runs de référence conservés dans `results/`.
Les métriques sont calculées sur la partition de test. La couverture des prédictions est de 100 % pour les quatre expériences.

| Gaz | Run de référence | Unité | MAE | RMSE | NRMSE | R² |
|---|---|---:|---:|---:|---:|---:|
| CO | `20261201T175923-ad8334b212cf` | mg/m³ | 0.341 | 0.485 | 0.0656 | 0.8514 |
| NOx | `20261201T202157-0a91e017ad0a` | ppb | 111.846 | 141.397 | 0.1514 | 0.3604 |
| SO2 | `20261201T233726-636889c227fc` | µg/m³ | 9.072 | 14.696 | 0.0491 | -0.1078 |
| O3 | `20261202T060541-2d9efe16daaa` | µg/m³ | 12.617 | 18.531 | 0.0371 | 0.8324 |

### Interprétation

- **CO** : bonne capacité explicative sur le jeu de test, avec un R² d'environ 0.85.
- **NOx** : performance plus limitée, avec un R² d'environ 0.36. Une amélioration du modèle et des variables d'entrée reste possible.
- **SO2** : le R² négatif indique que le modèle fait moins bien, sur cette partition, qu'une prédiction constante égale à la moyenne des valeurs réelles. Ce résultat doit être considéré comme une limite importante.
- **O3** : bonne capacité explicative, avec un R² d'environ 0.83.

Les NRMSE sont des ratios et non des pourcentages dans les rapports produits. Les MAE et RMSE sont exprimées dans l'unité propre à chaque cible. Il ne faut donc pas comparer directement leurs valeurs absolues entre les gaz.

Les résultats par station sont disponibles dans `station_metrics.json` pour SO2 et O3. Les rapports CO et NOx ne disposent pas de métriques par station.

### Notebook d'analyse

Le notebook `notebooks/CNN_Complete_Analysis.ipynb` regroupe l'analyse des quatre expériences de référence : comparaison des valeurs mesurées et prédites, courbes de perte, erreurs et résidus, ainsi que les visualisations par station lorsqu'elles sont disponibles.

Une version HTML exportée est également disponible :
`notebooks/CNN_Complete_Analysis.html`.

Ces fichiers présentent les résultats déjà enregistrés. Leur consultation ne lance pas de nouvel entraînement ni de campagne de prédiction.

### Inférence et persistance

Le module d'inférence permet de charger un run terminé, de vérifier ses artefacts et de produire des estimations à partir d'observations horaires successives. La gestion des historiques est séparée par station pour les datasets PRSA.

Le module de persistance vérifie notamment les manifestes, les chemins d'artefacts et leurs empreintes, et prend en charge la sauvegarde et la récupération des résultats et de leur provenance.

### Supervision et simulation de défauts

Le projet comprend des mécanismes de supervision et des outils de simulation de défauts, accompagnés de tests dédiés. Les expériences de simulation ne sont pas assimilées à des mesures réelles sur des capteurs physiques.

### Validation logicielle

Dernière exécution complète enregistrée avant les dernières modifications STEP07 :

- 201 tests collectés ;
- 200 tests réussis ;
- 1 test ignoré ;
- 0 échec.

La suite ciblée `test_step07_fault_experiments.py` a également réussi après les dernières modifications STEP07 :

- 50 tests réussis ;
- 0 échec.

Le test ignoré concerne la vérification du rejet d'un chemin symbolique et dépend des permissions de création de liens symboliques sous Windows.

Les tests couvrent notamment le modèle, l'entraînement, l'évaluation, l'optimisation, l'inférence, la simulation de défauts, la supervision et la persistance.

## STEP07 — Supervision et détection de défauts

STEP07 évalue les alarmes face à des défauts **synthétiques** injectés dans une copie des observations. Ces scénarios testent le comportement logiciel; ils ne démontrent ni la fréquence de pannes réelles ni une performance industrielle.

`utils/fault_simulation.py` prend en charge six injections : `spike` (déplacement ponctuel), `offset` (décalage constant), `drift` (décalage progressif), `frozen` (répétition de la dernière valeur antérieure), `missing` (valeurs manquantes) et `disconnection` (mesure non reçue).

Le flux STEP07 actuel calibre par station un seuil résiduel et un seuil de différence passée (spike), uniquement avec les prédictions de validation antérieures à la borne exclusive `--calibration-end`. Le seuil résiduel est le quantile 0,99 des résidus absolus centrés. Le seuil spike est le quantile 0,99 des différences absolues entre mesures finies espacées exactement d'une heure. Les références sont gelées avant l'évaluation. Exécuter les tâches PRSA station par station pour isoler calibration et état du superviseur.

**L'implémentation actuelle n'injecte aucun défaut dans le jeu de test.** Elle calibre sur le début de la validation, puis évalue un scénario injecté dans une partie ultérieure de validation à partir de `--evaluation-start`. `--calibration-end` doit être antérieure ou égale au début de l'évaluation. `run_experiment` ne prédit pas sur la partition test et ne la modifie pas. Il s'agit d'une étude synthétique sur validation, pas d'une mesure de généralisation indépendante sur test.

Les épisodes d'alarme et les événements injectés sont appariés chronologiquement un à un selon leur chevauchement temporel. Le résultat rapporte TP/FP/FN par événement, précision, rappel, F1, taux d'observations en fausse alarme, couverture et délais de détection/récupération. Une alarme ou une candidate statistique n'est pas une panne confirmée : `confirmed_fault` reste faux sans confirmation externe. Les valeurs suspectes ne sont pas corrigées automatiquement. Après une mesure manquante, `SensorSupervisor` efface les historiques de mesures et de résidus; il ne franchit pas l'interruption.

### Existing STEP07 experiment artifacts

Deux fichiers JSON historiques CO-spike existent sous `experiments/step07/`. Ils ont été générés par un ancien flux qui injectait dans la partition test. Ils sont conservés sans modification et ne représentent pas les résultats de l'implémentation actuelle.

| Gas | Fault | Experiment ID | Historical status | TP / FP / FN | Precision / recall / F1 | Known limitation |
|---|---|---|---|---|---|---|
| CO | spike | `co-spike-42` | exécuté | 0 / 22 / 1 | 0 / 0 / 0 | Spike injecté manqué; 22 épisodes FP; candidate de différence passée après une mesure manquante. |
| CO | spike | `co-spike-42-calibrated-20261203` | exécuté | 0 / 23 / 1 | 0 / 0 / 0 | Le seuil spike calibré sur validation n'a donné aucun TP; 23 épisodes FP, dont une candidate `past_difference`. |

Dans le scénario calibré, `event_start` vaut 03:00, mais la graine 42 sélectionne le point spike 05:00 dans l'intervalle de 24 heures. La mesure de 04:00 est manquante. Le reset de l'historique à 04:00 est donc la politique prévue; au point injecté de 05:00, il n'y a pas de mesure précédente pour le détecteur `past_difference`. À 06:00, la différence au retour du spike produit la candidate tardive, qui ne chevauche pas l'événement d'une observation. C'est une limite de cette combinaison politique/calibration/scénario, pas une preuve d'un défaut de reset. Le résidu seul n'a pas donné d'alarme sur l'observation injectée.

Ces fichiers couvrent uniquement CO-spike. Ne pas affirmer que les autres combinaisons gaz/défaut ont été expérimentées. Les seuils dédiés aux défauts `spike`, `offset` et `drift` ne sont pas entièrement validés dans le flux actuel; seuls les détecteurs résiduel et différence passée calibrés sont actifs. Un spike ponctuel peut ne pas satisfaire la persistance de deux observations, et un seuil calibré sur les différences ne garantit pas la détection de chaque amplitude injectée. Les alarmes `missing`/`disconnection` signalent une perte de disponibilité, pas une détection statistique du défaut.

Après avoir choisi des dates situées dans la validation, lancer explicitement un scénario :

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')
.\.venv\Scripts\python.exe smart-soft-saas-backend\smart-sensors-models\CNN\step07_fault_experiments.py `
  --dataset co --fault spike --run-id 20261201T175923-ad8334b212cf `
  --duration-hours 24 --magnitude-iqr 3 --seed 42 `
  --event-start "<validation-date-after-calibration>" `
  --calibration-end "<exclusive-validation-calibration-cutoff>" `
  --evaluation-start "<start-of-validation-evaluation-window>" `
  --write-result
```

Pour SO2/O3, ajouter `--station <nom-station>` et exécuter chaque station séparément. Sans `--write-result`, le résultat est seulement affiché. Aucun scénario ne se lance automatiquement. La commande utilise un checkpoint existant et calcule les sorties de l'expérience; elle ne réentraîne pas le CNN.

### Limites et perspectives

Les performances diffèrent selon le gaz et le dataset. Les résultats NOx et particulièrement SO2 montrent qu'une architecture commune ne garantit pas des performances équivalentes sur toutes les cibles.

Les pistes d'amélioration comprennent l'analyse des erreurs par station et par période, l'étude des variables d'entrée, l'optimisation des hyperparamètres et l'évaluation de variantes d'architecture. Toute comparaison future doit conserver le protocole de séparation temporelle partagé et éviter d'utiliser le jeu de test pour sélectionner les modèles.

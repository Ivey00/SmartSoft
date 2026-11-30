# SmartSoft · MLP de Manal

Le MLP (*perceptron multicouche*) estime la concentration du gaz à l’heure courante à partir des mesures de cette heure et des 23 heures précédentes. Il existe un modèle entraîné par gaz. Le code est développé dans `MLP/` sur la branche `MLP-By-Manal`.

## Architecture et données

`GasMLP` reçoit un lot de fenêtres aplaties dans l’ordre chronologique, avec les variables dans l’ordre du schéma commun à chaque heure. Les couches cachées sont denses et suivies de `ReLU`. La couche finale est linéaire et fournit un scalaire par fenêtre. Les tailles initiales des couches cachées sont 64 et 32.

| Tâches | Dataset | Variables par heure | Entrée par fenêtre |
|---|---|---:|---:|
| CO et NOx | AirQualityUCI | 14 | 336 |
| SO₂ et O₃ | Beijing PRSA | 18 | 432 |

Les variables sont définies dans `utils.config` et `utils.feature_engineering`. AirQualityUCI fournit cinq réponses de capteurs, la température et les humidités relative et absolue. PRSA fournit les autres polluants et les variables météorologiques, avec deux composantes pour la direction du vent. Les deux datasets utilisent les encodages cycliques de l’heure, du jour de semaine et du mois. La liste exacte et son ordre sont sauvegardés dans `preprocessing/feature_schema.json` pour chaque exécution.

Le [benchmark commun](../../../configs/shared_benchmark.json) fixe un découpage chronologique 70 % entraînement, 15 % validation, 15 % test, une fenêtre de 24 h, un pas d’une heure, un horizon 0 et la graine 42. Les fenêtres respectent les bornes de partition, les stations et les discontinuités horaires. Le scaler standard est ajusté sur l’entraînement. La cible reste dans son unité physique. `prepare_dataset` et `adapt_for_model` fournissent les mêmes échantillons et cibles que pour les autres architectures.

## Entraînement et optimisation

`train.py` utilise PyTorch sur CPU avec `Adam` et `MSELoss`. Seule la partition d’entraînement est mélangée entre les époques. La boucle de validation fige les poids. L’arrêt anticipé suit `validation_loss` et la persistance commune sauvegarde le checkpoint de l’époque où cette perte est minimale, ainsi que `history.csv`, la configuration et les objets de préparation.

| Configuration | Couches cachées | Taux d’apprentissage | Lot | Époques max. | Patience |
|---|---:|---:|---:|---:|---:|
| Initiale | 64 / 32 | 0,001 | 64 | 5 | 2 |
| A | 64 / 32 | 0,002 | 256 | 10 | 3 |
| B | 96 / 48 | 0,003 | 512 | 8 | 2 |

`optimize.py` compare deux configurations à la référence par gaz en réutilisant la même préparation. Les lots plus grands réduisent le nombre de mises à jour sur CPU. Le choix repose sur la plus faible MSE de validation. Plusieurs hyperparamètres varient ensemble, donc la comparaison porte sur la configuration complète.

| Gaz | MSE initiale de validation | Meilleure MSE de validation | Choix | Baisse de MSE |
|---|---:|---:|---|---:|
| CO | 0,618021 | 0,599563 | B | 2,99 % |
| NOx | 16 439,497667 | 16 109,206083 | A | 2,01 % |
| SO₂ | 144,719430 | 144,719430 | Initiale | 0,00 % |
| O₃ | 432,118534 | 419,827183 | A | 2,84 % |

## Évaluation finale

`evaluate.py` recharge les poids retenus sur validation et exécute une prédiction par fenêtre test, sans réentraînement. Les identifiants `sample_id` sont contrôlés dans l’ordre du benchmark. Les métriques communes sont calculées en unités physiques. La couverture est de 100 % des fenêtres acceptées, et chaque ligne du CSV conserve sa station, son horodatage et son identifiant.

| Gaz | Fenêtres test | Unité | MAE | RMSE | R² | Identifiant du dossier final |
|---|---:|---|---:|---:|---:|---|
| CO | 1 257 | mg/m³ | 0,349 | 0,485 | 0,852 | `20261130T202442-980bf8e68ffb` |
| NOx | 1 253 | ppb | 106,304 | 138,699 | 0,385 | `20261130T202450-2bf66cf5bbcf` |
| SO₂ | 57 601 | µg/m³ | 9,155 | 15,347 | −0,208 | `20261130T202516-0427a7455046` |
| O₃ | 57 296 | µg/m³ | 12,908 | 19,373 | 0,817 | `20261130T202550-2e0ca6752884` |

Sous `results/<gaz>/<identifiant>/`, `manifest.json` répertorie les artefacts et leurs empreintes SHA-256. Chaque dossier final contient `config.json`, `evaluation_provenance.json`, `predictions.csv`, `metrics.json`, `history.csv`, le checkpoint, les objets de préparation, le rapport, les figures PNG et les animations HTML. Les deux tâches PRSA incluent aussi les métriques et une figure par station. Les animations sont des extraits. Les scores couvrent toutes les fenêtres test acceptées.

## Inférence et supervision

L’application peut instancier `MLPInference` avec le chemin d’un dossier final complet, puis appeler `update()` pour chaque heure. L’appel accepte un dictionnaire de mesures brutes par nom de variable, le timestamp, la station pour PRSA, et la mesure physique optionnelle du gaz. Il renvoie un dictionnaire sérialisable en JSON comprenant notamment `estimated_value`, `sensor_status`, `output_value` et `output_source`.

```python
from inference import MLPInference

engine = MLPInference(
    "smart-soft-saas-backend/smart-sensors-models/MLP/results/co/"
    "20261130T202442-980bf8e68ffb"
)

result = engine.update(
    timestamp="2024-01-01T10:00:00",
    measurements={"PT08.S1(CO)": 1050, "PT08.S2(NMHC)": 950, "PT08.S3(NOx)": 900,
                  "PT08.S4(NO2)": 1400, "PT08.S5(O3)": 1000, "T": 20, "RH": 45, "AH": 1},
    measured_value=2.0,
)
```

Le service conserve l’instance entre les appels et sérialise ses mises à jour. Le transport web ou MQTT fournit des timestamps horaires sans fuseau, convertis au préalable vers l’horloge du benchmark, et des paquets strictement ordonnés par station. Une estimation est possible après 24 mesures horaires consécutives et suffisamment complètes. Une discontinuité réinitialise la fenêtre. Au redémarrage, l’instance doit reconstruire sa fenêtre avec un historique horaire ordonné. Aucun ajustement de normalisation n’est effectué pendant l’inférence.

`SensorSupervisor` gère les états et la source publiée. Par défaut, le MLP produit une estimation diagnostique et le remplacement automatique est désactivé. SO₂ reste en diagnostic uniquement. Avec remplacement explicitement activé pour un autre gaz, une estimation négative, des entrées indépendantes manquantes ou signalées, ou une fenêtre incomplète bloquent la substitution. Une anomalie statistique peut déclencher `SUSPECT`. L’état `FAULT` exige une confirmation externe.

Après une panne confirmée, la récupération automatique du superviseur exige des résidus calculés à partir d’estimations de confiance. En mode diagnostic seul, prévoir une réinitialisation explicite du flux après confirmation externe de la réparation. `reset()` efface la fenêtre et l’état de supervision de toutes les stations de l’instance.

`test_inference.py` vérifie les quatre checkpoints puis rejoue sur CO des scénarios synthétiques de fonctionnement normal, de mesure cible ou d’entrée manquante, de pic et de déconnexion confirmée. Les rapports de ces simulations sont sauvegardés sous `outputs/supervision/`. Les seuils de simulation sont illustratifs.

## Commandes PowerShell

Depuis la racine du dépôt SmartSoft, avec l’environnement de Manal sous Python 3.12.10 et les dépendances du projet installées. Adapte le chemin de l’interpréteur si l’environnement est ailleurs.

```powershell
$python = 'C:\Users\Admin\Desktop\SMARTPROJET\.venv\Scripts\python.exe'
$mlp = 'smart-soft-saas-backend/smart-sensors-models/MLP'
$env:PYTHONPATH = "$(Join-Path (Get-Location).Path 'smart-soft-saas-backend');$(Join-Path (Get-Location).Path $mlp)"

# Vérifications du MLP et replay synthétique
& $python -B -m pytest -o addopts= -p no:cacheprovider -q $mlp
& $python -B "$mlp/test_inference.py"

# Reproduire un entraînement initial CO dans un nouveau dossier de résultats
& $python -B "$mlp/train.py" --dataset co --epochs 5 --batch-size 64 --learning-rate 0.001 --patience 2

# Relancer les expériences à partir des références et sélections archivées
& $python -B "$mlp/optimize.py" --dataset co nox so2 o3
& $python -B "$mlp/evaluate.py" --dataset co nox so2 o3
```

Les commandes d’optimisation et d’évaluation utilisent les identifiants archivés `INITIAL_RUNS` et `SELECTION_RUNS`. Après un nouvel entraînement ou une nouvelle optimisation, ces références doivent être mises à jour explicitement si l’on souhaite évaluer les nouvelles exécutions. Une commande relancée crée une nouvelle exécution. Le tableau ci-dessus documente les dossiers finaux d’origine.

`results/`, `outputs/` et les caches sont ignorés par Git. Un nouveau clone doit recevoir les dossiers finaux complets, avec le manifeste, les poids et le prétraitement, pour exécuter les tests d’inférence ou démarrer l’intégration. Pour rejouer l’optimisation ou la sélection, fournir également les dossiers des références et des essais correspondants. Charger les fichiers Joblib uniquement depuis un dossier d’artefacts de confiance.

## Limites et perspectives

- CO et O₃ reproduisent bien les variations sur cette période test. NOx présente une sous-estimation moyenne d’environ 85,4 ppb. Le R² global négatif de SO₂ indique une erreur quadratique supérieure à celle de la référence constante égale à la moyenne du test.
- La sortie linéaire a donné 980 prédictions négatives pour SO₂ et 1 101 pour O₃ sur le test. Ces valeurs ont été conservées dans les métriques. Une sortie non négative ou un traitement de la cible pourrait être étudié dans une nouvelle expérience sur entraînement et validation, avec un test indépendant réservé à cette nouvelle comparaison.
- La comparaison des erreurs se fait par gaz et unité. Le benchmark mesure une période historique sur les capteurs et stations disponibles. Il ne valide pas les performances en conditions de panne réelle, en cas de dérive des capteurs ou avec un autre profil de stations.
- Avant d’autoriser un remplacement opérationnel, il reste à valider les seuils, la fiabilité sur des mesures indépendantes et les conversions d’unités du matériel. L’interface Python est testée. Le transport web/MQTT, la gestion des reconnexions et la validation sur ESP32 relèvent de l’intégration de l’équipe.

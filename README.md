# GestionsDechet — Vision par ordinateur pour la classification et la détection d'anomalies

![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7%2B-ee4c2c.svg)
![Vision par ordinateur](https://img.shields.io/badge/Domaine-Computer%20Vision-6f42c1.svg)
![Licence](https://img.shields.io/badge/License-MIT-yellow.svg)

**GestionsDechet** est un projet de vision par ordinateur consacré à l'analyse automatisée des déchets ménagers et assimilés. Il rassemble plusieurs approches de Deep Learning pour traiter deux problèmes complémentaires :

1. **La classification supervisée** de déchets appartenant à cinq catégories : `Canette`, `Organique`, `Plastique`, `Textile` et `Verre`.
2. **La détection d'anomalies et de données inconnues**, afin d'étudier la capacité d'un système à signaler des observations qui ne correspondent pas suffisamment aux catégories apprises.

Le projet est organisé autour de PyTorch pour les modèles et les boucles d'apprentissage. Le chargement, l'organisation et certaines transformations des données s'appuient sur NumPy, Pandas et Pillow.

> **Périmètre scientifique.** La classification fermée et la détection d'anomalies sont deux tâches différentes. Un classificateur à cinq sorties attribue nécessairement une classe connue à toute image présentée, même si celle-ci représente un objet inconnu. Les modules d'anomalie explorent des mécanismes complémentaires pour repérer ce type de situation ; ils ne doivent pas être confondus avec une sixième classe apprise par le classificateur.

---

## 1. Fonctionnalités et approches implémentées

### 1.1 Classification des déchets

Le dossier `src/classification/` regroupe plusieurs architectures et composants :

| Approche | Description | Fichier |
|---|---|---|
| CNN de référence | Réseau convolutionnel avec blocs Conv2D, BatchNorm, ReLU, pooling et tête dense. Entrées RGB, par défaut en 240 × 240. | `src/classification/cnn.py` — `WasteCNN` |
| CNN-GAP | Variante utilisant un Global Average Pooling pour réduire la dimension de la tête de classification et le nombre de paramètres. | `src/classification/cnn.py` — `WasteCNNGAP` |
| Tête locale CNN | Tête de classification pouvant être entraînée sur un backbone existant, avec possibilité de geler ses caractéristiques. | `src/classification/cnn.py` — `WasteCNNLocalHead` |
| MobileNetV3-Large | Architecture compacte pré-entraînée, adaptée à cinq catégories de déchets. | `src/classification/cnn.py` — `MobileNetV3Waste` |
| ResNet-50 | Réseau résiduel pré-entraîné sur ImageNet, adapté à la classification des déchets. La normalisation ImageNet est intégrée au `forward`. | `src/classification/cnn.py` — `ResNet50Waste` |
| I-JEPA | Modèle combinant encodeur de patches, prédicteur latent, target encoder mis à jour par EMA et tête de classification. | `src/classification/ijepa_model.py` |
| Masquage I-JEPA | Génération des régions de contexte et des blocs cibles, avec configurations de masquage et générateur de données. | `src/classification/ijepa.py` |

Les CNN personnalisés permettent d'étudier des architectures apprises sur le jeu de données cible. MobileNetV3 et ResNet-50 apportent des points de comparaison fondés sur le transfert d'apprentissage. I-JEPA explore l'apprentissage de représentations latentes à partir de prédictions entre régions de l'image, en complément de l'objectif de classification.

Les architectures ne sont pas directement interchangeables : elles peuvent avoir des tailles d'entrée, des prétraitements et des stratégies d'entraînement différents. Toute comparaison expérimentale doit donc expliciter ces choix et conserver des partitions de données identiques.

### 1.2 Détection d'anomalies et d'objets inconnus

Le dossier `src/anomaly_detection/` contient deux familles d'approches.

| Approche | Description | Fichier |
|---|---|---|
| VAE résiduel | Autoencodeur variationnel avec blocs résiduels, espace latent, terme de régularisation KL et erreur de reconstruction. | `src/anomaly_detection/vae.py` |
| Mémoire de caractéristiques I-JEPA | Extraction de caractéristiques globales ou par patches et construction d'une mémoire à partir d'exemples de référence. | `src/anomaly_detection/feature_bank.py` |
| Score de reconstruction | Calcul d'une erreur de reconstruction à partir du VAE. | `src/anomaly_detection/vae.py` |
| Détection dans l'espace des caractéristiques | Réduction de dimension par PCA, puis détection avec Isolation Forest ou One-Class SVM. | `src/anomaly_detection/feature_bank.py` |
| Seuils de décision | Évaluation de plusieurs seuils pour distinguer observations connues et anomalies. | `src/anomaly_detection/thresholds.py` |

Le VAE apprend à reconstruire les observations considérées comme normales. Une erreur de reconstruction élevée peut constituer un signal d'anomalie, mais elle ne garantit pas à elle seule qu'une image soit inconnue : le seuil doit être étudié sur des données de validation adaptées.

La mémoire de caractéristiques permet de comparer les représentations d'une image à celles d'exemples de référence. Les détecteurs fondés sur PCA, Isolation Forest ou One-Class SVM offrent une autre manière d'étudier les observations atypiques dans l'espace latent.

### 1.3 Prétraitement, entraînement et évaluation

| Module | Responsabilité |
|---|---|
| `src/preprocessing/data_loader.py` | Chargement des images, organisation des labels, encodage/décodage, ajout de données, sauvegarde et chargement des objets `Load_data`, création de partitions. |
| `src/preprocessing/sampling.py` | Sélection équilibrée d'un nombre d'images par classe et concaténation de jeux de données. |
| `src/utils/torch_training.py` | Entraînement des classificateurs, I-JEPA et VAE, gestion des checkpoints, early stopping et graines aléatoires. |
| `src/utils/model_eval.py` | Évaluation des classificateurs, métriques, matrices de confusion, comparaison de modèles et visualisation des historiques. |
| `src/utils/inference.py` | Préparation d'une image et fonctions de prédiction combinant discriminateur et classificateur. |
| `src/utils/paths.py` | Centralisation des chemins des données, modèles et résultats. |

---

## 2. Organisation du dépôt

```text
GestionsDechet/
├── data/                           # Données locales, non versionnées
│   ├── train/
│   │   └── dataset2.zip
│   ├── test/
│   │   ├── validation.zip
│   │   └── data_local.zip
│   └── anomalies/
│       └── detect_anomalie.zip
│
├── models/                         # Checkpoints PyTorch (.pth)
│   ├── classification/
│   └── anomaly_detection/
│       └── checkpoints/
│
├── notebooks/
│   ├── 01_classification_cnn.ipynb
│   ├── 02_classification_jepa.ipynb
│   ├── 03_anomalies_vae_residuel.ipynb
│   ├── 04_validation_modeles.ipynb
│   ├── legacy_tensorflow/          # Anciennes versions Keras
│   ├── archive/                    # Expériences historiques
│   └── assets/                     # Figures et ressources des notebooks
│
├── src/
│   ├── preprocessing/
│   │   ├── data_loader.py
│   │   └── sampling.py
│   ├── classification/
│   │   ├── cnn.py
│   │   ├── ijepa.py
│   │   └── ijepa_model.py
│   ├── anomaly_detection/
│   │   ├── vae.py
│   │   ├── feature_bank.py
│   │   └── thresholds.py
│   └── utils/
│       ├── paths.py
│       ├── torch_training.py
│       ├── model_eval.py
│       └── inference.py
│
├── results/
│   ├── figures/
│   └── metrics/
├── requirements.txt
├── LICENSE
└── README.md
```

Les répertoires `data/`, `models/` et `results/` sont destinés aux ressources et sorties locales. Les jeux de données et les checkpoints volumineux ne sont pas nécessairement versionnés avec le code.

---

## 3. Installation

### 3.1 Environnement Python

Depuis la racine du projet, sous Windows PowerShell :

```powershell
python -m venv .env
.\.env\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 3.2 Installation de PyTorch

Pour une machine équipée d'un GPU NVIDIA compatible avec CUDA 12.8, installer les wheels PyTorch correspondantes :

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Installer ensuite les autres dépendances du projet :

```powershell
python -m pip install -r requirements.txt
```

La version de `torchvision` doit être compatible avec celle de `torch`. Elle est notamment requise pour les modèles pré-entraînés MobileNetV3 et ResNet-50 ainsi que pour certaines transformations d'images.

Pour une installation CPU uniquement, utiliser la commande d'installation PyTorch adaptée à l'environnement, puis installer les dépendances restantes.

### 3.3 Vérification du GPU

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA disponible:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Les wheels PyTorch CUDA fournissent les bibliothèques d'exécution nécessaires. Pour exécuter les modèles PyTorch, il n'est généralement pas nécessaire d'installer séparément le CUDA Toolkit ou cuDNN. Le pilote NVIDIA doit toutefois être suffisamment récent et compatible.

---

## 4. Données

Les chemins sont centralisés dans `src/utils/paths.py`. Par défaut, le projet attend les archives suivantes :

```text
data/
├── train/
│   └── dataset2.zip
├── test/
│   ├── validation.zip
│   └── data_local.zip
└── anomalies/
    └── detect_anomalie.zip
```

Rôle prévu des jeux de données :

- `dataset2.zip` : corpus public utilisé pour développer et entraîner les modèles de classification ;
- `validation.zip` : données externes/locales utilisées pour les expériences de validation et d'adaptation ;
- `data_local.zip` : données locales destinées aux évaluations comparatives ;
- `detect_anomalie.zip` : données organisées pour les expériences de détection d'observations connues et inconnues.

Les chemins et le rôle exact de chaque partition doivent être confirmés dans le protocole de chaque expérience. En particulier, un jeu de test final ne doit pas être utilisé pour l'early stopping, le choix des hyperparamètres ou la sélection du checkpoint.

### Format des images

Les données chargées par `Load_data` sont généralement représentées sous forme de tableaux NumPy au format NHWC :

```text
(N, H, W, C)
```

Les utilitaires d'entraînement PyTorch convertissent les images en NCHW :

```text
(N, C, H, W)
```

Les valeurs de pixels sont converties en flottants et ramenées dans `[0, 1]` lorsque les données sont fournies dans `[0, 255]`. Les modèles pré-entraînés peuvent appliquer un prétraitement supplémentaire, comme la normalisation ImageNet utilisée par `ResNet50Waste`.

---

## 5. Exécution des notebooks

Lancer JupyterLab depuis la racine du dépôt :

```powershell
jupyter lab notebooks/
```

Ordre de lecture et d'exécution recommandé :

1. `01_classification_cnn.ipynb` — entraînement et comparaison des CNN de classification ;
2. `02_classification_jepa.ipynb` — apprentissage de représentations et classification avec I-JEPA ;
3. `03_anomalies_vae_residuel.ipynb` — apprentissage du VAE et étude des scores de reconstruction ;
4. `04_validation_modeles.ipynb` — validation et comparaison des approches.

Les notebooks `legacy_tensorflow/` conservent les versions historiques Keras à titre de référence. Ils ne constituent pas le parcours d'exécution PyTorch recommandé. Les expériences du dossier `archive/` sont également historiques.

> Les noms de notebooks ci-dessus décrivent l'organisation prévue du dépôt. Vérifier leur présence dans la version locale avant de les exécuter : certaines archives de code source peuvent ne contenir qu'une partie des notebooks.

---

## 6. Exemple d'utilisation

### 6.1 Charger les données et entraîner un CNN

```python
import torch

from src import Load_data
from src.utils.paths import DATASET_PUBLIC, CLS_MODELS_DIR
from src.classification.cnn import WasteCNN
from src.utils.torch_training import train_classifier

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

loader = Load_data.load_object(DATASET_PUBLIC)
loader.encodage()

(X_train, y_train), (X_val, y_val) = loader.create_data(
    test_size=0.2,
    shuffle=True,
)

model = WasteCNN(
    num_classes=len(loader.class_mapping_),
    input_size=X_train.shape[1],
)

model, history = train_classifier(
    model,
    X_train, y_train,
    X_val, y_val,
    epochs=100,
    batch_size=32,
    learning_rate=1e-4,
    checkpoint_path=CLS_MODELS_DIR / "waste_cnn.pth",
    device=device,
)
```

Dans cet exemple, la partition retournée comme validation sert au suivi de l'entraînement et à la sélection du checkpoint. Pour une publication scientifique, il est recommandé de conserver en plus un jeu de test indépendant, utilisé une seule fois pour l'évaluation finale.

### 6.2 Construire un VAE résiduel

```python
from src.anomaly_detection.vae import build_vae
from src.utils.torch_training import train_vae
from src.utils.paths import ANOMALY_MODELS_DIR

vae = build_vae(
    input_shape=(240, 240, 3),
    latent_dim=128,
    base=32,
    beta=1e-3,
)

vae, history = train_vae(
    vae,
    X_train,
    X_val,
    epochs=100,
    batch_size=16,
    learning_rate=1e-4,
    checkpoint_path=ANOMALY_MODELS_DIR / "residual_vae.pth",
    device=device,
)
```

Le jeu d'entraînement du VAE doit correspondre aux observations définies comme normales dans le protocole. Le choix du seuil d'anomalie doit être effectué sur une partition de validation dédiée.

### 6.3 Extraire des caractéristiques et entraîner un détecteur

```python
from src.anomaly_detection.feature_bank import (
    extract_global_features,
    fit_feature_detector,
    score_feature_detector,
)

features_train = extract_global_features(
    feature_model,
    X_train,
    device=device,
)

detector = fit_feature_detector(
    features_train,
    method="isolation_forest",
    contamination=0.1,
    random_state=42,
)

features_eval = extract_global_features(
    feature_model,
    X_eval,
    device=device,
)

anomaly_scores = score_feature_detector(detector, features_eval)
```

`feature_model` doit être un modèle compatible avec la méthode d'extraction utilisée. Le sens et l'échelle des scores doivent être vérifiés avant de fixer une règle de décision.

---

## 7. Évaluation expérimentale et bonnes pratiques

Pour rendre les résultats comparables et reproductibles :

- utiliser les mêmes partitions d'entraînement, de validation et de test pour les modèles comparés ;
- conserver une partition de test indépendante de toute sélection de modèle ;
- documenter les transformations et normalisations propres à chaque architecture ;
- fixer et enregistrer les graines aléatoires ;
- rapporter plusieurs métriques : accuracy, précision, rappel et F1, de préférence macro lorsque les classes sont déséquilibrées ;
- examiner les matrices de confusion et les performances par classe ;
- pour les expériences locales, distinguer les résultats avant adaptation et après fine-tuning ;
- rapporter le nombre de paramètres, la taille des checkpoints et le temps d'inférence lorsque l'efficacité est étudiée ;
- répéter les expériences avec plusieurs graines lorsque cela est possible et rapporter moyenne et dispersion.

Pour la détection d'anomalies, préciser la définition des observations normales et inconnues, la méthode de calcul du score, la procédure de sélection du seuil et les métriques retenues. Les performances d'un classificateur fermé ne suffisent pas à démontrer la capacité de rejet d'objets inconnus.

---

## 8. Checkpoints et compatibilité

Les modèles PyTorch sont sauvegardés sous forme de checkpoints `.pth`. L'entraînement de classification conserve notamment l'état du modèle, l'époque et la meilleure perte de validation.

Exemple de restauration :

```python
import torch

checkpoint = torch.load(
    "models/classification/waste_cnn.pth",
    map_location=device,
    weights_only=True,
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()
```

Le modèle doit être reconstruit avec la même architecture et les mêmes dimensions qu'au moment de la sauvegarde avant de charger son `state_dict`.

Les anciens checkpoints Keras (`.keras`) ne sont pas directement chargeables par PyTorch. La migration du code ne convertit pas automatiquement les poids : les modèles doivent être réentraînés ou faire l'objet d'une conversion spécifique et vérifiée.

---

## 9. Limites et statut des implémentations

Les modules présents dans `src/` constituent les implémentations disponibles dans le dépôt. Leur présence ne signifie pas que toutes les variantes ont déjà été évaluées sur les mêmes données ni que leurs performances sont établies.

En particulier :

- I-JEPA est une implémentation expérimentale du projet ; les détails d'architecture et d'entraînement doivent être vérifiés avant de la présenter comme une reproduction exacte de l'article original ;
- les scores VAE et les détecteurs de caractéristiques nécessitent un protocole de calibration et un choix de seuil adaptés ;
- les modèles pré-entraînés nécessitent une gestion explicite du prétraitement associé à leurs poids ;
- les résultats sur les données publiques ne garantissent pas la généralisation aux images locales de Moroni.

Les conclusions scientifiques doivent être tirées des expériences effectivement exécutées et documentées, et non de la seule disponibilité des classes dans le code.

---

## 10. Licence

Ce projet est distribué sous licence **MIT**. Voir le fichier [`LICENSE`](LICENSE) pour les conditions d'utilisation, de modification et de redistribution.

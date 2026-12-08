# GestionsDechet — Classification et détection d'anomalies

![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7%2B-ee4c2c.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

Système de vision par ordinateur pour le tri des déchets, fondé sur le Deep Learning. Il combine la classification de cinq catégories (`Canette`, `Organique`, `Plastique`, `Textile`, `Verre`) et l'étude de méthodes de détection d'objets inconnus.

## Architectures

| Fonction | Approche | Implémentation |
|---|---|---|
| Classification | CNN convolutionnel (240×240) et tête locale | `src/classification/cnn.py` |
| Classification | I-JEPA : encodeur de patches, prédicteur latent, target encoder EMA (64×64) | `src/classification/ijepa.py`, `ijepa_model.py` |
| Anomalies | VAE résiduel et erreur de reconstruction | `src/anomaly_detection/vae.py` |
| Anomalies | Mémoire de patches I-JEPA, PCA + Isolation Forest / One-Class SVM | `src/anomaly_detection/feature_bank.py` |
| Évaluation | Seuil de confiance, métriques et matrices de confusion | `src/anomaly_detection/thresholds.py`, `src/utils/model_eval.py` |

Les modèles actifs sont en **PyTorch**. Le chargement et le prétraitement des images restent en NumPy/Pillow/Pandas : cette partie ne dépendait pas de TensorFlow et n'a pas été réécrite.

## Structure

```text
GestionsDechet/
├── data/                         # Données non versionnées
│   ├── train/                    # dataset2.zip
│   ├── test/                     # validation.zip, data_local.zip
│   └── anomalies/                # detect_anomalie.zip
├── models/                       # Checkpoints .pth non versionnés
│   ├── classification/
│   └── anomaly_detection/
├── notebooks/
│   ├── 01_classification_cnn.ipynb
│   ├── 02_classification_jepa.ipynb
│   ├── 03_anomalies_vae_residuel.ipynb
│   ├── 04_validation_modeles.ipynb
│   ├── legacy_tensorflow/        # Versions Keras conservées comme référence
│   ├── archive/                  # Anciennes expériences
│   └── assets/
├── src/
│   ├── preprocessing/            # Load_data, sampling (framework indépendant)
│   ├── classification/           # CNN, masquage et modèle I-JEPA
│   ├── anomaly_detection/        # VAE résiduel et seuils
│   └── utils/                    # Chemins, évaluation, inférence, entraînement
├── results/                      # Figures et métriques
├── requirements.txt
└── README.md
```

## Installation Windows avec GPU NVIDIA

Créer et activer l'environnement virtuel dans PowerShell :

```powershell
python -m venv .env
.\.env\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Installer PyTorch avec les wheels CUDA 12.8 (adaptées aux GPU récents, dont RTX 5080), puis les autres dépendances :

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Vérifier l'accès au GPU :

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU indisponible')"
```

Les bibliothèques d'exécution CUDA nécessaires sont fournies avec les wheels PyTorch. Il n'est pas nécessaire d'installer TensorFlow, CUDA Toolkit ou cuDNN séparément pour exécuter les modèles PyTorch.

## Données

Déposer les archives `Load_data` aux emplacements définis dans `src/utils/paths.py` :

```text
data/train/dataset2.zip
data/test/validation.zip
data/test/data_local.zip
data/anomalies/detect_anomalie.zip
```

Les archives historiques sérialisées avec l'ancien paquet `outils` restent prises en charge par le mécanisme de compatibilité de `data_loader.py`.

## Lancer les notebooks

```powershell
jupyter lab notebooks/
```

Ordre conseillé : `01` (CNN), `02` (I-JEPA), `03` (VAE), puis `04` (validation). Les notebooks opérationnels ont été réécrits pour PyTorch.

Les notebooks d'origine Keras sont conservés dans `notebooks/legacy_tensorflow/` à titre de référence uniquement. Les expériences historiques de `notebooks/archive/` sont également archivées et ne font pas partie du parcours PyTorch actif.

## Exemple : entraîner le CNN

```python
from src import Load_data
from src.utils.paths import DATASET_PUBLIC, CLS_MODELS_DIR
from src.classification.cnn import WasteCNN
from src.utils.torch_training import train_classifier

loader = Load_data.load_object(DATASET_PUBLIC)
loader.encodage()
(X_train, y_train), (X_val, y_val) = loader.create_data(test_size=0.2)

model = WasteCNN(num_classes=len(loader.class_mapping_), input_size=X_train.shape[1])
model, history = train_classifier(
    model, X_train, y_train, X_val, y_val,
    epochs=100, batch_size=32, learning_rate=1e-4,
    checkpoint_path=CLS_MODELS_DIR / "waste_cnn.pth",
)
```

Les données `Load_data` sont généralement en NHWC (`N, H, W, C`). Les utilitaires d'entraînement et d'évaluation les convertissent en NCHW (`N, C, H, W`) et normalisent les pixels de `[0,255]` vers `[0,1]` si nécessaire.

## Checkpoints et compatibilité

Les nouveaux modèles sont sauvegardés au format PyTorch `.pth` (état du modèle, époque et métrique de validation). Exemple de chargement :

```python
checkpoint = torch.load("models/classification/waste_cnn.pth",
                        map_location="cuda", weights_only=True)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
```

Les anciens modèles `.keras` ne sont pas directement chargeables par PyTorch. La migration des architectures et des boucles de formation ne convertit pas automatiquement les poids préexistants : les modèles doivent être réentraînés pour produire les checkpoints `.pth`.

## Licence

Projet distribué sous licence **MIT** — voir [LICENSE](LICENSE).

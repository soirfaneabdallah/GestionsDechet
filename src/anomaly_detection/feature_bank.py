"""Détection d'anomalies par voisin le plus proche dans les représentations I-JEPA."""
from __future__ import annotations
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM


def _image_tensor(images):
    x=np.asarray(images,dtype=np.float32)
    if x.ndim==3: x=x[None,...]
    if x.ndim!=4: raise ValueError(f"Images attendues en 3D/4D, reçu {x.shape}")
    if x.shape[-1] in (1,3,4): x=np.transpose(x[...,:3],(0,3,1,2))
    if x.max(initial=0)>1: x=x/255.
    return torch.from_numpy(np.ascontiguousarray(x))


def extract_patch_features(model, images, batch_size=32, device=None):
    """Renvoie une liste de matrices (patches, dimension) pour chaque image."""
    device=torch.device(device or next(model.parameters()).device)
    x=_image_tensor(images); model.eval(); result=[]
    with torch.inference_mode():
        for start in range(0,len(x),batch_size):
            z=model.encoder(x[start:start+batch_size].to(device))
            result.extend(z.detach().cpu().numpy())
    return result


def build_memory_bank(model, X_train_normal, batch_size=32, device=None):
    features=extract_patch_features(model,X_train_normal,batch_size=batch_size,device=device)
    if not features: raise ValueError("Aucune image normale fournie pour construire la mémoire.")
    return np.concatenate(features,axis=0).astype(np.float32,copy=False)


def compute_anomaly_score(model, image, memory_bank, *, patch_batch_size=4096, device=None):
    """Score image = distance du patch le plus éloigné à son voisin normal le plus proche."""
    features=extract_patch_features(model,image,batch_size=1,device=device)[0]
    bank=np.asarray(memory_bank,dtype=np.float32)
    if bank.ndim!=2 or bank.shape[1]!=features.shape[1]: raise ValueError("Dimensions de la mémoire et des patches incompatibles.")
    bank_t=torch.from_numpy(np.ascontiguousarray(bank))
    patch_t=torch.from_numpy(np.ascontiguousarray(features))
    max_distance=0.0
    for start in range(0,len(patch_t),patch_batch_size):
        distances=torch.cdist(patch_t[start:start+patch_batch_size],bank_t)
        nearest=distances.min(dim=1).values
        max_distance=max(max_distance,float(nearest.max()))
    return max_distance


def compute_scores(model, images, memory_bank, batch_size=16, device=None):
    return np.asarray([compute_anomaly_score(model,images[i],memory_bank,device=device) for i in range(len(images))],dtype=np.float32)


def extract_global_features(model, images, batch_size=32, device=None):
    """Moyenne des embeddings de patches par image (entrée pour PCA/IsolationForest)."""
    patches=extract_patch_features(model,images,batch_size=batch_size,device=device)
    return np.stack([item.mean(axis=0) for item in patches]).astype(np.float32)


def fit_feature_detector(features, *, n_components=70, contamination=0.1, method="isolation_forest", random_state=42):
    """Ajuste PCA + StandardScaler + IsolationForest ou OneClassSVM sur des images normales."""
    x=np.asarray(features,dtype=np.float32)
    components=min(int(n_components),x.shape[0],x.shape[1])
    if components<1: raise ValueError("Pas assez de données pour ajuster PCA.")
    pca=PCA(n_components=components,random_state=random_state)
    reduced=pca.fit_transform(x); scaler=StandardScaler(); scaled=scaler.fit_transform(reduced)
    if method=="isolation_forest": detector=IsolationForest(contamination=contamination,random_state=random_state)
    elif method=="one_class_svm": detector=OneClassSVM(kernel="rbf",nu=contamination)
    else: raise ValueError("method doit être 'isolation_forest' ou 'one_class_svm'.")
    detector.fit(scaled)
    return {"pca":pca,"scaler":scaler,"detector":detector,"method":method}


def score_feature_detector(pipeline, features):
    x=pipeline["pca"].transform(np.asarray(features,dtype=np.float32))
    x=pipeline["scaler"].transform(x)
    detector=pipeline["detector"]
    if hasattr(detector,"score_samples"): return -detector.score_samples(x)
    return -detector.decision_function(x)

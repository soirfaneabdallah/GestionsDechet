"""Évaluation et comparaison de modèles de classification PyTorch."""
from __future__ import annotations
import csv, json, os, time
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix, classification_report, f1_score, accuracy_score
from .paths import FIGURES_DIR, METRICS_DIR


def _predict_scores(model, X, batch_size=64):
    if not isinstance(model, torch.nn.Module):
        if hasattr(model, "predict"):
            return np.asarray(model.predict(X))
        raise TypeError("model doit être un torch.nn.Module PyTorch.")
    device = next(model.parameters(), torch.empty(0)).device
    arr = np.asarray(X)
    if arr.ndim != 4: raise ValueError(f"X doit être un tenseur d'images 4D, reçu {arr.shape}")
    if arr.shape[-1] in (1, 3, 4): arr = np.transpose(arr[..., :3], (0, 3, 1, 2))
    arr = arr.astype(np.float32, copy=False)
    if arr.max(initial=0) > 1.0: arr = arr / 255.0
    model.eval(); outputs=[]
    with torch.inference_mode():
        for start in range(0, len(arr), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(arr[start:start+batch_size])).to(device)
            out = model(xb)
            if isinstance(out, (tuple,list)): out=out[0]
            outputs.append(torch.softmax(out,dim=1).cpu().numpy())
    return np.concatenate(outputs,axis=0) if outputs else np.empty((0,0))


def compare_models(y_true_test, y_pred_test_model1, y_pred_test_model2,
                   y_true_local, y_pred_local_model1, y_pred_local_model2):
    results={}
    for name,truth,pred in [("Test_Model1",y_true_test,y_pred_test_model1),("Test_Model2",y_true_test,y_pred_test_model2),
                            ("Local_Model1",y_true_local,y_pred_local_model1),("Local_Model2",y_true_local,y_pred_local_model2)]:
        acc=float(np.mean(np.asarray(truth)==np.asarray(pred))*100); results[name]=(acc,100-acc)
    labels=list(results); correct=[v[0] for v in results.values()]; incorrect=[v[1] for v in results.values()]
    x=np.arange(len(labels)); width=.35; fig,ax=plt.subplots(figsize=(10,6))
    b1=ax.bar(x-width/2,correct,width,label="Bien classé (%)"); b2=ax.bar(x+width/2,incorrect,width,label="Mal classé (%)")
    ax.set_ylabel("Pourcentage (%)"); ax.set_title("Comparaison des performances des modèles"); ax.set_xticks(x,labels,rotation=20); ax.legend(); ax.grid(axis="y",linestyle="--",alpha=.7)
    for bars in (b1,b2):
        for bar in bars: ax.annotate(f"{bar.get_height():.1f}",(bar.get_x()+bar.get_width()/2,bar.get_height()),xytext=(0,3),textcoords="offset points",ha="center",va="bottom",fontsize=9)
    plt.tight_layout(); plt.show(); return results


def evaluation(model, X_test, y_test, return_conf_mat=True, return_clss=True, labels=None):
    y_test=np.asarray(y_test).reshape(-1); scores=_predict_scores(model,X_test); y_pred=np.argmax(scores,axis=1)
    cm=confusion_matrix(y_test,y_pred)
    if return_conf_mat:
        print("========================================== Confusion Matrix ====================================================="); print(cm)
        denom=np.maximum(cm.sum(axis=1,keepdims=True),1); fig,ax=plt.subplots(figsize=(6,5))
        sns.heatmap(cm/denom,annot=True,fmt=".2%",linewidths=.5,ax=ax,xticklabels=labels,yticklabels=labels,cbar=False)
        ax.set_ylabel("True class"); ax.set_xlabel("Predicted class"); ax.set_title("Normalized Confusion Matrix"); plt.show()
    if return_clss:
        print("========================================= Detailed Metrics =====================================================")
        print(classification_report(y_test,y_pred,target_names=labels,digits=4,zero_division=0))
        print(f"Macro F1-score (unweighted): {f1_score(y_test,y_pred,average='macro',zero_division=0):.4f}")
        print(f"Weighted F1-score: {f1_score(y_test,y_pred,average='weighted',zero_division=0):.4f}")
    return y_pred


def _history_dict(history):
    if isinstance(history,dict): return {k:list(v) for k,v in history.items()}
    if hasattr(history,"history"): return {k:list(v) for k,v in history.history.items()}
    raise TypeError("historique doit être un dictionnaire ou exposer .history")


def plot_result(historique, name_fig="fig", register_plot=False, register_history=True,
                save_dir=None, figures_dir=FIGURES_DIR, metrics_dir=METRICS_DIR):
    if save_dir is not None: figures_dir=metrics_dir=save_dir
    metrics=_history_dict(historique); train={k:v for k,v in metrics.items() if not k.startswith("val_")}
    val={k[4:]:v for k,v in metrics.items() if k.startswith("val_")}
    if not train: print("Aucune métrique trouvée dans l'historique."); return {}
    ncols=2; nrows=(len(train)+ncols-1)//ncols; fig,axes=plt.subplots(nrows,ncols,figsize=(6*ncols,4*nrows),squeeze=False); axes=axes.ravel()
    for i,(name,values) in enumerate(train.items()):
        ax=axes[i]; ax.plot(range(1,len(values)+1),values,label=f"Train {name}")
        if name in val: ax.plot(range(1,len(val[name])+1),val[name],label=f"Val {name}")
        ax.set(xlabel="Époques",ylabel=name,title=f"{name} : entraînement / validation"); ax.legend(); ax.grid(alpha=.3)
    for ax in axes[len(train):]: ax.set_visible(False)
    plt.tight_layout()
    if register_plot:
        Path(figures_dir).mkdir(parents=True,exist_ok=True); path=Path(figures_dir)/f"{name_fig}.png"; fig.savefig(path,dpi=300,bbox_inches="tight"); print(f"Figure sauvegardée : {path}")
    plt.show()
    summary={}; stamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for key,values in metrics.items():
        if not values: continue
        best_idx=int(np.argmax(values) if any(x in key.lower() for x in ("acc","f1","auc")) else np.argmin(values))
        summary[key]={"best_value":float(values[best_idx]),"best_epoch":best_idx+1,"final_value":float(values[-1])}
    if register_history:
        Path(metrics_dir).mkdir(parents=True,exist_ok=True)
        with open(Path(metrics_dir)/f"{name_fig}_history.json","w",encoding="utf-8") as f: json.dump({"all_metrics":metrics,"summary":summary,"timestamp":stamp},f,indent=2,ensure_ascii=False)
        keys=list(metrics); max_len=max(map(len,metrics.values()))
        with open(Path(metrics_dir)/f"{name_fig}_history.csv","w",newline="",encoding="utf-8") as f:
            writer=csv.writer(f); writer.writerow(["epoch",*keys]);
            for i in range(max_len): writer.writerow([i+1,*[metrics[k][i] if i<len(metrics[k]) else "" for k in keys]])
    return metrics


def compare_models_full(model1,model2,X_test,y_test,class_names,batch_size=64):
    def evaluate_model(model):
        start=time.perf_counter(); probs=_predict_scores(model,X_test,batch_size); elapsed=time.perf_counter()-start
        pred=np.argmax(probs,axis=1); params=sum(p.numel() for p in model.parameters()) if isinstance(model,torch.nn.Module) else None
        return {"acc":accuracy_score(y_test,pred),"f1":f1_score(y_test,pred,average="macro",zero_division=0),"fps":len(X_test)/max(elapsed,1e-12),"time":elapsed,"y_pred":pred,"report":classification_report(y_test,pred,target_names=class_names,digits=4,zero_division=0),"conf_matrix":confusion_matrix(y_test,pred),"params":params}
    r1=evaluate_model(model1); r2=evaluate_model(model2)
    for i,r in enumerate((r1,r2),1): print(f"========== Détails - Modèle {i} ==========\n{r['report']}\nParamètres: {r['params']} | Accuracy: {r['acc']:.4f} | F1-macro: {r['f1']:.4f} | Temps: {r['time']:.2f}s | FPS: {r['fps']:.2f}")
    fig,axs=plt.subplots(1,2,figsize=(16,6))
    for ax,r,title in zip(axs,(r1,r2),("Model 1","Model 2")):
        cm=r["conf_matrix"]; sns.heatmap(cm/np.maximum(cm.sum(axis=1,keepdims=True),1),annot=True,fmt=".2%",xticklabels=class_names,yticklabels=class_names,ax=ax); ax.set_title(f"Confusion Matrix - {title}")
    plt.tight_layout(); plt.show()
    print(f"Accuracy: {r1['acc']:.4f} / {r2['acc']:.4f} | Macro F1: {r1['f1']:.4f} / {r2['f1']:.4f} | Params: {r1['params']} / {r2['params']} | FPS: {r1['fps']:.2f} / {r2['fps']:.2f}")
    return r1,r2

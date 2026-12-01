import os; ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT=os.path.join(ROOT,"outputs"); RES=os.path.join(ROOT,"results"); FIG=os.path.join(ROOT,"figures"); [os.makedirs(d,exist_ok=True) for d in (OUT,RES,FIG)]
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d=json.load(open(os.path.join(RES,"shrink.json")))
names={"dsm":"DSM ($\\lambda=0$)","stft02":"DSM + STFT ($\\lambda=0.2$)","stft1":"DSM + STFT ($\\lambda=1$)","stft1low":"DSM + STFT ($\\lambda=1$, $\\sigma\\leq 0.2$)"}
cols={"dsm":"tab:red","stft02":"tab:orange","stft1":"tab:purple","stft1low":"tab:cyan"}
fig,ax=plt.subplots(1,2,figsize=(10,3.4))
for k,rows in d.items():
    s=[r["sigma"] for r in rows][:-1]; e=[r["energy_ratio"] for r in rows][:-1]; m=[r["mse"] for r in rows][:-1]
    ax[0].plot(s,e,"o-",ms=3,color=cols[k],label=names[k]); ax[1].plot(s,m,"o-",ms=3,color=cols[k],label=names[k])
    if k=="dsm": ax[0].plot(s,1-np.array(m),"k--",lw=1,label="$1-\\mathrm{MSE}$ (DSM, prédiction MMSE)")
ax[0].set_xlabel("niveau de bruit $\\sigma(t)$"); ax[0].set_ylabel("$\\mathbb{E}\\|\\hat{x}_0\\|^2/\\mathbb{E}\\|x_0\\|^2$"); ax[0].set_title("Énergie de l'estimation débruitée")
ax[1].set_xlabel("niveau de bruit $\\sigma(t)$"); ax[1].set_ylabel("$\\mathbb{E}\\|\\hat{x}_0-x_0\\|^2/L$"); ax[1].set_title("Erreur de débruitage")
ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(os.path.join(FIG,"expB_shrink.pdf"))

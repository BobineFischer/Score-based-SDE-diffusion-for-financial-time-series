import os; ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT=os.path.join(ROOT,"outputs"); RES=os.path.join(ROOT,"results"); FIG=os.path.join(ROOT,"figures"); [os.makedirs(d,exist_ok=True) for d in (OUT,RES,FIG)]
import json, numpy as np, scipy.stats as st, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.signal import stft
L=128
def garch(n,rng,w=2e-6,a=0.08,b=0.90,nu=5):
    e=rng.standard_t(nu,n)/np.sqrt(nu/(nu-2)); r=np.empty(n); s2=w/(1-a-b)
    for i in range(n): r[i]=np.sqrt(s2)*e[i]; s2=w+a*r[i]**2+b*s2
    return r
rng=np.random.default_rng(999)   # fresh test set from the true process
D=garch(L*20000+1000,rng)[1000:].reshape(-1,L)
iid=rng.choice(D.ravel(),size=(3000,L))          # i.i.d. marginal sampling (= what a 1D model can do at best)
tags=sys.argv[1:]
sets={"Données (GARCH)":D,"i.i.d. (marginale exacte)":iid}
names={"dsm":"Diffusion DSM ($\\lambda=0$)","stft02":"DSM + STFT ($\\lambda=0.2$)","stft1":"DSM + STFT ($\\lambda=1$)","stft1low":"DSM + STFT ($\\lambda=1$, $\\sigma\\leq 0.2$)"}
for t in tags: sets[names[t]]=np.load(os.path.join(OUT,f"gen_{t}.npy"))
def acf(X,k): X=X-X.mean(1,keepdims=True); return (X[:,:-k]*X[:,k:]).mean()/(X*X).mean()
def spec(X,n=32):
    _,_,Z=stft(X,nperseg=n,noverlap=3*n//4,axis=-1); return np.abs(Z)  # (N,F,T)
def es(x,a=0.01): q=np.quantile(x,a); return -q,-x[x<=q].mean()
ref=D; lags=np.arange(1,21)
res={}
for k,X in sets.items():
    x=X.ravel(); S=spec(X); E=np.log((S**2).sum(1)+1e-12)   # log frame energy (N,T)
    agg=X[:,-20:].sum(1); v,e=es(agg)
    r=dict(std=float(x.std()),kurt=float(st.kurtosis(x)),W1=float(st.wasserstein_distance(ref.ravel()[:384000],x)),
      acf_r=[float(acf(X,l)) for l in lags],acf_abs=[float(acf(np.abs(X),l)) for l in lags],
      mean_logspec=np.log(S.mean((0,2))).tolist(),frame_energy_std=float(E.std(1).mean()),
      VaR20=float(v),ES20=float(e),ES20_se=float(np.std([es(agg[np.random.default_rng(b).integers(0,len(agg),len(agg))])[1] for b in range(300)])),VaR20_se=float(np.std([es(agg[np.random.default_rng(b).integers(0,len(agg),len(agg))])[0] for b in range(300)])),agg_std=float(agg.std()),N=int(len(X)))
    res[k]=r
R=res["Données (GARCH)"]
for k,r in res.items():
    r["acf_abs_mae"]=float(np.mean(np.abs(np.array(r["acf_abs"])-np.array(R["acf_abs"]))))
    r["spec_err"]=float(np.mean(np.abs(np.array(r["mean_logspec"])-np.array(R["mean_logspec"]))))
json.dump(res,open(os.path.join(RES,"evalB.json"),"w"),indent=1)
for k,r in res.items(): print(f"{k:28s} std={r['std']:.5f} kurt={r['kurt']:.2f} W1={r['W1']:.2e} acf1={r['acf_r'][0]:+.3f} acfabs1={r['acf_abs'][0]:.3f} acfMAE={r['acf_abs_mae']:.3f} spec={r['spec_err']:.3f} Estd={r['frame_energy_std']:.3f} VaR20={r['VaR20']:.4f}±{r['VaR20_se']:.4f} ES20={r['ES20']:.4f}±{r['ES20_se']:.4f}")
cols=["k","0.5","tab:red","tab:orange","tab:purple","tab:cyan"]
fig,ax=plt.subplots(1,2,figsize=(10,3.4))
for (k,r),c in zip(res.items(),cols):
    ax[0].plot(lags,r["acf_r"],"o-",ms=3,color=c,label=k); ax[1].plot(lags,r["acf_abs"],"o-",ms=3,color=c,label=k)
ax[0].set_title("ACF des rendements $r_t$"); ax[1].set_title("ACF des rendements absolus $|r_t|$")
for a in ax: a.set_xlabel("retard"); a.axhline(0,color="gray",lw=.5)
ax[1].legend(fontsize=7); plt.tight_layout(); plt.savefig(os.path.join(FIG,"expB_acf.pdf"))
fig,ax=plt.subplots(1,2,figsize=(10,3.4))
for (k,X),c in zip(sets.items(),cols):
    S=spec(X); E=np.log((S**2).sum(1)+1e-12); ax[0].plot(np.linspace(0,.5,S.shape[1]),np.log(S.mean((0,2))),color=c,label=k)
    ax[1].hist(E.std(1),bins=40,density=True,histtype="step",color=c,label=k)
ax[0].set_xlabel("fréquence (cycles/jour)"); ax[0].set_ylabel("log $|S|$ moyen"); ax[0].set_title("Spectre STFT moyen")
ax[1].set_xlabel("écart-type intra-fenêtre de log-énergie des trames"); ax[1].set_title("Dispersion de l'énergie STFT"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(FIG,"expB_stft.pdf"))
fig,ax=plt.subplots(len(sets),1,figsize=(10,1.25*len(sets)),sharex=True,sharey=True)
for a,(k,X),c in zip(ax,sets.items(),cols):
    a.plot(X[3],color=c,lw=.8); a.set_title(k,fontsize=8,loc="left",pad=2); a.tick_params(labelsize=7)
ax[-1].set_xlabel("jour"); plt.tight_layout(); plt.savefig(os.path.join(FIG,"expB_samples.pdf"))

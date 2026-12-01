# Reproduction / evaluation of the user's 1D VP-SDE model with the provided checkpoint
import os; ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT=os.path.join(ROOT,"outputs"); RES=os.path.join(ROOT,"results"); FIG=os.path.join(ROOT,"figures"); [os.makedirs(d,exist_ok=True) for d in (OUT,RES,FIG)]
import sys, json, numpy as np, torch, scipy.stats as st
sys.path.insert(0, os.path.join(ROOT,"model_1d"))
from sde import VPSDE; from models import ScoreNet
from samplers import euler_maruyama_sampler_paths, fast_validation_sampler
from utils import build_real_dataset
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
torch.manual_seed(0); np.random.seed(0)
DF,MU,SIG=4,0.0003,0.010
hist=build_real_dataset(50_000,DF,MU,SIG); dm,ds=hist.mean(),hist.std()
sde=VPSDE(); m=ScoreNet(1,256,64); m.load_state_dict(torch.load(os.path.join(ROOT,"model_1d","best_sde_ema_weights.pth"))); m.eval()
def stats_(x):
    x=np.asarray(x).ravel(); q=np.quantile(x,0.01)
    return dict(mean=float(x.mean()),std=float(x.std()),skew=float(st.skew(x)),kurt=float(st.kurtosis(x)),
                VaR1=float(-q),ES1=float(-x[x<=q].mean()),W1=float(st.wasserstein_distance(hist,x)),
                KS=float(st.ks_2samp(hist,x).statistic))
res={}
N=50_000
gen=fast_validation_sampler(m,sde,num_samples=N,num_steps=200).ravel()*ds+dm
gauss=np.random.normal(dm,ds,N); tsc=ds*np.sqrt((DF-2)/DF); tmc=dm+tsc*np.random.standard_t(DF,N)
res["data"]=stats_(hist); res["diffusion"]=stats_(gen); res["gauss"]=stats_(gauss); res["student"]=stats_(tmc)
# exact t(4) reference
res["true_VaR1"]=float(-(MU+SIG*st.t.ppf(0.01,DF))); q=st.t.ppf(0.01,DF)
res["true_ES1"]=float(-(MU-SIG*(st.t.pdf(q,DF)/0.01)*(DF+q**2)/(DF-1)))
# Euler-Maruyama step sensitivity
steps={}
for K in [10,25,50,100,200,500]:
    torch.manual_seed(1); g=fast_validation_sampler(m,sde,num_samples=20000,num_steps=K).ravel()*ds+dm
    steps[K]=stats_(g)
res["steps"]=steps
# Monte Carlo error of ES estimate vs N (bootstrap replicates of generator)
mc={}
pool=gen
for n in [500,1000,5000,10000,50000]:
    ests=[]
    for r in range(200):
        x=pool[np.random.randint(0,len(pool),n)] if n<len(pool) else pool[np.random.randint(0,len(pool),n)]
        q=np.quantile(x,0.01); ests.append(-x[x<=q].mean())
    mc[n]=[float(np.mean(ests)),float(np.std(ests))]
res["mc_es"]=mc
# path sampler: temporal structure
torch.manual_seed(2)
P=euler_maruyama_sampler_paths(m,sde,num_paths=200,path_length=252,num_steps=100)*ds+dm
def acf(x,k): x=x-x.mean(1,keepdims=True); return float((x[:,:-k]*x[:,k:]).mean()/(x*x).mean())
res["paths_acf_r"]=[acf(P,k) for k in range(1,11)]
res["paths_acf_abs"]=[acf(np.abs(P),k) for k in range(1,11)]
json.dump(res,open(os.path.join(RES,"expA.json"),"w"),indent=1)
# figure: densities + log tails
fig,ax=plt.subplots(1,2,figsize=(10,3.6))
b=np.linspace(-0.08,0.08,161)
for x,l,c in [(hist,"Données (t$_4$)","k"),(gen,"Diffusion (VP-SDE)","tab:red"),(gauss,"MC gaussien","tab:blue"),(tmc,"MC Student-t","tab:green")]:
    h,_=np.histogram(x,b,density=True); cc=(b[1:]+b[:-1])/2
    ax[0].plot(cc,h,label=l,color=c,lw=1.3); ax[1].semilogy(cc,h+1e-3,color=c,lw=1.3,label=l)
ax[0].set_xlim(-.05,.05); ax[0].set_xlabel("rendement journalier"); ax[0].set_ylabel("densité"); ax[0].legend(fontsize=8)
ax[1].set_xlabel("rendement journalier"); ax[1].set_ylabel("densité (échelle log)"); ax[1].set_title("Queues")
plt.tight_layout(); plt.savefig(os.path.join(FIG,"expA_density.pdf"))
# figure: steps
fig,ax=plt.subplots(1,2,figsize=(9,3.2)); Ks=list(steps)
ax[0].semilogx(Ks,[steps[k]["W1"] for k in Ks],"o-"); ax[0].set_xlabel("nombre de pas $K$"); ax[0].set_ylabel("$W_1$")
ax[1].semilogx(Ks,[steps[k]["kurt"] for k in Ks],"o-",label="diffusion"); ax[1].axhline(res["data"]["kurt"],color="k",ls="--",label="données")
ax[1].set_xlabel("nombre de pas $K$"); ax[1].set_ylabel("kurtosis en excès"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(FIG,"expA_steps.pdf"))
print(json.dumps(res,indent=1))

import os; ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT=os.path.join(ROOT,"outputs"); RES=os.path.join(ROOT,"results"); FIG=os.path.join(ROOT,"figures"); [os.makedirs(d,exist_ok=True) for d in (OUT,RES,FIG)]
import sys, json, numpy as np, torch
src=open(os.path.join(ROOT,"experiments","expB.py")).read()
head=src[:src.index("RES=[")]
sys.argv=["x","0","0","0","x","1"]; g={"__file__":os.path.join(ROOT,"experiments","expB.py")}
exec(head,g)
torch.set_num_threads(1)
Xn=g["Xn"]; mcoef=g["mcoef"]; Net=g["Net"]
torch.manual_seed(5); x0=Xn[torch.randperm(len(Xn))[:1000]]
def S(x): return torch.stft(x,32,8,window=torch.hann_window(32),return_complex=True,center=True,pad_mode="reflect").abs()
S0=S(x0)
out={}
ts=[0.02,0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.7,0.9]
for tag in [t for t in ["dsm","stft02","stft1","stft1low"] if os.path.exists(os.path.join(OUT,f"ckpt_{t}.pt"))]:
    m=Net(); m.load_state_dict(torch.load(os.path.join(OUT,f"ckpt_{tag}.pt"))); m.eval(); rows=[]
    with torch.no_grad():
        for tt in ts:
            torch.manual_seed(7); t=torch.full((len(x0),),tt); a=mcoef(t)[:,None]; sd=torch.sqrt(1-a**2); z=torch.randn_like(x0)
            xt=a*x0+sd*z; x0h=(xt-sd*m(xt,t))/a
            rows.append(dict(t=tt,sigma=float(sd[0,0]),energy_ratio=float((x0h**2).mean()/(x0**2).mean()),
                 spec_ratio=float(S(x0h).mean()/S0.mean()),mse=float(((x0h-x0)**2).mean())))
    out[tag]=rows
    for r in rows: print(tag,{k:round(v,4) for k,v in r.items()})
json.dump(out,open(os.path.join(RES,"shrink.json"),"w"),indent=1)

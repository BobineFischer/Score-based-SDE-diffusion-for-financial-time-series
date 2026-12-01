# Sequence-level VP-SDE diffusion on GARCH(1,1)-t returns, with/without multi-resolution STFT loss
import os; ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT=os.path.join(ROOT,"outputs"); RES=os.path.join(ROOT,"results"); FIG=os.path.join(ROOT,"figures"); [os.makedirs(d,exist_ok=True) for d in (OUT,RES,FIG)]
import sys, json, math, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
lam=float(sys.argv[1]); seed=int(sys.argv[2]); iters=int(sys.argv[3]); tag=sys.argv[4]
torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(int(sys.argv[5]) if len(sys.argv)>5 else 1)
SIGMAX=float(os.environ.get("SIGMAX","2.0"))
L=128; BMIN,BMAX=0.1,20.0
def garch(n,rng,w=2e-6,a=0.08,b=0.90,nu=5):
    e=rng.standard_t(nu,n)/np.sqrt(nu/(nu-2)); r=np.empty(n); s2=w/(1-a-b)
    for i in range(n):
        r[i]=np.sqrt(s2)*e[i]; s2=w+a*r[i]**2+b*s2
    return r
rng=np.random.default_rng(1234)
series=garch(L*20000+1000,rng)[1000:]
X=series.reshape(-1,L).astype(np.float32); SCALE=X.std(); MU=X.mean()
Xn=torch.tensor((X-MU)/SCALE)
def mcoef(t): return torch.exp(-0.25*t**2*(BMAX-BMIN)-0.5*t*BMIN)
def beta(t): return BMIN+t*(BMAX-BMIN)
class Emb(nn.Module):
    def __init__(s,d=64): super().__init__(); s.d=d; s.mlp=nn.Sequential(nn.Linear(d,128),nn.GELU(),nn.Linear(128,128))
    def forward(s,t):
        h=s.d//2; f=torch.exp(-math.log(10000)*torch.arange(h)/h); a=t[:,None]*1000*f[None]
        return s.mlp(torch.cat([a.sin(),a.cos()],-1))
class Block(nn.Module):
    def __init__(s,c,dil): super().__init__(); s.c1=nn.Conv1d(c,c,3,padding=dil,dilation=dil,padding_mode="circular"); s.c2=nn.Conv1d(c,c,1); s.t=nn.Linear(128,c); s.n=nn.GroupNorm(8,c)
    def forward(s,x,e): h=F.gelu(s.c1(s.n(x))+s.t(e)[:,:,None]); return x+s.c2(h)
class Net(nn.Module):
    def __init__(s,c=64,dils=(1,2,4,8,16,32,1,2,4,8,16,32)):
        super().__init__(); s.e=Emb(); s.i=nn.Conv1d(1,c,1); s.b=nn.ModuleList([Block(c,d) for d in dils]); s.o=nn.Conv1d(c,1,1)
        nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
    def forward(s,x,t):
        e=s.e(t); h=s.i(x[:,None])
        for b in s.b: h=b(h,e)
        return s.o(h)[:,0]
RES=[(16,4),(32,8),(64,16)]
def stft_mag(x,n,h): return torch.stft(x,n,h,window=torch.hann_window(n),return_complex=True,center=True,pad_mode="reflect").abs()
def stft_loss(xh,x,w):
    tot=0
    for n,h in RES:
        S=stft_mag(x,n,h); Sh=stft_mag(xh,n,h)
        sc=torch.linalg.norm((S-Sh).flatten(1),dim=1)/(torch.linalg.norm(S.flatten(1),dim=1)+1e-7)
        lm=(torch.log(S+1e-5)-torch.log(Sh+1e-5)).abs().mean((1,2))
        tot=tot+(w*(sc+lm)).mean()
    return tot/len(RES)
net=Net(); ema=Net(); ema.load_state_dict(net.state_dict()); [p.requires_grad_(False) for p in ema.parameters()]
opt=torch.optim.Adam(net.parameters(),2e-4); B=128; log=[]
t0=time.time()
for it in range(iters):
    x=Xn[torch.randint(0,len(Xn),(B,))]; t=torch.rand(B)*(1-1e-5)+1e-5
    a=mcoef(t)[:,None]; sd=torch.sqrt(1-a**2); z=torch.randn_like(x); xt=a*x+sd*z
    zp=net(xt,t); dsm=((zp-z)**2).mean()
    loss=dsm
    if lam>0:
        x0h=(xt-sd*zp)/a; w=(a[:,0]**2)*(sd[:,0]<=SIGMAX).float()
        sl=stft_loss(x0h,x,w); loss=dsm+lam*sl
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step()
    with torch.no_grad():
        for pe,p in zip(ema.parameters(),net.parameters()): pe.mul_(0.999).add_(p,alpha=0.001)
    if it%500==0: log.append([it,dsm.item()]); print(it,dsm.item(),time.time()-t0,flush=True)
torch.save(ema.state_dict(),os.path.join(OUT,f"ckpt_{tag}.pt"))
# sampling: Euler-Maruyama on the reverse SDE
@torch.no_grad()
def sample(n,K=500,eps=1e-3):
    x=torch.randn(n,L); ts=torch.linspace(1,eps,K); dt=float(ts[0]-ts[1])
    for i,tt in enumerate(ts):
        t=torch.full((n,),float(tt)); bt=beta(t)[:,None]; sd=torch.sqrt(1-mcoef(t)**2)[:,None]
        score=-ema(x,t)/sd; drift=-0.5*bt*x-bt*score
        x=x-drift*dt+(torch.sqrt(bt*dt)*torch.randn_like(x) if i<K-1 else 0)
    return x
NGEN=int(os.environ.get("NGEN","3000")); KSTEPS=int(os.environ.get("KSTEPS","500"))
gen=torch.cat([sample(min(500,NGEN-i),K=KSTEPS) for i in range(0,NGEN,500)]).numpy()*SCALE+MU
np.save(os.path.join(OUT,f"gen_{tag}.npy"),gen); json.dump(log,open(os.path.join(OUT,f"log_{tag}.json"),"w"))
print("done",time.time()-t0)

"""
Threshold Sensitivity Analysis (§13.3)

Re-runs the 6-system classification under ±50% threshold variants
to verify robustness of the validity framework.

Output: results/sensitivity.json
"""
import numpy as np
import json
from pathlib import Path

OUT_DIR = Path(__file__).parent / "results"
OUT_DIR.mkdir(exist_ok=True)

def rk4(rhs, y0, t_span, dt):
    t0,t1=t_span; t=t0; y=np.array(y0,dtype=np.float64); out=[y.copy()]
    while t<t1-dt/2:
        k1=np.array(rhs(t,y)); k2=np.array(rhs(t+dt/2,y+dt/2*k1))
        k3=np.array(rhs(t+dt/2,y+dt/2*k2)); k4=np.array(rhs(t+dt,y+dt*k3))
        y=y+dt/6*(k1+2*k2+2*k3+k4); t+=dt; out.append(y.copy())
    return np.array(out)

# ── Systems (from gen_validity_map.py) ──
def van_der_pol(mu=1.5,T=200,dt=0.05):
    def rhs(t,y): return [y[1],mu*(1-y[0]**2)*y[1]-y[0]]
    return rk4(rhs,[0.1,0.0],(0,T),dt)
def damped_osc(gamma=0.3,T=100,dt=0.05):
    def rhs(t,y): return [y[1],-gamma*y[1]-y[0]]
    return rk4(rhs,[2.0,0.0],(0,T),dt)
def ou_process(theta=1.0,sigma_ou=1.0,T=200,dt=0.05,seed=42):
    np.random.seed(seed);n=int(T/dt);x=np.zeros((n,2))
    for i in range(1,n): x[i]=x[i-1]-theta*x[i-1]*dt+sigma_ou*np.sqrt(dt)*np.random.randn(2)
    return x
def gaussian_blobs(n_points=2000,n_clusters=3,cluster_std=0.1,sep=2.0,seed=42):
    np.random.seed(seed);pts=[]
    for k in range(n_clusters):
        c=np.array([sep*np.cos(2*np.pi*k/n_clusters),sep*np.sin(2*np.pi*k/n_clusters)])
        pts.append(c+cluster_std*np.random.randn(n_points//n_clusters,2))
    d=np.vstack(pts);np.random.shuffle(d);return d
def lorenz(T=100,dt=0.01,sigma_l=10,rho=28,beta=8/3):
    def rhs(t,y): return [sigma_l*(y[1]-y[0]),y[0]*(rho-y[2])-y[1],y[0]*y[1]-beta*y[2]]
    return rk4(rhs,[1.0,1.0,1.0],(0,T),dt)
def rossler(a=0.2,b=0.2,c=5.7,T=300,dt=0.01):
    def rhs(t,y): return [-y[1]-y[2],y[0]+a*y[1],b+y[2]*(y[0]-c)]
    return rk4(rhs,[1.0,1.0,0.0],(0,T),dt)

# ── STR ──
def compute_str(traj,sigma,tau_min,tau_max,w_mode="exp",tau_char=None):
    T=len(traj)
    if tau_char is None: tau_char=(tau_min+tau_max)/2
    s=0.0;ws=0.0
    for lag in range(max(1,tau_min),min(tau_max+1,T)):
        d=traj[lag:]-traj[:-lag]; dsq=np.sum(d**2,axis=1)
        K=np.exp(-dsq/(2*sigma**2))
        w=np.exp(-(lag-tau_min)**2/(2*tau_char**2)) if w_mode=="exp" else 1.0
        s+=w*np.sum(K);ws+=w*len(K)
    return s/max(ws,1e-12)

# ── Diagnostic tests (from gen_validity_map.py) ──
def test_convergence(traj,sigma,tau_min,tau_max,n_splits=5):
    T=len(traj);fracs=np.linspace(0.2,1.0,n_splits);vals=[]
    for f in fracs:
        end=max(tau_max+10,int(T*f));vals.append(compute_str(traj[:end],sigma,tau_min,tau_max))
    vals=np.array(vals);tail=vals[-3:]
    return np.std(tail)/np.mean(tail) if np.mean(tail)>1e-8 else 0.0

def test_param_robustness(traj,sigma_c,tau_min,tau_max,n_sigma=7,n_tau=5):
    sigmas=sigma_c*np.logspace(-0.07,0.07,n_sigma)
    tc=(tau_min+tau_max)//2;tw=max(5,(tau_max-tau_min)//4)
    offs=np.linspace(-tw//2,tw//2,n_tau).astype(int)
    lv=[]
    for s in sigmas:
        for o in offs:
            c=tc+o;tm=max(1,c-tw);tmx=c+tw
            lv.append(compute_str(traj,s,tm,tmx))
    lv=np.array(lv);lcv=np.std(lv)/max(np.mean(lv),1e-8)
    T=len(traj);ns=4;sl=T//ns
    if sl<tau_max+10: scv=0.0
    else:
        sv=[compute_str(traj[i*sl:(i+1)*sl],sigma_c,tau_min,tau_max) for i in range(ns)]
        sv=np.array(sv);scv=np.std(sv)/max(np.mean(sv),1e-8)
    return max(lcv,scv)

def test_perturbation(traj,sigma,tau_min,tau_max,noise_levels=(0.01,0.05,0.1),n_reps=5,seed=123):
    np.random.seed(seed);base=compute_str(traj,sigma,tau_min,tau_max);mx=0.0
    for eps in noise_levels:
        vs=[compute_str(traj+eps*np.random.randn(*traj.shape),sigma,tau_min,tau_max) for _ in range(n_reps)]
        vs=np.array(vs)
        rc=np.mean(np.abs(vs-base))/abs(base) if abs(base)>1e-8 else np.mean(np.abs(vs))
        mx=max(mx,rc)
    return mx

def classify(conv_cv,param_cv,pert_max,structural,cv_conv_th,cv_param_th,pert_th):
    if structural=="invalid": return "INVALID"
    if structural=="boundary":
        # Boundary systems: check if they would pass stricter/lenient thresholds
        if conv_cv<cv_conv_th and param_cv<cv_param_th and pert_max<pert_th:
            return "VALID"  # passes all under lenient
        return "BOUNDARY"
    # valid structural class
    if conv_cv<cv_conv_th and param_cv<cv_param_th and pert_max<pert_th:
        return "VALID"
    return "BOUNDARY"

if __name__=="__main__":
    print("="*60+"\nThreshold Sensitivity Analysis (§13.3)\n"+"="*60)
    # Generate trajectories (same as gen_validity_map.py)
    print("\n1. Generating trajectories...")
    trajs={}
    t=van_der_pol(mu=1.5,T=200); trajs["Van der Pol"]=t[len(t)//3:]
    t=damped_osc(gamma=0.3,T=100); trajs["Damped Osc."]=t[len(t)//3:]
    t=ou_process(theta=1.0,sigma_ou=1.0,T=200); trajs["OU Process"]=t[len(t)//3:]
    trajs["Gauss. Blobs"]=gaussian_blobs(n_points=2000,n_clusters=3)
    t=lorenz(T=100,dt=0.01); trajs["Lorenz"]=t[len(t)//3:]
    t=rossler(a=0.2,b=0.2,c=5.7,T=300,dt=0.01); trajs["Rössler"]=t[len(t)//3:]
    sub=3
    for k in trajs:
        if k!="Gauss. Blobs": trajs[k]=trajs[k][::sub]
    # System configs (from gen_validity_map.py)
    configs=[
        ("Van der Pol",1.0,30,80,"valid"),
        ("Damped Osc.",0.5,10,40,"valid"),
        ("OU Process",1.0,30,80,"invalid"),
        ("Gauss. Blobs",0.5,30,80,"invalid"),
        ("Lorenz",5.0,30,150,"boundary"),
        ("Rössler",5.0,30,150,"boundary"),
    ]
    # Compute diagnostics
    print("\n2. Computing diagnostics...")
    diagnostics=[]
    for name,sigma,tmin,tmax,sclass in configs:
        traj=trajs[name]
        ccv=test_convergence(traj,sigma,tmin,tmax)
        pcv=test_param_robustness(traj,sigma,tmin,tmax)
        pmx=test_perturbation(traj,sigma,tmin,tmax)
        diagnostics.append({"name":name,"conv_cv":ccv,"param_cv":pcv,
                           "pert_max":pmx,"structural":sclass})
        print(f"  {name:15s}: conv={ccv:.4f} param={pcv:.4f} pert={pmx:.4f}")
    # Threshold variants
    print("\n3. Classification under threshold variants...")
    default_th=(0.15,0.30,0.25)
    strict_th=(0.075,0.15,0.125)
    lenient_th=(0.225,0.45,0.375)
    variants=[("Default",default_th),("Strict (×0.5)",strict_th),("Lenient (×1.5)",lenient_th)]
    results={"diagnostics":[],"threshold_analysis":[]}
    for d in diagnostics:
        results["diagnostics"].append(d)
    print(f"\n{'System':15s}|{'Default':10s}|{'Strict':10s}|{'Lenient':10s}")
    print("-"*50)
    changes=[]
    for d in diagnostics:
        row={"name":d["name"]}
        labels=[]
        for vname,(ct,pt,prt) in variants:
            label=classify(d["conv_cv"],d["param_cv"],d["pert_max"],d["structural"],ct,pt,prt)
            row[vname]=label; labels.append(label)
        print(f"{d['name']:15s}|{labels[0]:10s}|{labels[1]:10s}|{labels[2]:10s}")
        # Track changes
        if labels[1]!=labels[0]:
            changes.append(f"{d['name']}: {labels[0]} → {labels[1]} (strict)")
        if labels[2]!=labels[0]:
            changes.append(f"{d['name']}: {labels[0]} → {labels[2]} (lenient)")
        results["threshold_analysis"].append(row)
    print(f"\nClassification changes:")
    for c in changes: print(f"  {c}")
    if not changes: print("  None")
    results["changes"]=changes
    results["thresholds"]={"default":list(default_th),"strict":list(strict_th),"lenient":list(lenient_th)}
    p=OUT_DIR/"sensitivity.json"
    with open(p,"w") as f: json.dump(results,f,indent=2)
    print(f"\n→ Saved: {p}")

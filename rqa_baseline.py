"""
RQA Baseline Comparison — STR vs Classical Recurrence Metrics (§4, Table 1)

Computes STR (with and without temporal weighting) alongside classical RQA
metrics (RR, DET, LAM) on Van der Pol and Ornstein-Uhlenbeck trajectories.
Demonstrates the discriminative gain from temporal weighting.

Output: results/rqa_comparison.json
"""
import numpy as np
import json, time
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

def van_der_pol(mu=1.5,T=300,dt=0.05):
    def rhs(t,y): return [y[1],mu*(1-y[0]**2)*y[1]-y[0]]
    return rk4(rhs,[0.1,0.0],(0,T),dt)

def ou_process(theta=0.5,sigma_ou=1.5,T=300,dt=0.05,seed=42):
    np.random.seed(seed);n=int(T/dt);x=np.zeros((n,2))
    for i in range(1,n): x[i]=x[i-1]-theta*x[i-1]*dt+sigma_ou*np.sqrt(dt)*np.random.randn(2)
    return x

def compute_str(traj, sigma, tau_center_idx, tau_width_idx, w_mode="exp"):
    """STR with Gaussian temporal weighting centered at tau_center_idx (index units)."""
    T=len(traj)
    tau_min=max(1,tau_center_idx-3*tau_width_idx)
    tau_max=min(T-1,tau_center_idx+3*tau_width_idx)
    s=0.0; ws=0.0
    for lag in range(tau_min, tau_max+1):
        diffs=traj[lag:]-traj[:-lag]; dsq=np.sum(diffs**2,axis=1)
        K=np.exp(-dsq/(2*sigma**2))
        if w_mode=="exp":
            w=np.exp(-(lag-tau_center_idx)**2/(2*tau_width_idx**2))
        else:
            w=1.0
        s+=w*np.sum(K); ws+=w*len(K)
    return s/max(ws,1e-12)

def build_recurrence_matrix(traj, epsilon):
    T=len(traj); R=np.zeros((T,T),dtype=bool); bs=500
    for i0 in range(0,T,bs):
        i1=min(i0+bs,T)
        for j0 in range(0,T,bs):
            j1=min(j0+bs,T)
            diff=traj[i0:i1,np.newaxis,:]-traj[np.newaxis,j0:j1,:]
            R[i0:i1,j0:j1]=np.sqrt(np.sum(diff**2,axis=2))<epsilon
    return R

def compute_rr(R):
    T=R.shape[0]; return (np.sum(R)-T)/(T*(T-1))

def find_diagonal_lines(R, l_min=2):
    T=R.shape[0]; lines=[]
    for k in range(1,T):
        cl=0
        for i in range(T-k):
            if R[i,i+k]: cl+=1
            else:
                if cl>=l_min: lines.append(cl)
                cl=0
        if cl>=l_min: lines.append(cl)
    for k in range(1,T):
        cl=0
        for i in range(T-k):
            if R[i+k,i]: cl+=1
            else:
                if cl>=l_min: lines.append(cl)
                cl=0
        if cl>=l_min: lines.append(cl)
    return lines

def compute_det(R, l_min=2):
    lines=find_diagonal_lines(R,l_min)
    if not lines: return 0.0
    total=np.sum(R)-R.shape[0]
    return sum(lines)/total if total>0 else 0.0

def find_vertical_lines(R, v_min=2):
    T=R.shape[0]; lines=[]
    for j in range(T):
        cl=0
        for i in range(T):
            if i==j: continue
            if R[i,j]: cl+=1
            else:
                if cl>=v_min: lines.append(cl)
                cl=0
        if cl>=v_min: lines.append(cl)
    return lines

def compute_lam(R, v_min=2):
    lines=find_vertical_lines(R,v_min)
    if not lines: return 0.0
    total=np.sum(R)-R.shape[0]
    return sum(lines)/total if total>0 else 0.0

if __name__=="__main__":
    print("="*60+"\nRQA Baseline Comparison (§4, Table 1)\n"+"="*60)
    DT=0.05; SUB=2; SIGMA=1.0; TAU_WIDTH_TU=2.0
    pts_per_tu=1.0/(DT*SUB)  # =10 points per time unit
    tw_idx=max(1,int(TAU_WIDTH_TU*pts_per_tu))  # =20

    # Generate trajectories
    traj_vdp=van_der_pol(mu=1.5,T=300,dt=DT); traj_vdp=traj_vdp[len(traj_vdp)//3:]
    traj_ou=ou_process(theta=0.5,sigma_ou=1.5,T=300,dt=DT); traj_ou=traj_ou[len(traj_ou)//3:]
    vs=traj_vdp[::SUB]; os_=traj_ou[::SUB]
    print(f"VdP: {vs.shape}, OU: {os_.shape}")

    # ── Sweep τ_center to find peak ──
    print("\nSweep τ_center (time units)...")
    sweep_data=[]
    for tc_10x in range(10,250,5):
        tc_tu=tc_10x/10.0
        tc_idx=int(tc_tu*pts_per_tu)
        sv=compute_str(vs,SIGMA,tc_idx,tw_idx,"exp")
        so=compute_str(os_,SIGMA,tc_idx,tw_idx,"exp")
        sweep_data.append({"tc_tu":tc_tu,"tc_idx":tc_idx,"vdp":round(sv,4),"ou":round(so,4),"delta":round(sv-so,4)})

    # Find peak (first fundamental)
    best=max(sweep_data,key=lambda x:x["delta"])
    print(f"Peak: τ_c={best['tc_tu']:.1f} tu ({best['tc_idx']} idx), ΔSTR={best['delta']:.4f}")
    print(f"  VdP={best['vdp']:.4f}, OU={best['ou']:.4f}")

    # Also find second harmonic peak
    # Filter to τ_c > 1.5 * best_tc
    second_half=[s for s in sweep_data if s["tc_tu"]>1.5*best["tc_tu"]]
    if second_half:
        best2=max(second_half,key=lambda x:x["delta"])
        print(f"2nd harmonic: τ_c={best2['tc_tu']:.1f} tu, ΔSTR={best2['delta']:.4f}")

    # ── Table 1 at peak τ_center ──
    tc_peak=best["tc_idx"]
    print(f"\n{'='*60}\nTable 1 at τ_c={best['tc_tu']:.1f} tu (idx={tc_peak})")
    print(f"Window: [{max(1,tc_peak-3*tw_idx)}, {tc_peak+3*tw_idx}] (indices)")
    print(f"{'='*60}")

    sw=compute_str(vs,SIGMA,tc_peak,tw_idx,"exp")
    ow=compute_str(os_,SIGMA,tc_peak,tw_idx,"exp")
    sn=compute_str(vs,SIGMA,tc_peak,tw_idx,"flat")
    on=compute_str(os_,SIGMA,tc_peak,tw_idx,"flat")
    dw_abs=sw-ow; dn_abs=sn-on
    dw_ratio=dw_abs/max(ow,1e-8); dn_ratio=dn_abs/max(on,1e-8)
    gain=dw_ratio/dn_ratio if abs(dn_ratio)>1e-8 else float('inf')

    print(f"STR(w):  VdP={sw:.4f} OU={ow:.4f} Δ={dw_abs:.4f} ratio={dw_ratio:.2f}")
    print(f"STR(nw): VdP={sn:.4f} OU={on:.4f} Δ={dn_abs:.4f} ratio={dn_ratio:.2f}")
    print(f"Temporal weighting gain: {gain:.1f}×")

    # ── RQA at matching ε ──
    epsilon=SIGMA
    print(f"\nRQA (ε={epsilon})...")
    t0=time.time()
    Rv=build_recurrence_matrix(vs,epsilon); Ro=build_recurrence_matrix(os_,epsilon)
    print(f"  Built in {time.time()-t0:.1f}s")
    rr_v=compute_rr(Rv); rr_o=compute_rr(Ro)
    det_v=compute_det(Rv,2); det_o=compute_det(Ro,2)
    lam_v=compute_lam(Rv,2); lam_o=compute_lam(Ro,2)

    # ── Final Table ──
    metrics=[
        {"name":"STR (with w)","ctrl":"Explicit (τ_min, τ)","vdp":round(sw,4),
         "ou":round(ow,4),"delta":round(dw_abs,4),"disc":round(dw_ratio,2)},
        {"name":"STR (without w)","ctrl":"None","vdp":round(sn,4),
         "ou":round(on,4),"delta":round(dn_abs,4),"disc":round(dn_ratio,2)},
        {"name":"RQA-RR","ctrl":"None","vdp":round(rr_v,4),"ou":round(rr_o,4),
         "delta":round(rr_v-rr_o,4),"disc":round((rr_v-rr_o)/max(rr_o,1e-8),2)},
        {"name":"RQA-DET","ctrl":"Implicit (ℓ_min)","vdp":round(det_v,4),
         "ou":round(det_o,4),"delta":round(det_v-det_o,4),
         "disc":round((det_v-det_o)/max(det_o,1e-8),2)},
        {"name":"RQA-LAM","ctrl":"Implicit (v_min)","vdp":round(lam_v,4),
         "ou":round(lam_o,4),"delta":round(lam_v-lam_o,4),
         "disc":round((lam_v-lam_o)/max(lam_o,1e-8),2)},
    ]

    print(f"\n{'Metric':25s}|{'Ctrl':22s}|{'VdP':>8s}|{'OU':>8s}|{'Δ':>8s}|{'Disc':>8s}")
    print("-"*75)
    for m in metrics:
        print(f"{m['name']:25s}|{m['ctrl']:22s}|{m['vdp']:8.4f}|{m['ou']:8.4f}|{m['delta']:8.4f}|{m['disc']:8.2f}")

    out={"metadata":{"experiment":"rqa_baseline","vdp_mu":1.5,"ou_theta":0.5,"ou_sigma":1.5,
         "T":300,"dt":DT,"sub":SUB,"sigma":SIGMA,"tau_width_tu":TAU_WIDTH_TU,
         "tau_width_idx":tw_idx,"peak_tc_tu":best["tc_tu"],"peak_tc_idx":tc_peak,
         "peak_delta_str":best["delta"],"epsilon":epsilon,
         "vdp_shape":list(vs.shape),"ou_shape":list(os_.shape),
         "gain":round(gain,1)},
         "metrics":metrics,
         "sweep":[s for s in sweep_data if 4.0<=s["tc_tu"]<=24.0]}
    p=OUT_DIR/"rqa_comparison.json"
    with open(p,"w") as f: json.dump(out,f,indent=2)
    print(f"\n→ Saved: {p}")

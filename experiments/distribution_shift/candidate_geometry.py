import sys,time,numpy as np,pandas as pd
from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from safenav.config import load_config,get_stage
from safenav.factory import make_env
from safenav.evaluation.feasibility import check_feasibility,free_space_mask
C={ # name:(goal_sampling, n range, radius range, clearance)
"ID clip 8-15":("clip",(8,15),(.3,.8),1.0),"ID rej 8-15":("rejection",(8,15),(.3,.8),1.0),"R4 dense 15-25":("rejection",(15,25),(.3,.8),1.0),
"B1 14-18 c0.8":("rejection",(14,18),(.3,.8),.8),"B2 15-20 c0.7":("rejection",(15,20),(.3,.8),.7),"B3 16-22 r.2-.6 c0.7":("rejection",(16,22),(.2,.6),.7),
"C1 20-30 c0.5":("rejection",(20,30),(.3,.8),.5),"C2 25-35 r.15-.5 c0.5":("rejection",(25,35),(.15,.5),.5),"C3 12-18 r.5-1.2 c0.6":("rejection",(12,18),(.5,1.2),.6)}
rows=[]
for k,(gs,n,r,c) in C.items():
    cfg=load_config(overrides={"env.goal_sampling":gs}); t=dict(get_stage(cfg,"expert"),min_obstacles=n[0],max_obstacles=n[1])
    e=make_env(cfg,task=t,safety_filter=False); m=e.unwrapped.obstacle_map; m.obstacle_radius_range=r; m.min_clearance=c
    for i in range(200):
        t0=time.perf_counter(); e.reset(seed=77_000_000+i); tg=time.perf_counter()-t0
        b=e.unwrapped; o=[(x.x,x.y,x.radius) for x in m.obstacles]
        t0=time.perf_counter(); f=check_feasibility(b.robot_pos,b.goal_pos,o,10,.3,.5,.3,.1); tf=time.perf_counter()-t0
        fr,_=free_space_mask(o,10,.3,.3,.1); d=np.linalg.norm(b.goal_pos-b.robot_pos)
        P=np.array(o); D=np.hypot(P[:,None,0]-P[None,:,0],P[:,None,1]-P[None,:,1])-P[:,None,2]-P[None,:,2]; np.fill_diagonal(D,9)
        rows.append((k,len(o),np.pi*(P[:,2]**2).sum(),fr.mean(),(D.min(1)<1.2).mean(),D.min(),f.reachable,d,f.shortest_path/max(d-.5,.1) if f.reachable else np.nan,f.shortest_path if f.reachable else np.nan,tg*1e3,tf*1e3,int(b.goal_sampling_fallback)))
d=pd.DataFrame(rows,columns="cond n_placed area safe_frac share_gap<1.2 min_gap feasible dist detour path gen_ms feas_ms fb".split())
print(d.groupby("cond",sort=False).agg(n_min=("n_placed","min"),n=("n_placed","mean"),n_max=("n_placed","max"),area=("area","mean"),safe=("safe_frac","mean"),tight=("share_gap<1.2","mean"),min_gap=("min_gap","mean"),feas=("feasible","mean"),dist=("dist","mean"),detour=("detour","median"),det90=("detour",lambda x:x.quantile(.9)),path=("path","mean"),gen=("gen_ms","mean"),fms=("feas_ms","mean")).round(2).to_string())

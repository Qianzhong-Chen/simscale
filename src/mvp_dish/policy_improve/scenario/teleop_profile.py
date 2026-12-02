"""Teleop action profile of the 90 real dish episodes (pim-scenario): joint speed, gripper timing, bimanual overlap.
Target profile for the scenario code-as-policy. CPU only.
    ~/miniforge3/envs/yam_lab/bin/python teleop_profile.py > /nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/teleop_profile.json
"""
import numpy as np, glob, json
root='/nfs_us/david_chen/dataset/1013_delivery_variable_dish/place_the_mixed_dishes_into_the_plastic_bin'
eps=sorted(glob.glob(root+'/episode_*'))
pc=lambda x:[round(float(np.percentile(x,p)),3) for p in (10,50,90,99)]
res={}
spd={'left':[], 'right':[]}; cyc={'left':[], 'right':[]}; gv=[]; trans_close=[]; trans_open=[]; hold=[]; idle_open=[]
tcp_lin=[]; both=[]; per_cycle_s=[]
for e in eps:
    A={s:np.load(f'{e}/action-{s}-pos.npy') for s in ('left','right')}
    T=len(A['left'])
    mv={}
    for s in ('left','right'):
        q=A[s][:,:6]; g=A[s][:,6]; gv.append(g)
        v=np.abs(np.diff(q,axis=0)).max(1)*30
        spd[s].append(v); mv[s]=v>0.05
        closed=g<0.5
        e1=np.diff(closed.astype(int)); st=np.where(e1==1)[0]; en=np.where(e1==-1)[0]
        cyc[s].append(len(st))
        for a in st:
            # closing transition: walk back while g is decreasing (with tolerance), forward until g stops decreasing
            i=a
            while i>0 and g[i-1]>g[i]+1e-4: i-=1
            j=a
            while j<T-1 and g[j+1]<g[j]-1e-4: j+=1
            trans_close.append((j-i)/30)
            nx=en[en>a]
            if len(nx):
                hold.append((nx[0]-a)/30)
                b=nx[0]; i=b
                while i>0 and g[i-1]<g[i]-1e-4: i-=1
                j=b
                while j<T-1 and g[j+1]>g[j]+1e-4: j+=1
                trans_open.append((j-i)/30)
        # open-and-idle gap between release and next grasp
        for k in range(len(en)):
            nxt=st[st>en[k]]
            if len(nxt): idle_open.append((nxt[0]-en[k])/30)
    both.append(float(np.mean(mv['left']&mv['right'])))
g=np.concatenate(gv)
res['gripper_value_pct_10_50_90_99']=pc(g)
res['gripper_open_level_p90']=round(float(np.percentile(g,90)),3)
for s in ('left','right'):
    v=np.concatenate(spd[s]); res[f'{s}_max_joint_speed_rad_s_all']=pc(v); res[f'{s}_moving_only']=pc(v[v>0.05])
    res[f'{s}_grasp_cycles_per_ep']=pc(cyc[s])
res['close_transition_s']=pc(trans_close); res['open_transition_s']=pc(trans_open)
res['hold_s(close->open)']=pc(hold); res['open_gap_s(release->next close)']=pc(idle_open)
res['frac_time_both_arms_moving_per_ep']=pc(both)
print(json.dumps(res,indent=1))

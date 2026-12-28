"""Independent confirmation of exploratory Phase 5 result (no retuning).

Before seeing any outcomes on 4500..4531, freeze original repo ML (FIFO
tree, risk weight 1) against strongest rule-only candidate selected on
3500..3507, and original matched-weight rule as ablation.

Primary Holm family: pooled weighted deadline-miss difference versus the
two controls, and change in that difference from 6 to 24 agents, averaging
profiles within each seed. Lower values better. Same seeds/traces for all
policies, independent unit is seed. Secondary Holm family: other pooled
metrics versus both controls. Separate exploratory scenario family: all
metrics vs both controls. No tuning on these seeds.
"""
from __future__ import annotations
import json,time
import pandas as pd
import numpy as np
from scipy import stats
from .phase5 import OUT,run_grid,contrasts,holm,METRICS
SEEDS=range(4500,4532)

def main():
    sel=json.loads((OUT/'selected.json').read_text())
    tuned=sel['nonml']
    configs=[tuned,('legacy','legacy',1.,2,1,.1,0),('original_rule','rule',0.,2,1,.1,0)]
    protocol={'seeds':list(SEEDS),'configurations':configs,'primary':['pooled_weighted_miss_vs_each_control','change_in_ML_minus_control_weighted_miss_24_minus_6_vs_each_control'],'secondary':METRICS[1:]}
    (OUT/'confirm_protocol.json').write_text(json.dumps(protocol,indent=2))
    d=run_grid(SEEDS,configs);d.to_csv(OUT/'confirm_raw.csv',index=False)
    controls=[tuned[0],'original_rule'];primary=[];secondary=[];scenarios=[]
    for b in controls:
        primary.append(contrasts(d,'legacy',b,['weighted_miss']))
        g=d[d.policy.isin(['legacy',b])].groupby(['seed','n_agents','policy']).weighted_miss.mean().unstack('policy')
        diff=(g.legacy-g[b]).unstack('n_agents')
        delta=diff[24]-diff[6]; n=len(delta)
        mean=delta.mean();half=stats.t.ppf(.975,n-1)*delta.std(ddof=1)/np.sqrt(n)
        primary.append(pd.DataFrame([dict(n_agents='24 minus 6',profile='all',a='legacy',b=b,metric='weighted_miss_interaction',n=n,a_mean=diff[24].mean(),b_mean=diff[6].mean(),delta=mean,ci_low=mean-half,ci_high=mean+half,p=stats.ttest_1samp(delta,0).pvalue)]))
        secondary.append(contrasts(d,'legacy',b,METRICS[1:]))
        scenarios.append(contrasts(d,'legacy',b,METRICS,True))
    for name,tables in [('primary',primary),('secondary',secondary),('scenarios',scenarios)]:
        r=holm(pd.concat(tables,ignore_index=True));r.to_csv(OUT/f'confirm_{name}.csv',index=False)
        print(name.upper()+'\n'+(r if name=='primary' else r[r.p_holm<.05]).to_string(index=False),flush=True)
    d.groupby(['n_agents','profile','policy'])[METRICS+['actual_offered_load','n_messages']].mean().reset_index().to_csv(OUT/'confirm_means.csv',index=False)
if __name__=='__main__':
    start=time.time();main();print('elapsed',time.time()-start,flush=True)

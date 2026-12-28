"""Follow-up: scale agent count and offered bit rate together, and learn
whether sending now rather than after one other queued message saves a deadline.

Predeclared protocol (seeds disjoint from phases 1-4):
  Train: 3000..3011. Validation: 3500..3507. Test: 4000..4023.
  6, 12, 18, 24 agents; 0.30, 0.60, 0.90, 1.20 nominal load.
  Original workload and independently diversified size/deadline (25% draws
  from marginal class distribution for each attribute; preserves marginal
  distributions in expectation). Same 120-s link and nonpreemptive simulator.
  Tuning objective inherited from phase 2: .5 high + .3 medium + .2 low miss.
  Primary test: per-seed mean weighted miss across all 8 scenarios, paired
  t-test with Holm correction for the two planned contrasts (new ML vs
  best non-ML and vs old ML). Secondary endpoint metrics pooled across
  scenarios, Holm-corrected within the full secondary family. Per-scenario
  contrasts (descriptive) are separately Holm-corrected, not cherry-picked.
  No test runs until candidate parameters written. No future trace at inference.
"""
from __future__ import annotations
import argparse, itertools, json, math, warnings, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.tree import DecisionTreeClassifier
from .workload import ScenarioConfig, generate_trace, default_classes
from .models import Trace
from .policies import RuleBased
from .simulator import simulate
from .metrics import summarize
from .features import FEATURE_NAMES, candidate_features
from .ml_policy import FastTree, MLAssisted

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/phase5'
TRAIN=range(3000,3012)
VAL=range(3500,3508)
TEST=range(4000,4024)
AGENTS=(6,12,18,24)
PROFILES=('original','diverse')
SCENARIOS=list(itertools.product(AGENTS,PROFILES))
PARAMS=dict(w_crit=2.,w_urg=1.,w_aging=.1,urgency_scale_s=1.)
EXTRA=('alternative_est_tx_s','alternative_criticality','alternative_est_slack_s')
# Fixed before data collection. Same alternative chooser for learned and heuristic controls.
RULE_GRID=[(c,u,a) for c,u,a in [(2,1,.1),(1,1,.1),(4,1,.1),(2,.5,.1),(2,2,.1),(2,1,.25),(2,1,.05),(2,1,.5)]]
BOOST_GRID=(.5,1.,2.,4.)
WORKERS=8

def make_trace(seed,n_agents,profile):
    tr=generate_trace(ScenarioConfig(seed=seed,n_agents=n_agents,load=.3*n_agents/6))
    if profile=='diverse':
        # Draw independent size/deadline attributes from the original marginal
        # distributions, without any labels/outcomes from a policy.
        rng=np.random.default_rng([seed,n_agents,3301])
        cs=default_classes(); lev=sorted(cs); weights=[cs[c].task_share for c in lev]
        messages=[]
        for m in tr.messages:
            size, rel=m.payload_bytes,m.deadline_at-m.created_at
            if rng.random()<.25:
                spec=cs[int(rng.choice(lev,p=weights))]
                size=int(rng.integers(spec.size_bytes[0],spec.size_bytes[1]+1))
            if rng.random()<.25:
                spec=cs[int(rng.choice(lev,p=weights))]
                rel=float(rng.uniform(*spec.rel_deadline_s))
            messages.append(replace(m,payload_bytes=size,deadline_at=m.created_at+rel))
        tr=replace(tr,messages=messages,config={**tr.config,'profile':profile,'independent_attribute_redraw_probability':.25})
    return tr

def base_scores(X,c=2.,u=1.,a=.1):
    slack=X[:,5]
    urgency=np.where(slack>=0,np.exp(-np.maximum(0,slack)),0.)
    return c*X[:,0]/2+u*urgency+a*X[:,3]/10

def alternative_features(queue,state,prop=.02):
    X=candidate_features(queue,state,prop)
    if len(queue)<2: return X,None,None
    # Stable max score / smallest id, exactly the original rule's tie break.
    ids=np.fromiter((m.message_id for m in queue),np.int64,len(queue))
    order=np.lexsort((ids,-base_scores(X)))
    alt=np.full(len(queue),order[0],dtype=int);alt[order[0]]=order[1]
    augmented=np.column_stack([X,X[alt,4],X[alt,0],X[alt,5]])
    return X,augmented,alt

class Boost:
    def __init__(self,kind,weight=1.,model=None,c=2.,u=1.,a=.1):
        self.name=kind;self.kind=kind;self.weight=weight
        self.c,self.u,self.a=c,u,a
        self.tree=FastTree(model) if model is not None else None
    def select(self,queue,state):
        if len(queue)==1:return 0
        if self.kind=='rule':
            X=candidate_features(queue,state,.02)
            score=base_scores(X,self.c,self.u,self.a)
        elif self.kind=='legacy':
            X=candidate_features(queue,state,.02)
            score=base_scores(X)+self.weight*np.where(X[:,5]>=0,self.tree.risk(X),0.)
        else:
            X,Z,alt=alternative_features(queue,state)
            if self.kind=='heuristic':
                # Same extra feature and objective as ML; deterministic
                # estimate: now feasible, but one alternative ahead misses.
                p=((X[:,5]>=0)&(X[:,5]<Z[:,12])).astype(float)
            else:
                p=self.tree.risk(Z)
            # 1x/1.5x/2.5x proportional to fixed original objective weights.
            score=base_scores(X)+self.weight*p*np.choose(X[:,0].astype(int),[1.,1.5,2.5])
        ids=np.fromiter((m.message_id for m in queue),np.int64,len(queue))
        return int(np.lexsort((ids,-score))[0])

def collect(args):
    seed,n,profile=args;tr=make_trace(seed,n,profile)
    rng=np.random.default_rng([seed,n,185])
    xx=[]; yy=[]
    def observe(queue,state):
        if len(queue)<2:return
        X,Z,alt=alternative_features(queue,state)
        # Uniform samples plus actual baseline winner, to cover the deployed decision.
        k=min(4,len(queue));pick=np.unique(np.r_[rng.choice(len(queue),k,replace=False),alt[0]])
        # Labels ONLY: exact completion from simulator ground-truth link.
        # Compare immediate dispatch to dispatch after one alternative.
        for i in pick:
            m=queue[i]; other=queue[alt[i]]
            now=state.now
            end_now=tr.link.finish_time(now,m.payload_bits)+tr.prop_delay_s
            after=tr.link.finish_time(now,other.payload_bits)
            end_later=tr.link.finish_time(after,m.payload_bits)+tr.prop_delay_s
            xx.append(Z[i]); yy.append(int(end_now<=m.deadline_at<end_later))
    simulate(tr,RuleBased(**PARAMS),on_decision=observe)
    return np.asarray(xx),np.asarray(yy)

def legacy_model():
    # Repo used sklearn 1.10; this environment uses 1.8. Decode only the
    # existing serialized numerical tree arrays, no retraining or modification.
    import sklearn.tree._tree as module
    original=module.Tree
    class Proxy:
        def __init__(self,*args):pass
        def __setstate__(self,s):
            nodes=s['nodes']; assert (nodes['split_kind'][nodes['left_child']!=-1]==0).all()
            self.children_left=nodes['left_child'];self.children_right=nodes['right_child']
            self.feature=nodes['feature'];self.threshold=nodes['threshold'];self.value=s['values']
            self.max_depth=s['max_depth']
    try:
        module.Tree=Proxy
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model=joblib.load(ROOT/'results/phase3/fifo/model.joblib')
    finally:module.Tree=original
    assert model.tree_.max_depth==8 and len(model.tree_.children_left)==359
    model.get_depth=lambda: model.tree_.max_depth
    return model

def configs():
    r=[(f'rule_{c}_{u}_{a}','rule',0.,c,u,a,0) for c,u,a in RULE_GRID]
    h=[(f'heuristic_{w}','heuristic',w,2,1,.1,0) for w in BOOST_GRID]
    m=[(f'ml_d{d}_w{w}','ml',w,2,1,.1,d) for d,w in itertools.product((5,8),BOOST_GRID)]
    return r+h+m

MODELS={}
LEGACY=None
def init_worker():
    global MODELS,LEGACY
    MODELS={d:joblib.load(OUT/f'save_tree_depth{d}.joblib') for d in (5,8)}
    LEGACY=legacy_model()

def evaluate_one(args):
    seed,n,profile,confs=args;tr=make_trace(seed,n,profile)
    rows=[]
    offered=sum(m.payload_bits for m in tr.messages)/tr.config['duration_s']/tr.nominal_capacity_bps
    for name,kind,w,c,u,a,d in confs:
        model=MODELS[d] if kind=='ml' else LEGACY if kind=='legacy' else None
        p=Boost(kind,w,model,c,u,a)
        if name=='legacy':
            # Use the original policy implementation and tree, not a surrogate.
            p=MLAssisted(model)
        s=summarize(simulate(tr,p))
        obj=.5*s['miss_rate_high']+.3*s['miss_rate_medium']+.2*s['miss_rate_low']
        s.update(policy=name,seed=seed,n_agents=n,profile=profile,nominal_load=.3*n/6,
                 actual_offered_load=offered,weighted_miss=obj)
        rows.append(s)
    return rows

def run_grid(seeds,confs):
    tasks=[(s,n,p,confs) for s in seeds for n,p in SCENARIOS]
    rows=[]
    with ProcessPoolExecutor(WORKERS,initializer=init_worker) as pool:
        for i,rr in enumerate(pool.map(evaluate_one,tasks),1):
            rows.extend(rr)
            if i%16==0:print(f'grid: {i}/{len(tasks)} scenarios',flush=True)
    return pd.DataFrame(rows)

def train():
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        data=list(pool.map(collect,[(s,n,p) for s in TRAIN for n,p in SCENARIOS]))
    X=np.concatenate([x for x,y in data]);y=np.concatenate([y for x,y in data])
    assert len(np.unique(y))==2
    for d in (5,8):
        m=DecisionTreeClassifier(max_depth=d,min_samples_leaf=100,random_state=2026).fit(X,y)
        joblib.dump(m,OUT/f'save_tree_depth{d}.joblib')
    meta={'training_seeds':list(TRAIN),'validation_seeds':list(VAL),'test_seeds':list(TEST),
          'features':list(FEATURE_NAMES)+list(EXTRA),'n_train':len(y),'positive_rate':float(y.mean()),
          'scenarios':SCENARIOS,'validation_objective':'0.5*high+0.3*medium+0.2*low',
          'candidate_grid':configs()}
    (OUT/'protocol.json').write_text(json.dumps(meta,indent=2))
    print('TRAIN:',len(y),'rows, positive',y.mean(),flush=True)

def validate():
    confs=configs();d=run_grid(VAL,confs)
    d.to_csv(OUT/'validation_raw.csv',index=False)
    rank=d.groupby('policy').weighted_miss.mean().sort_values()
    rank.to_csv(OUT/'validation_rank.csv')
    selected={}
    for group,opts in [('rule',[x for x in confs if x[1]=='rule']),('nonml',[x for x in confs if x[1]!='ml']),('ml',[x for x in confs if x[1]=='ml'])]:
        selected[group]=min(opts,key=lambda x:rank[x[0]])
    (OUT/'selected.json').write_text(json.dumps(selected,indent=2))
    print(rank.to_string(),flush=True); print('FROZEN:',selected,flush=True)

METRICS=['weighted_miss','miss_rate_high','miss_rate_medium','miss_rate_low','goodput_mbps','p95_delay_s','max_wait_low_s','throughput_mbps']
def holm(df):
    df=df.copy();p=df.p.to_numpy();order=np.argsort(p);adjusted=np.empty(len(p));adjusted[order]=np.minimum(1.,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    df['p_holm']=adjusted;return df

def contrasts(df,a,b,metrics,scenario=False):
    rows=[]
    groups=df.groupby(['n_agents','profile']) if scenario else [(('all','all'),df)]
    for (n,profile),g in groups:
        for m in metrics:
            pa=g[g.policy==a].groupby('seed')[m].mean()
            pb=g[g.policy==b].groupby('seed')[m].mean()
            paired=pd.concat([pa,pb],axis=1).dropna();delta=paired.iloc[:,0]-paired.iloc[:,1]
            nn=len(delta);sd=delta.std(ddof=1)
            half=stats.t.ppf(.975,nn-1)*sd/np.sqrt(nn)
            p=stats.ttest_1samp(delta,0).pvalue if sd>0 else (1. if delta.mean()==0 else 0.)
            rows.append(dict(n_agents=n,profile=profile,a=a,b=b,metric=m,n=nn,
                             a_mean=paired.iloc[:,0].mean(),b_mean=paired.iloc[:,1].mean(),delta=delta.mean(),
                             ci_low=delta.mean()-half,ci_high=delta.mean()+half,p=p))
    return pd.DataFrame(rows)

def test():
    sel=json.loads((OUT/'selected.json').read_text())
    configurations={x[0]:x for x in sel.values()}
    # Include frozen historical rule and ML to distinguish optimization from scale effect.
    for x in [('legacy','legacy',1.,2,1,.1,0),('original_rule','rule',0.,2,1,.1,0)]:configurations[x[0]]=x
    d=run_grid(TEST,list(configurations.values()))
    d.to_csv(OUT/'test_raw.csv',index=False)
    a=sel['ml'][0]; b=sel['nonml'][0]
    primary=holm(pd.concat([contrasts(d,a,c,['weighted_miss']) for c in [b,'legacy']],ignore_index=True))
    secondary=holm(pd.concat([contrasts(d,a,c,METRICS[1:]) for c in [b,'legacy']],ignore_index=True))
    by=holm(pd.concat([contrasts(d,a,b,METRICS,True),contrasts(d,'legacy','original_rule',METRICS,True)],ignore_index=True))
    primary.to_csv(OUT/'test_primary.csv',index=False);secondary.to_csv(OUT/'test_secondary.csv',index=False);by.to_csv(OUT/'test_scenario.csv',index=False)
    means=d.groupby(['n_agents','profile','policy'])[METRICS+['actual_offered_load','n_messages']].mean().reset_index()
    means.to_csv(OUT/'test_means.csv',index=False)
    print('PRIMARY\n'+primary.to_string(index=False),flush=True)
    print('SECONDARY\n'+secondary.to_string(index=False),flush=True)
    print('SCENARIO significant\n'+by[by.p_holm<.05].to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['train','validate','test','all']);args=p.parse_args()
    for stage,fn in [('train',train),('validate',validate),('test',test)]:
        if args.stage in (stage,'all'):
            start=time.time();fn();print(stage,'elapsed',round(time.time()-start,1),flush=True)

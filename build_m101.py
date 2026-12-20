"""Generate M10.1 signal attribution, eligibility and route-extension master."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).parent
BASE = ROOT / "notebooks" / "NOVARTIS_M10_SIGNAL_DYNAMICS_SURVIVAL_MASTER.ipynb"
if not BASE.is_file():
    raise FileNotFoundError("Build M10 before M10.1.")

source_nb = json.loads(BASE.read_text())
# Preserve the audited data contract, M06/M08.1 factories, and M10 signal
# extraction/atlas. Replace the broad M10 tournament from section 14 onward.
cells = copy.deepcopy(source_nb["cells"][:37])


def joined(value):
    return "".join(value) if isinstance(value, list) else (value or "")


def set_source(cell, value):
    cell["source"] = dedent(value).strip("\n").splitlines(keepends=True)


for i, cell in enumerate(cells, 1):
    cell["id"] = f"m101-{i:03d}"
    text = joined(cell.get("source"))
    text = text.replace(
        "Novartis M10 — Clinical signal dynamics and route-calibrated survival master",
        "Novartis M10.1 — Signal attribution, eligibility and route extension master",
    )
    text = text.replace("NOVARTIS_M10_", "NOVARTIS_M101_")
    text = text.replace("m10_cache", "m101_cache")
    text = text.replace("m10_compact_features_", "m101_compact_features_")
    text = text.replace("m10_signals_", "m101_signals_")
    text = text.replace("M10_SHARED_VERSION", "M101_SHARED_VERSION")
    text = text.replace("M10_VERSION='1.0.0'", "M101_VERSION='1.0.0'")
    text = text.replace(
        "DEV_SEEDS=(31013,) if SMOKE else ((31013,37003) if FAST else (31013,37003,43003))\n"
        "SELECT_SEEDS=(47017,) if SMOKE else ((47017,53003) if FAST else (47017,53003,59009))\n"
        "LOCKED_SEEDS=(61001,) if SMOKE else ((61001,67003) if FAST else (61001,67003,71011,73009,79001))",
        "DEV_SEEDS=(83003,) if SMOKE else ((83003,89009) if FAST else (83003,89009,97001))\n"
        "SELECT_SEEDS=(101003,) if SMOKE else ((101003,103001) if FAST else (101003,103001,107021))\n"
        "LOCKED_SEEDS=(109001,) if SMOKE else ((109001,113011) if FAST else (109001,113011,127003,131009,137029))",
    )
    set_source(cell, text)

set_source(cells[0], r'''
# Novartis M10.1 — Signal attribution, eligibility and route extension master

M10 found a small but consistent complete-route gain from `S_change__w025`.  M10.1 does
not reopen its locked seeds or tune its weight.  It asks three narrower questions:

1. Did the gain come from physiology, simple early response, or monitoring intensity?
2. Can a prespecified reliability gate avoid correcting temporally weak patients?
3. Can the same prior-independent signal representation improve the 468-patient no-prior route?

The exact M10 correction is reproduced as a frozen control.  Every new correction keeps
weight `0.025`, is centred within its eligible route on outer-training patients only, and
uses entirely new development, selection and locked seeds.  Broad AFT/CatBoost/neural
tournaments are removed.  The trial head remains M06 automatically; a small invariant
trial blend is exported only as an explicitly experimental submission.
''')


def md(value):
    cells.append({"cell_type": "markdown", "id": f"m101-{len(cells)+1:03d}",
                  "metadata": {}, "source": dedent(value).strip("\n").splitlines(keepends=True)})


def code(value):
    cells.append({"cell_type": "code", "id": f"m101-{len(cells)+1:03d}",
                  "execution_count": None, "metadata": {}, "outputs": [],
                  "source": dedent(value).strip("\n").splitlines(keepends=True)})


md('''
## 14 · Compact early-response and attribution panels

The broad 214–459 feature M10 panels are replaced by small hypothesis-led views.  Change
points are restricted to ECOG, weight, heart rate and blood pressure, where at least one
third of patients have five real observations.  QoL contributes level and two-point change
only; ECG contributes level/recency only.  Monitoring variables are isolated as a negative
control rather than mixed silently into physiology.
''')

code(r'''
M101_VERSION='1.0.0'
SIGNAL_WEIGHT=.025
CORE_PREFIXES=['ecog','weight','hr','sysbp','diabp']
QOL_PREFIXES=['qol_global','qol_function','qol_symptom','br_symptom','br_function']

def existing(names):return nonconstant_columns(X_train,[c for c in names if c in X_train])
def prefixed(prefixes,suffixes):return existing([f'{p}__{s}' for p in prefixes for s in suffixes])

# Explicit early changes make Day-30 information available without a dense interpolation.
early_train=pd.DataFrame(index=train.index); early_test=pd.DataFrame(index=test.index)
for prefix in CORE_PREFIXES:
    for destination,source in [(early_train,signal_train),(early_test,signal_test)]:
        l0=source.get(f'{prefix}__l0'); l30=source.get(f'{prefix}__l30'); l60=source.get(f'{prefix}__l60'); l99=source.get(f'{prefix}__l99')
        destination[f'{prefix}__early_delta']=l30-l0
        destination[f'{prefix}__mid_delta']=l60-l30
        destination[f'{prefix}__late_delta']=l99-l60
        destination[f'{prefix}__early_observed']=(l0.notna()&l30.notna()).astype(float)
feature_family.update({c:'m101_early' for c in early_train})
X_train=pd.concat([X_train,early_train],axis=1); X_test=pd.concat([X_test,early_test],axis=1)

BASE_SAFE=[c for c in BASE_COLS if c not in {'SAECOUNT','CTCCOUNT','CMCOUNT'}]
M10_EXACT_COLS=list(dict.fromkeys(BASE_SAFE+
    existing([c for c in signal_train if signal_family.get(c)=='signal_level'])+
    existing([c for c in signal_train if signal_family.get(c)=='signal_change'])))

LEVEL_COLS=prefixed(CORE_PREFIXES,['baseline','l30','latest','min','max'])+prefixed(QOL_PREFIXES,['baseline','latest'])+prefixed(['qtcf'],['latest','max'])
EARLY_COLS=prefixed(CORE_PREFIXES,['l0','l30','l60'])+existing([c for c in early_train if c.endswith(('early_delta','mid_delta'))])
ACTUAL_CHANGE_COLS=prefixed(CORE_PREFIXES,['change_day','change_magnitude','change_adverse','days_after_change'])
TRANSITION_COLS=prefixed(['ecog','weight'],['adverse_steps','recovery_steps','persistent_adverse'])
COMPACT_SIGNAL_COLS=list(dict.fromkeys(
    prefixed(['ecog','weight'],['baseline','l30','latest','adverse_delta','slope','change_day','change_adverse','persistent_adverse'])+
    prefixed(['hr','sysbp','diabp'],['baseline','l30','latest','slope','sd'])+
    prefixed(QOL_PREFIXES,['baseline','latest'])+
    prefixed(['qtcf'],['latest','max','delta','n'])+
    existing([c for c in early_train if c.endswith(('early_delta','mid_delta'))])
))
MONITOR_COLS=list(dict.fromkeys(OBS_COLS+prefixed(CORE_PREFIXES,['n','span','last_day','days_since_last','has_slope','has_change'])))
TRIAL_INVARIANT_COLS=list(dict.fromkeys(BASE_SAFE+prefixed(['ecog','weight'],['baseline','l30','latest'])+
    existing([c for c in early_train if c.startswith(('ecog__','weight__')) and c.endswith('early_delta')])))

panel_inventory=pd.DataFrame([
 {'panel':'M10_exact','features':len(M10_EXACT_COLS)},
 {'panel':'levels','features':len(existing(BASE_SAFE+LEVEL_COLS))},
 {'panel':'early','features':len(existing(BASE_SAFE+EARLY_COLS))},
 {'panel':'actual_change','features':len(existing(BASE_SAFE+LEVEL_COLS+ACTUAL_CHANGE_COLS))},
 {'panel':'monitor_only','features':len(existing(BASE_SAFE+MONITOR_COLS))},
 {'panel':'compact_signal','features':len(existing(BASE_SAFE+COMPACT_SIGNAL_COLS))},
 {'panel':'trial_invariant','features':len(existing(TRIAL_INVARIANT_COLS))},
])
display(panel_inventory)
''')

md('''
## 15 · Prespecified reliability gates and candidate ledger

The model is always trained globally on a compatible panel.  A gate affects only whether
its residual may change a patient.  `any5` requires one sufficiently observed core signal;
`multi3` requires at least two core domains with three observations; `deterioration2`
requires two adverse domains among at least three observed.  No thresholds use outcomes.
''')

code(r'''
def gate_mask(frame,name):
    if name=='all':return np.ones(len(frame),dtype=bool)
    counts=np.column_stack([num(frame.get(f'{p}__n',pd.Series(np.nan,index=frame.index))).fillna(0).to_numpy() for p in CORE_PREFIXES])
    if name=='any5':return (counts>=5).any(axis=1)
    if name=='multi3':return (counts>=3).sum(axis=1)>=2
    if name=='deterioration2':
        adverse=num(frame.get('signal_domains_deteriorating',pd.Series(np.nan,index=frame.index))).fillna(0).to_numpy()
        observed=num(frame.get('signal_domains_observed',pd.Series(np.nan,index=frame.index))).fillna(0).to_numpy()
        return (adverse>=2)&(observed>=3)
    raise ValueError(name)

CANDIDATES={
 'FROZEN_M10':{'columns':M10_EXACT_COLS,'routes':['complete'],'gate':'all','centering':'m10_global','hypothesis':'exact M10 replication'},
 'LEVEL_COMPLETE':{'columns':existing(BASE_SAFE+LEVEL_COLS),'routes':['complete'],'gate':'all','hypothesis':'levels explain gain'},
 'EARLY_COMPLETE':{'columns':existing(BASE_SAFE+EARLY_COLS),'routes':['complete'],'gate':'all','hypothesis':'Day-30/60 response'},
 'CHANGE_COMPLETE':{'columns':existing(BASE_SAFE+LEVEL_COLS+ACTUAL_CHANGE_COLS),'routes':['complete'],'gate':'all','hypothesis':'actual physiological change'},
 'MONITOR_COMPLETE':{'columns':existing(BASE_SAFE+MONITOR_COLS),'routes':['complete'],'gate':'all','hypothesis':'monitoring negative control'},
 'COMPACT_COMPLETE':{'columns':existing(BASE_SAFE+COMPACT_SIGNAL_COLS),'routes':['complete'],'gate':'all','hypothesis':'compact physiology'},
 'GATE_ANY5_COMPLETE':{'columns':existing(BASE_SAFE+COMPACT_SIGNAL_COLS),'routes':['complete'],'gate':'any5','hypothesis':'reliable real change'},
 'GATE_MULTI3_COMPLETE':{'columns':existing(BASE_SAFE+COMPACT_SIGNAL_COLS),'routes':['complete'],'gate':'multi3','hypothesis':'multi-domain reliability'},
 'GATE_DET2_COMPLETE':{'columns':existing(BASE_SAFE+COMPACT_SIGNAL_COLS),'routes':['complete'],'gate':'deterioration2','hypothesis':'concordant deterioration'},
 'COMPACT_NOPRIOR':{'columns':existing(BASE_SAFE+COMPACT_SIGNAL_COLS),'routes':['no_prior'],'gate':'multi3','hypothesis':'extend to no-prior'},
 'COMPACT_BOTH':{'columns':existing(BASE_SAFE+COMPACT_SIGNAL_COLS),'routes':['complete','no_prior'],'gate':'multi3','hypothesis':'complete plus no-prior'},
}
candidate_ledger=pd.DataFrame([{'candidate':k,'features':len(v['columns']),'routes':','.join(v['routes']),'gate':v['gate'],'centering':v.get('centering','eligible_route'),'hypothesis':v['hypothesis']} for k,v in CANDIDATES.items()])
display(candidate_ledger)

gate_audit=[]
for gate in ['any5','multi3','deterioration2']:
    mask=gate_mask(X_train,gate)
    for route in ['complete','missing_ecog','no_prior','sparse']:
        r=availability_train.route.eq(route).to_numpy(); gate_audit.append({'gate':gate,'route':route,'eligible':int((mask&r).sum()),'route_n':int(r.sum()),'eligible_%':100*(mask&r).sum()/max(r.sum(),1)})
gate_audit=pd.DataFrame(gate_audit); display(gate_audit.pivot(index='route',columns='gate',values='eligible_%').round(1))
''')

md('''
## 16 · New folds and exact M08.1 reconstruction

M10's development, selection and locked seeds are retired.  M10.1 uses a completely new
bank.  The M08.1 anchor and M06 control are reconstructed inside every outer fold, so the
comparison includes all fitting variation rather than reusing old OOF predictions.
''')

code(r'''
M101_PHASE_SEEDS={'development':DEV_SEEDS,'selection':SELECT_SEEDS,'locked':LOCKED_SEEDS}
M101_FOLDS={}; m101_fold_balance=[]
for phase,seeds in M101_PHASE_SEEDS.items():
    for seed in seeds:
        splitter=StratifiedKFold(N_FOLDS,shuffle=True,random_state=seed)
        for fold,(tr,va) in enumerate(splitter.split(X_train,strata),1):
            M101_FOLDS[phase,seed,fold]=(tr,va)
            m101_fold_balance.append({'phase':phase,'seed':seed,'fold':fold,'n':len(va),'events':int(event.iloc[va].sum()),
                **{r:int(availability_train.iloc[va].route.eq(r).sum()) for r in ['complete','missing_ecog','no_prior','sparse']}})
m101_fold_balance=pd.DataFrame(m101_fold_balance); display(m101_fold_balance.groupby('phase').agg(folds=('fold','size'),events_min=('events','min'),events_max=('events','max'),sparse_max=('sparse','max')))

def calibrate101(payload):
    tr,va,te,imp=payload
    return {'tr':training_percentile(tr,tr),'va':training_percentile(tr,va),'te':training_percentile(tr,te),'importance':imp}

def fit_m081_components(tr,va,seed):
    return {
      'm06':calibrate101(fit_m06_cox(tr,va)),
      'complete_cox':calibrate101(fit_custom_cox(COMPLETE_COLS,tr,va)),
      'complete_aft':calibrate101(fit_custom_aft(COMPLETE_COLS,tr,va,seed)),
      'complete_cat':calibrate101(fit_custom_cat(COMPLETE_COLS,tr,va,seed)),
      'missing_cox':calibrate101(fit_custom_cox(MISSING_ECOG_COLS,tr,va)),
      'no_prior_core':calibrate101(fit_custom_cox(NO_PRIOR_CORE_COLS,tr,va)),
    }

def m081_risk(components,part,routes):
    base=components['m06'][part].copy(); out=base.copy(); routes=np.asarray(routes)
    complete=.50*base+.20*components['complete_cox'][part]+.25*components['complete_aft'][part]+.05*components['complete_cat'][part]
    missing=.80*base+.20*components['missing_cox'][part]; no_prior=.80*base+.20*components['no_prior_core'][part]
    out[routes=='complete']=complete[routes=='complete']; out[routes=='missing_ecog']=missing[routes=='missing_ecog']; out[routes=='no_prior']=no_prior[routes=='no_prior']
    return out

feature_signature=hashlib.sha256('|'.join(f'{c}:{feature_family.get(c)}' for c in X_train.columns).encode()).hexdigest()
M101_RUN_SIGNATURE=hashlib.sha256(json.dumps({'version':M101_VERSION,'data':DATA_SIGNATURE,'features':feature_signature,'folds':N_FOLDS,
  'seeds':{k:list(v) for k,v in M101_PHASE_SEEDS.items()},'weight':SIGNAL_WEIGHT,
  'candidates':{k:{'columns':v['columns'],'routes':v['routes'],'gate':v['gate'],'centering':v.get('centering','eligible_route')} for k,v in CANDIDATES.items()}},sort_keys=True).encode()).hexdigest()
print('M10.1 run fingerprint:',M101_RUN_SIGNATURE[:16])
''')

md('''
## 17 · Eligible route-centred residual correction

For each route, the training-fold median and MAD are estimated only among patients who
pass the candidate's reliability gate.  Validation/test patients receive a correction
only if both route and gate are eligible.  This prevents ineligible patients from changing
the correction scale and preserves M08.1 for everyone else.
''')

code(r'''
def fit_candidate(name,tr,va):
    raw=fit_custom_cox(CANDIDATES[name]['columns'],tr,va,alpha=.10,l1_ratio=.10)
    return calibrate101(raw)

def eligible_correction(anchor_tr,anchor_other,candidate_tr,candidate_other,frame_tr,frame_other,routes_tr,routes_other,spec):
    routes_tr=np.asarray(routes_tr); routes_other=np.asarray(routes_other)
    gate_tr=gate_mask(frame_tr,spec['gate']); gate_other=gate_mask(frame_other,spec['gate'])
    eligible_tr=np.isin(routes_tr,spec['routes'])&gate_tr; eligible_other=np.isin(routes_other,spec['routes'])&gate_other
    delta_tr=np.asarray(candidate_tr)-np.asarray(anchor_tr); medians={}; centered=np.full(len(delta_tr),np.nan)
    center_routes=np.unique(routes_tr) if spec.get('centering')=='m10_global' else spec['routes']
    for route in center_routes:
        mask=(routes_tr==route) if spec.get('centering')=='m10_global' else ((routes_tr==route)&eligible_tr)
        medians[route]=float(np.nanmedian(delta_tr[mask])) if mask.any() else 0.; centered[mask]=delta_tr[mask]-medians[route]
    valid=centered[np.isfinite(centered)]; scale=1.4826*np.nanmedian(np.abs(valid-np.nanmedian(valid))) if len(valid) else np.nan
    if not np.isfinite(scale) or scale<1e-4:scale=(np.nanstd(valid) if len(valid) else 0.)+1e-4
    delta=np.asarray(candidate_other)-np.asarray(anchor_other); correction=np.zeros(len(delta))
    for route in spec['routes']:
        mask=(routes_other==route)&eligible_other; correction[mask]=np.clip((delta[mask]-medians.get(route,0.))/scale,-2.5,2.5)
    out=np.asarray(anchor_other,float)+SIGNAL_WEIGHT*correction
    return out,{'scale':float(scale),'eligible_train':int(eligible_tr.sum()),'eligible_other':int(eligible_other.sum()),'route_medians':medians}

def summary101(payload):
    rep=payload['repeats']; fold=payload['folds']; out=rep.groupby('candidate').pooled_c.agg(['mean','std','min','max']); out['std']=out['std'].fillna(0)
    out['mean_fold']=fold.groupby('candidate').c_index.mean(); out['worst_fold']=fold.groupby('candidate').c_index.min()
    out['stability_score']=out['mean']-.5*out['std']+.1*(out['worst_fold']-out['mean'])
    return out.sort_values('stability_score',ascending=False)
''')

md('''
## 18 · Resumable attribution/route phase engine

Every fold fits anchor components once and all requested Cox corrections thereafter.  The
engine stores fold, pooled-seed, feature-stability, correction-scale and independently
ranked test evidence.  Trial rows are reset to M06 before ranking.
''')

code(r'''
def run101(phase,names):
    names=list(names); seeds=M101_PHASE_SEEDS[phase]; all_names=['M06_control','M081_anchor']+names
    metadata={'signature':M101_RUN_SIGNATURE,'phase':phase,'names':names,'seeds':list(seeds)}
    token=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()[:12]; checkpoint=CACHE_DIR/f'm101_{phase}_{token}.joblib'
    if RESUME and checkpoint.is_file() and not FORCE_MODELS:
        payload=joblib.load(checkpoint)
        if payload.get('metadata')==metadata:print('Loaded',checkpoint.name); return payload
    oof={n:{s:np.full(len(train),np.nan) for s in seeds} for n in all_names}; tests={n:[] for n in all_names}
    folds=[]; importance=[]; corrections=[]; start=time.time(); routes=availability_train.route.to_numpy(); test_routes=availability_test.route.to_numpy()
    for seed in seeds:
        for fold in range(1,N_FOLDS+1):
            tr,va=M101_FOLDS[phase,seed,fold]; components=fit_m081_components(tr,va,seed*100+fold)
            anchor_tr=m081_risk(components,'tr',routes[tr]); anchor_va=m081_risk(components,'va',routes[va]); anchor_te=m081_risk(components,'te',test_routes)
            m06_va=components['m06']['va']; m06_te=components['m06']['te']
            oof['M06_control'][seed][va]=m06_va; tests['M06_control'].append(rank_study(m06_te,test_study))
            oof['M081_anchor'][seed][va]=anchor_va; tests['M081_anchor'].append(rank_study(anchor_te,test_study))
            scores={'M06_control':harrell_c(duration.iloc[va],event.iloc[va],m06_va),'M081_anchor':harrell_c(duration.iloc[va],event.iloc[va],anchor_va)}
            for name in names:
                candidate=fit_candidate(name,tr,va); spec=CANDIDATES[name]
                pred,info=eligible_correction(anchor_tr,anchor_va,candidate['tr'],candidate['va'],X_train.iloc[tr],X_train.iloc[va],routes[tr],routes[va],spec)
                pred_te,_=eligible_correction(anchor_tr,anchor_te,candidate['tr'],candidate['te'],X_train.iloc[tr],X_test,routes[tr],test_routes,spec)
                pred_te=np.asarray(pred_te); pred_te[test_study.to_numpy()==1]=m06_te[test_study.to_numpy()==1]
                oof[name][seed][va]=pred; tests[name].append(rank_study(pred_te,test_study)); scores[name]=harrell_c(duration.iloc[va],event.iloc[va],pred)
                corrections.append({'phase':phase,'seed':seed,'fold':fold,'candidate':name,'scale':info['scale'],'eligible_train':info['eligible_train'],'eligible_valid':info['eligible_other'],**{f'median_{k}':v for k,v in info['route_medians'].items()}})
                for feature,value in candidate['importance'].items():importance.append({'phase':phase,'seed':seed,'fold':fold,'candidate':name,'feature':feature,'importance':float(value)})
            for name,score in scores.items():folds.append({'phase':phase,'candidate':name,'seed':seed,'fold':fold,'c_index':score,'events':int(event.iloc[va].sum())})
            print(phase,seed,fold,{k:round(v,4) for k,v in scores.items()})
    repeats=[{'phase':phase,'candidate':name,'seed':seed,'pooled_c':harrell_c(duration,event,oof[name][seed])} for name in all_names for seed in seeds]
    payload={'metadata':metadata,'oof':oof,'tests':tests,'folds':pd.DataFrame(folds),'repeats':pd.DataFrame(repeats),'importance':pd.DataFrame(importance),'corrections':pd.DataFrame(corrections),'elapsed_minutes':(time.time()-start)/60}
    joblib.dump(payload,checkpoint,compress=3); return payload

def subset101(payload,names):
    names=list(dict.fromkeys(names)); return {**payload,'oof':{k:v for k,v in payload['oof'].items() if k in names},'tests':{k:v for k,v in payload['tests'].items() if k in names},
      'folds':payload['folds'].loc[payload['folds'].candidate.isin(names)].copy(),'repeats':payload['repeats'].loc[payload['repeats'].candidate.isin(names)].copy()}
''')

md('''
## 19 · Development attribution and route screening

Development is allowed to choose at most four challengers.  The frozen exact M10 control
is mandatory in selection even if it ranks lower.  Results are reported as paired deltas
against M08.1 so monitoring-only performance cannot hide behind absolute fold difficulty.
''')

code(r'''
development=run101('development',CANDIDATES)
development_summary=summary101(development); display(development_summary.round(4))
wide=development['folds'].pivot_table(index=['seed','fold'],columns='candidate',values='c_index')
development_gate=[]
for name in CANDIDATES:
    delta=wide[name]-wide.M081_anchor; seed_delta=delta.groupby(level=0).mean()
    development_gate.append({'candidate':name,'hypothesis':CANDIDATES[name]['hypothesis'],'mean_delta':delta.mean(),'win_rate':delta.gt(0).mean(),'worst_delta':delta.min(),'positive_seeds':int(seed_delta.gt(0).sum())})
development_gate=pd.DataFrame(development_gate).sort_values(['mean_delta','win_rate'],ascending=False); display(development_gate.round(4))
ranked=[n for n in development_summary.index if n in CANDIDATES]
ADVANCED=ranked[:4]; SELECTION_NAMES=list(dict.fromkeys(['M06_control','M081_anchor','FROZEN_M10']+ADVANCED)); SELECTION_SPECS=[n for n in SELECTION_NAMES if n in CANDIDATES]
print('Advanced:',SELECTION_SPECS)
''')

md('''
## 20 · Selection and frozen primary

Selection compares only development-frozen specifications.  No ensemble is added: M10
showed that the landmark ensemble diluted the better change correction.  One primary and
one runner are frozen for locked confirmation.
''')

code(r'''
selection_all=run101('selection',SELECTION_SPECS); selection=subset101(selection_all,SELECTION_NAMES)
selection_summary=summary101(selection); display(selection_summary.round(4))
challengers=[n for n in selection_summary.index if n not in {'M06_control','M081_anchor'}]
SELECTED_PRIMARY=challengers[0]; SELECTED_RUNNER=challengers[1] if len(challengers)>1 else challengers[0]
LOCKED_NAMES=['M06_control','M081_anchor',SELECTED_PRIMARY,SELECTED_RUNNER]
print('Frozen primary:',SELECTED_PRIMARY,'| runner:',SELECTED_RUNNER)
''')

md('''
## 21 · Locked confirmation, route slices and pair credits

Locked seeds are opened once.  Promotion requires effect size, fold/seed consistency,
bootstrap support, positive total pair gain and no deterioration in any route actually
modified by the candidate.  An unchanged route is allowed a zero delta.
''')

code(r'''
LOCKED_SPECS=list(dict.fromkeys([SELECTED_PRIMARY,SELECTED_RUNNER])); locked_all=run101('locked',LOCKED_SPECS); locked=subset101(locked_all,LOCKED_NAMES)
locked_summary=summary101(locked); display(locked_summary.round(4))
def averaged_oof(payload,name,seeds):return np.mean(np.vstack([payload['oof'][name][s] for s in seeds]),axis=0)
anchor_oof=averaged_oof(locked,'M081_anchor',LOCKED_SEEDS); primary_oof=averaged_oof(locked,SELECTED_PRIMARY,LOCKED_SEEDS)

def slice_result(label,mask):
    mask=np.asarray(mask,bool); return {'slice':label,'n':int(mask.sum()),'events':int(event[mask].sum()),'anchor_c':harrell_c(duration[mask],event[mask],anchor_oof[mask]),'primary_c':harrell_c(duration[mask],event[mask],primary_oof[mask])}
slices=[slice_result('all',np.ones(len(train),bool))]
for route in ['complete','missing_ecog','no_prior','sparse']:slices.append(slice_result('route_'+route,availability_train.route.eq(route)))
primary_gate=gate_mask(X_train,CANDIDATES[SELECTED_PRIMARY]['gate'])&availability_train.route.isin(CANDIDATES[SELECTED_PRIMARY]['routes']).to_numpy()
slices += [slice_result('primary_eligible',primary_gate),slice_result('primary_ineligible',~primary_gate)]
slice_results=pd.DataFrame(slices); slice_results['delta']=slice_results.primary_c-slice_results.anchor_c; display(slice_results.round(4))

pairs,_,_=permissible_pairs(duration,event,min(500000,max(PAIR_CAP,500000)),10101)
def pair_credit(risk):
    d=np.asarray(risk)[pairs[:,0]]-np.asarray(risk)[pairs[:,1]]; return np.where(d>0,1.,np.where(d==0,.5,0.))
base_credit=pair_credit(anchor_oof); new_credit=pair_credit(primary_oof); routes=availability_train.route.to_numpy()
pair_frame=pd.DataFrame({'earlier_route':routes[pairs[:,0]],'later_route':routes[pairs[:,1]],'fixed':new_credit>base_credit,'broken':new_credit<base_credit})
route_pair_matrix=pair_frame.groupby(['earlier_route','later_route']).agg(pairs=('fixed','size'),fixed=('fixed','sum'),broken=('broken','sum')).reset_index(); route_pair_matrix['net_gain']=route_pair_matrix.fixed-route_pair_matrix.broken
PAIR_NET=int(route_pair_matrix.net_gain.sum()); display(route_pair_matrix.pivot(index='earlier_route',columns='later_route',values='net_gain').fillna(0).astype(int)); print('Total net pair gain:',PAIR_NET)

fw=locked['folds'].pivot_table(index=['seed','fold'],columns='candidate',values='c_index'); fd=fw[SELECTED_PRIMARY]-fw.M081_anchor
rw=locked['repeats'].pivot(index='seed',columns='candidate',values='pooled_c'); sd=rw[SELECTED_PRIMARY]-rw.M081_anchor; required=max(1,math.ceil(.8*len(sd)))
promotion={'candidate':SELECTED_PRIMARY,'mean_fold_delta':float(fd.mean()),'fold_win_rate':float(fd.gt(0).mean()),'worst_fold_delta':float(fd.min()),
 'positive_seeds':int(sd.gt(0).sum()),'required_positive_seeds':required,'worst_seed_delta':float(sd.min()),'mean_seed_delta':float(sd.mean()),'pair_net_gain':PAIR_NET}
rng=np.random.default_rng(10101); deltas=[]
for _ in range(BOOTSTRAPS):
    idx=rng.integers(0,len(train),len(train)); deltas.append(harrell_c(duration.iloc[idx],event.iloc[idx],primary_oof[idx])-harrell_c(duration.iloc[idx],event.iloc[idx],anchor_oof[idx]))
deltas=np.asarray(deltas,float); bootstrap_report={'mean_delta':float(np.nanmean(deltas)),'ci_low':float(np.nanquantile(deltas,.025)),'ci_high':float(np.nanquantile(deltas,.975)),'probability_positive':float(np.nanmean(deltas>0))}
modified=CANDIDATES[SELECTED_PRIMARY]['routes']; route_ok=all(float(slice_results.loc[slice_results['slice'].eq('route_'+r),'delta'].iloc[0])>=-1e-9 for r in modified)
promotion['structural_pass']=bool(promotion['mean_fold_delta']>=.0015 and promotion['fold_win_rate']>=.60 and promotion['positive_seeds']>=required and promotion['worst_seed_delta']>=-.003 and PAIR_NET>0 and route_ok)
PROMOTE_REGISTRY=bool(promotion['structural_pass'] and bootstrap_report['mean_delta']>0 and bootstrap_report['probability_positive']>=.80)
display(pd.DataFrame([promotion])); display(pd.DataFrame([bootstrap_report])); print('PROMOTE M10.1 registry:',PROMOTE_REGISTRY)
''')

md('''
## 22 · Selected-feature attribution and correction efficiency

Only Cox coefficients are summarized, so sign has a consistent meaning.  Coverage and
feature family are joined to stability.  Correction efficiency reports how much rank
movement was needed for each net pair gained and whether the signal acts mainly through
visit eligibility.
''')

code(r'''
importance=pd.concat([development['importance'],selection_all['importance'],locked_all['importance']],ignore_index=True)
importance['abs_importance']=importance.importance.abs(); importance['nonzero']=importance.abs_importance.gt(1e-8)
feature_stability=(importance.loc[importance.candidate.eq(SELECTED_PRIMARY)].groupby('feature').agg(
 mean_coefficient=('importance','mean'),coefficient_sd=('importance','std'),mean_abs_coefficient=('abs_importance','mean'),
 selection_frequency=('nonzero','mean'),sign_consistency=('importance',lambda s:max((s>0).mean(),(s<0).mean()))).reset_index())
coverage_map={c:100*X_train[c].notna().mean() for c in X_train}; feature_stability['coverage_%']=feature_stability.feature.map(coverage_map)
feature_stability['family']=feature_stability.feature.map(feature_family).fillna('derived_or_baseline')
feature_stability=feature_stability.sort_values('mean_abs_coefficient',ascending=False); display(feature_stability.head(40).round(4))

patient_residual=pd.DataFrame({'USUBJID':train.index,'event':event.to_numpy(),'duration':duration.to_numpy(),'route':availability_train.route.to_numpy(),
 'eligible':primary_gate,'anchor_risk':anchor_oof,'primary_risk':primary_oof,'correction':primary_oof-anchor_oof}).set_index('USUBJID')
patient_residual['abs_correction']=patient_residual.correction.abs()
correction_efficiency=patient_residual.groupby(['route','eligible']).agg(n=('event','size'),events=('event','sum'),mean_correction=('correction','mean'),mean_abs_correction=('abs_correction','mean')).reset_index()
display(correction_efficiency.round(4))
''')

md('''
## 23 · Experimental invariant trial head and stress audit

No trial outcomes exist locally, so this head can never be auto-promoted.  A compact
baseline/ECOG/weight Cox model is evaluated normally and after masking all early signal
columns in validation.  Its fold test ranks are blended 25% with M06 only in the explicitly
experimental trial submission.  Registry predictions are never changed by this cell.
''')

code(r'''
def fit_trial_head(tr,va):
    cols=safe_columns(X_train,TRIAL_INVARIANT_COLS,tr); state,ztr=fit_design(X_train.iloc[tr],cols); zva=apply_design(state,X_train.iloc[va]); zte=apply_design(state,X_test)
    y=Surv.from_arrays(event.iloc[tr].astype(bool),duration.iloc[tr].to_numpy(float)); model=CoxnetSurvivalAnalysis(l1_ratio=.10,alphas=[.10],max_iter=100000,tol=1e-7).fit(ztr,y)
    stressed=X_train.iloc[va][cols].copy(); signal_cols=[c for c in cols if c not in BASE_SAFE]
    stressed.loc[:,signal_cols]=np.nan; zstress=apply_design(state,stressed)
    return model.predict(ztr),model.predict(zva),model.predict(zstress),model.predict(zte)

trial_rows=[]; trial_tests=[]
for seed in LOCKED_SEEDS:
    for fold in range(1,N_FOLDS+1):
        tr,va=M101_FOLDS['locked',seed,fold]; a,b,s,q=fit_trial_head(tr,va); b=training_percentile(a,b); s=training_percentile(a,s); q=training_percentile(a,q)
        trial_rows.append({'seed':seed,'fold':fold,'normal_c':harrell_c(duration.iloc[va],event.iloc[va],b),'masked_signal_c':harrell_c(duration.iloc[va],event.iloc[va],s)})
        trial_tests.append(rank_study(q,test_study))
trial_stress=pd.DataFrame(trial_rows); display(trial_stress.agg(['mean','std','min','max']).round(4))
''')

md('''
## 24 · Controlled submissions and fallback

`A` is M06, `B` is M08.1, `C` is the frozen M10.1 registry challenger with M06 trial,
and `D` adds the experimental 25% invariant trial blend.  `submission.csv` uses `C` only
after every registry promotion gate passes; it never auto-promotes the unlabeled trial head.
''')

code(r'''
def mean_test(payload,name):return np.mean(np.vstack(payload['tests'][name]),axis=0)
def make_submission(pred,path):
    pred=np.asarray(pred,float); assert len(pred)==len(test) and np.isfinite(pred).all()
    frame=pd.DataFrame({'USUBJID':test.index.astype(str),'prediction':rank_study(pred,test_study)}); assert frame.USUBJID.is_unique and set(frame.USUBJID)==set(test.index.astype(str)); frame.to_csv(path,index=False); return frame

m06_test=mean_test(locked,'M06_control'); m081_test=mean_test(locked,'M081_anchor'); challenger_test=mean_test(locked,SELECTED_PRIMARY)
registry=test_study.to_numpy()==2; trial=~registry; challenger_test[trial]=m06_test[trial]
invariant_test=np.mean(np.vstack(trial_tests),axis=0); experimental=challenger_test.copy(); experimental[trial]=.75*m06_test[trial]+.25*invariant_test[trial]
final_test=challenger_test if PROMOTE_REGISTRY else m081_test; final_test[trial]=m06_test[trial]
paths={'A_M06':OUTPUT_DIR/'submission_m101_A_m06.csv','B_M081':OUTPUT_DIR/'submission_m101_B_m081.csv','C_registry':OUTPUT_DIR/'submission_m101_C_registry.csv',
 'D_trial_experimental':OUTPUT_DIR/'submission_m101_D_trial_experimental.csv','primary':OUTPUT_DIR/'submission.csv'}
submissions={'A':make_submission(m06_test,paths['A_M06']),'B':make_submission(m081_test,paths['B_M081']),'C':make_submission(challenger_test,paths['C_registry']),
 'D':make_submission(experimental,paths['D_trial_experimental']),'primary':make_submission(final_test,paths['primary'])}
submission_audit=pd.concat([f.assign(submission=k,studytype=test_study.reindex(f.USUBJID).to_numpy()) for k,f in submissions.items()]); display(submission_audit.groupby(['submission','studytype']).prediction.agg(['size','nunique']))
print('Primary:','C_M101_registry' if PROMOTE_REGISTRY else 'B_M081_registry')
if PLACEHOLDER:print('PLACEHOLDER TEST: schema validation only; rerun on hidden test before submission.')
''')

md('''
## 25 · Evidence bundle and next decision

The bundle separates attribution, eligibility, route extension and trial stress evidence.
If the gate fails, M08.1 remains primary without manual judgment.  Do not lower thresholds
or select another candidate after reading locked outputs.
''')

code(r'''
tables={'m101_candidate_ledger.csv':candidate_ledger,'m101_gate_audit.csv':gate_audit,'m101_fold_balance.csv':m101_fold_balance,
 'm101_development_folds.csv':development['folds'],'m101_development_repeats.csv':development['repeats'],'m101_development_gate.csv':development_gate,
 'm101_selection_folds.csv':selection['folds'],'m101_selection_repeats.csv':selection['repeats'],'m101_locked_folds.csv':locked['folds'],'m101_locked_repeats.csv':locked['repeats'],
 'm101_slice_results.csv':slice_results,'m101_pair_gain_matrix.csv':route_pair_matrix,'m101_feature_stability.csv':feature_stability,
 'm101_patient_residuals.csv':patient_residual.reset_index(),'m101_correction_efficiency.csv':correction_efficiency,
 'm101_trial_stress.csv':trial_stress,'m101_bootstrap_deltas.csv':pd.DataFrame({'delta':deltas}),'m101_submission_audit.csv':submission_audit}
for name,frame in tables.items():frame.to_csv(OUTPUT_DIR/name,index=False)
manifest={'version':M101_VERSION,'run_signature':M101_RUN_SIGNATURE,'data_signature':DATA_SIGNATURE,'mode':'SMOKE' if SMOKE else ('FAST' if FAST else 'FULL'),
 'placeholder_test':bool(PLACEHOLDER),'seeds':{k:list(v) for k,v in M101_PHASE_SEEDS.items()},'signal_weight':SIGNAL_WEIGHT,'advanced':SELECTION_SPECS,
 'selected_primary':SELECTED_PRIMARY,'selected_runner':SELECTED_RUNNER,'promotion':promotion,'bootstrap':bootstrap_report,'promote_registry':PROMOTE_REGISTRY,
 'promote_trial':False,'primary_submission':'C_M101_registry' if PROMOTE_REGISTRY else 'B_M081_registry','paths':{k:str(v) for k,v in paths.items()}}
(OUTPUT_DIR/'M101_MANIFEST.json').write_text(json.dumps(manifest,indent=2,default=lambda x:float(x) if isinstance(x,np.floating) else int(x) if isinstance(x,np.integer) else str(x)))
print(json.dumps({'primary':SELECTED_PRIMARY,'promotion':promotion,'bootstrap':bootstrap_report,'primary_submission':manifest['primary_submission']},indent=2)); print('Saved M10.1 evidence bundle to',OUTPUT_DIR)
''')

md('''
## 26 · Reading M10.1 honestly

1. `FROZEN_M10` must reproduce a small effect before new variants are trusted.
2. A monitoring-only win is a transport warning, not proof of disease dynamics.
3. A gate is useful only if eligible-patient gain rises without cross-route pair damage.
4. The no-prior route must improve independently; its size cannot compensate for a negative route delta.
5. Submission D is experimental because registry labels cannot validate trial ranking.
6. A failed locked gate ends this branch; it does not authorize another search on the same seeds.
''')

notebook={"cells":cells,"metadata":source_nb.get("metadata",{}),"nbformat":4,"nbformat_minor":5}
for cell in notebook["cells"]:
    if cell["cell_type"]=="code":cell["execution_count"]=None; cell["outputs"]=[]
payload=json.dumps(notebook,ensure_ascii=False,indent=1)
for target in [ROOT/'notebooks'/'NOVARTIS_M101_SIGNAL_ATTRIBUTION_ROUTE_MASTER.ipynb',ROOT/'Novartis M10.1.ipynb']:
    target.write_text(payload); print('Wrote',target)

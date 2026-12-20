"""Generate M09 neural residual survival master notebook.

M09 reuses the audited M06/M08.1 feature and survival factories and tests four
small neural challengers.  Neural predictions may adjust only complete registry
patients and can never replace the conservative trial head automatically.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).parent
BASE = ROOT / "notebooks" / "NOVARTIS_M081_DOMAIN_AWARE_RESIDUAL_SURVIVAL_MASTER.ipynb"
if not BASE.is_file():
    raise FileNotFoundError("Build M08.1 before M09.")

source_nb = json.loads(BASE.read_text())
# Keep the complete audited data/feature layer and fold-local classical models.
# M08.1 model selection and all later outputs are replaced by M09.
cells = copy.deepcopy(source_nb["cells"][:31])


def join_source(value):
    return "".join(value) if isinstance(value, list) else (value or "")


def set_source(cell, value):
    cell["source"] = dedent(value).strip("\n").splitlines(keepends=True)


for i, cell in enumerate(cells, 1):
    cell["id"] = f"m09-{i:03d}"
    text = join_source(cell.get("source"))
    text = text.replace("Novartis M08.1 — Domain-aware residual survival master", "Novartis M09 — Neural residual survival master")
    text = text.replace("NOVARTIS_M081_", "NOVARTIS_M09_")
    text = text.replace("m081_cache", "m09_cache")
    text = text.replace("M081_VERSION='1.0.0'", "M09_SHARED_VERSION='1.0.0'")
    text = text.replace("M081_VERSION", "M09_SHARED_VERSION")
    text = text.replace(
        "DEV_SEEDS=(107,) if SMOKE else ((107,509) if FAST else (107,509,907))\n"
        "SELECT_SEEDS=(811,) if SMOKE else ((811,1601) if FAST else (811,1601,4093))\n"
        "LOCKED_SEEDS=(2027,) if SMOKE else ((2027,3253) if FAST else (2027,3253,7919,10009,12011))",
        "DEV_SEEDS=(1301,) if SMOKE else ((1301,3701) if FAST else (1301,3701,6047))\n"
        "SELECT_SEEDS=(8209,) if SMOKE else ((8209,11003) if FAST else (8209,11003,13007))\n"
        "LOCKED_SEEDS=(14029,) if SMOKE else ((14029,16061) if FAST else (14029,16061,19001,23003,27011))",
    )
    text = text.replace("print('Development:',DEV_SEEDS,'| selection:',SELECT_SEEDS,'| locked:',LOCKED_SEEDS,'| folds:',N_FOLDS)",
                        "print('M09 development:',DEV_SEEDS,'| selection:',SELECT_SEEDS,'| locked:',LOCKED_SEEDS,'| folds:',N_FOLDS)")
    text = text.replace("compact_features_", "m09_compact_features_")
    set_source(cell, text)

set_source(cells[0], r'''
# Novartis M09 — Neural residual survival master

M09 asks one narrow question:

> Can a small regularized neural representation fix additional permissible-pair errors
> among information-complete registry patients without damaging M08.1 transport safety?

The notebook does **not** assume deep learning is superior.  It reproduces the M08.1
E5 anchor inside every fold, tests compact neural challengers on new seeds, limits neural
corrections to complete registry patients, and retains M06 for trial patients.

**Neural candidates**

1. `N0_DeepSurv`: two-layer static Cox MLP.
2. `N1_RankDeepSurv`: Cox MLP plus permissible-pair logistic loss.
3. `N2_TemporalCox`: static encoder plus masked visit-token GRU and attention pooling.
4. `N3_DenoisingCox`: supervised denoising bottleneck with Cox loss.

All preprocessing, early stopping, sequence scaling and model fitting occur inside the
outer fold.  Development chooses architectures and fixed blend weights; selection freezes
one primary; locked seeds only confirm or reject it.  Higher risk means shorter PFS.
''')

# Add torch to the setup note and imports to the main runtime cell.
set_source(cells[2], r'''
# Kaggle and Colab normally include PyTorch. Run this only when imports fail,
# then restart the kernel before continuing.
# %pip install -q --upgrade "scikit-learn>=1.9,<1.10" "scikit-survival>=0.28,<0.29"
# %pip install -q "catboost>=1.2" "xgboost>=2.0" "lifelines>=0.30" "seaborn>=0.13" "torch>=2.2"
''')


def md(value):
    cells.append({"cell_type": "markdown", "id": f"m09-{len(cells)+1:03d}", "metadata": {},
                  "source": dedent(value).strip("\n").splitlines(keepends=True)})


def code(value):
    cells.append({"cell_type": "code", "id": f"m09-{len(cells)+1:03d}", "execution_count": None,
                  "metadata": {}, "outputs": [],
                  "source": dedent(value).strip("\n").splitlines(keepends=True)})


md('''
## 11 · Neural runtime and determinism

GPU is optional because the cohort is small.  Every outer fold averages several fixed
initializations.  Inner early stopping determines epoch count; the chosen epoch count is
then refitted on the complete outer-training fold.
''')
code(r'''
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NN_INITS=1 if SMOKE else (2 if FAST else 3)
NN_MAX_EPOCHS=35 if SMOKE else (160 if FAST else 300)
NN_PATIENCE=8 if SMOKE else (25 if FAST else 40)
NN_CHECK_EVERY=2 if SMOKE else 5
PAIR_SAMPLE_CAP=3000 if SMOKE else (30000 if FAST else 80000)
MAX_VISITS=12 if SMOKE else 24
NN_BLEND_WEIGHTS=[.10] if SMOKE else [.05,.10,.15,.20]
M09_VERSION='1.0.0'
torch.set_num_threads(2)
print('Torch',torch.__version__,'| device',DEVICE,'| initializations',NN_INITS,'| max epochs',NN_MAX_EPOCHS)

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    try: torch.use_deterministic_algorithms(True,warn_only=True)
    except Exception: pass
''')

md('''
## 12 · Raw longitudinal visit tokens

The temporal model uses only ECOG, VS, QS1 and QS2 records through Day 99.  Prior therapy
remains in the static engineered view because its events may span years and are not a
regular Day-99 monitoring sequence.  Every token contains visit day, table identity,
available measurements and explicit masks.
''')
code(r'''
TOKEN_COLUMNS=['ECOG','HRTRATE','DIABP','SYSBP','WEIGHT','SCORE1','SCORE2','SCORE3','SCORE4','SCORE5']
TOKEN_TABLES={'ECOG':('ECOGDAY',['ECOG']),'VS':('VSTESTDAY',['HRTRATE','DIABP','SYSBP','WEIGHT']),
              'QS1':('QSDAY',['SCORE1','SCORE2','SCORE3']),'QS2':('QSDAY',['SCORE4','SCORE5'])}
TOKEN_TYPE={name:i for i,name in enumerate(TOKEN_TABLES)}

def build_visit_tokens(tables,index,max_visits=MAX_VISITS):
    rows={uid:[] for uid in index}
    for table,(day_col,value_cols) in TOKEN_TABLES.items():
        frame=tables[table].copy(); frame[day_col]=num(frame[day_col])
        for col in value_cols: frame[col]=num(frame[col])
        # One token per table/day; robust median for duplicate same-day measurements.
        daily=frame.groupby(['USUBJID',day_col],as_index=False)[value_cols].median().dropna(subset=[day_col])
        for rec in daily.itertuples(index=False):
            uid=getattr(rec,'USUBJID'); values=np.full(len(TOKEN_COLUMNS),np.nan,dtype=np.float32)
            for col in value_cols: values[TOKEN_COLUMNS.index(col)]=getattr(rec,col)
            rows.setdefault(uid,[]).append((float(getattr(rec,day_col)),TOKEN_TYPE[table],values))
    values=np.full((len(index),max_visits,len(TOKEN_COLUMNS)),np.nan,dtype=np.float32)
    days=np.zeros((len(index),max_visits),dtype=np.float32); types=np.zeros((len(index),max_visits),dtype=np.int64)
    lengths=np.ones(len(index),dtype=np.int64); truncated=np.zeros(len(index),dtype=np.int64)
    for i,uid in enumerate(index):
        seq=sorted(rows.get(uid,[]),key=lambda x:(x[0],x[1]))
        if len(seq)>max_visits:
            # Preserve early context and latest state rather than only the most recent visits.
            choose=np.unique(np.round(np.linspace(0,len(seq)-1,max_visits)).astype(int)); seq=[seq[j] for j in choose]
            truncated[i]=1
        if not seq: seq=[(0.,0,np.full(len(TOKEN_COLUMNS),np.nan,dtype=np.float32))]
        lengths[i]=len(seq)
        for j,(day,kind,v) in enumerate(seq): days[i,j]=np.tanh(day/365.25); types[i,j]=kind; values[i,j]=v
    return {'values':values,'days':days,'types':types,'lengths':lengths,'truncated':truncated}

visit_train=build_visit_tokens(train_tables,train.index); visit_test=build_visit_tokens(test_tables,test.index)
visit_audit=pd.DataFrame({'tokens':visit_train['lengths'],'truncated':visit_train['truncated']},index=train.index)
display(visit_audit.describe().round(2)); print('Patients truncated:',int(visit_audit.truncated.sum()))

def fit_token_scaler(tokens,rows):
    value=tokens['values'][rows]; mean=np.nanmean(value,axis=(0,1)); std=np.nanstd(value,axis=(0,1))
    mean=np.where(np.isfinite(mean),mean,0).astype(np.float32); std=np.where(np.isfinite(std)&(std>1e-6),std,1).astype(np.float32)
    return mean,std

def transform_tokens(tokens,mean,std,rows):
    raw=tokens['values'][rows]; mask=np.isfinite(raw).astype(np.float32); value=np.where(np.isfinite(raw),(raw-mean)/std,0).astype(np.float32)
    return {'values':value,'masks':mask,'days':tokens['days'][rows].astype(np.float32),
            'types':tokens['types'][rows].astype(np.int64),'lengths':tokens['lengths'][rows].astype(np.int64)}
''')

md('''
## 13 · Neural survival losses and networks

The Cox loss uses Breslow handling for tied event times.  PairLogit is sampled only from
officially permissible pairs.  The temporal model uses packed sequences and masked
attention pooling; padded tokens cannot receive attention.
''')
code(r'''
def torch_cox_loss(risk,time,event):
    order=torch.argsort(time,descending=True); r=risk[order].reshape(-1); t=time[order]; e=event[order]
    log_cumulative=torch.logcumsumexp(r,dim=0)
    _,counts=torch.unique_consecutive(t,return_counts=True); ends=torch.cumsum(counts,0)-1
    denominators=torch.repeat_interleave(log_cumulative[ends],counts)
    observed=e>0.5
    return -(r[observed]-denominators[observed]).mean()

def sample_pairs(time,event,cap,seed):
    pairs,_,_=permissible_pairs(np.asarray(time,float),np.asarray(event,bool),cap,seed)
    return torch.as_tensor(pairs,dtype=torch.long,device=DEVICE)

def pair_logistic_loss(risk,pairs):
    if pairs.numel()==0:return risk.sum()*0
    return F.softplus(-(risk[pairs[:,0]]-risk[pairs[:,1]])).mean()

class StaticCoxNet(nn.Module):
    def __init__(self,input_dim,bottleneck=False):
        super().__init__(); self.bottleneck=bottleneck
        if bottleneck:
            self.encoder=nn.Sequential(nn.Linear(input_dim,64),nn.GELU(),nn.Dropout(.20),nn.Linear(64,16),nn.GELU())
            self.risk=nn.Linear(16,1,bias=False); self.decoder=nn.Sequential(nn.Linear(16,64),nn.GELU(),nn.Linear(64,input_dim))
        else:
            self.encoder=nn.Sequential(nn.Linear(input_dim,64),nn.GELU(),nn.LayerNorm(64),nn.Dropout(.20),
                                       nn.Linear(64,32),nn.GELU(),nn.Dropout(.15))
            self.risk=nn.Linear(32,1,bias=False); self.decoder=None
    def forward(self,x,sequence=None):
        z=self.encoder(x); return self.risk(z).squeeze(-1), (self.decoder(z) if self.decoder is not None else None)

class TemporalCoxNet(nn.Module):
    def __init__(self,static_dim,n_values=len(TOKEN_COLUMNS),n_types=len(TOKEN_TABLES)):
        super().__init__(); self.type_embedding=nn.Embedding(n_types,4)
        token_dim=1+n_values+n_values+4
        self.token_projection=nn.Sequential(nn.Linear(token_dim,24),nn.GELU(),nn.LayerNorm(24))
        self.gru=nn.GRU(24,16,batch_first=True); self.attention=nn.Linear(16,1)
        self.static=nn.Sequential(nn.Linear(static_dim,64),nn.GELU(),nn.LayerNorm(64),nn.Dropout(.20),nn.Linear(64,32),nn.GELU())
        self.fusion=nn.Sequential(nn.Linear(48,32),nn.GELU(),nn.Dropout(.20),nn.Linear(32,1,bias=False))
    def forward(self,x,sequence):
        day=sequence['days'].unsqueeze(-1); typ=self.type_embedding(sequence['types'])
        token=torch.cat([day,sequence['values'],sequence['masks'],typ],dim=-1); token=self.token_projection(token)
        packed=pack_padded_sequence(token,sequence['lengths'].cpu(),batch_first=True,enforce_sorted=False)
        packed_out,_=self.gru(packed); out,_=pad_packed_sequence(packed_out,batch_first=True,total_length=token.shape[1])
        positions=torch.arange(token.shape[1],device=token.device)[None,:]; valid=positions<sequence['lengths'][:,None]
        logits=self.attention(out).squeeze(-1).masked_fill(~valid,-1e9); weight=torch.softmax(logits,dim=1)
        temporal=(out*weight.unsqueeze(-1)).sum(dim=1); static=self.static(x)
        return self.fusion(torch.cat([static,temporal],dim=1)).squeeze(-1),None

def tensor_sequence(sequence):
    return {k:torch.as_tensor(v,device=DEVICE) for k,v in sequence.items()}
''')

md('''
## 14 · Fold-local neural training

Inner validation controls epoch count only.  The final outer-fold model is reinitialized
and trained on every outer-training patient for that fixed number of epochs.  Denoising
reconstruction is deliberately weak so it cannot dominate survival ranking.
''')
code(r'''
NEURAL_CONFIGS={
 'N0_DeepSurv':{'kind':'static','pair_alpha':0.,'reconstruction':0.},
 'N1_RankDeepSurv':{'kind':'static','pair_alpha':.20,'reconstruction':0.},
 'N2_TemporalCox':{'kind':'temporal','pair_alpha':.20,'reconstruction':0.},
 'N3_DenoisingCox':{'kind':'denoising','pair_alpha':.10,'reconstruction':.05},
}

def make_network(kind,input_dim):
    return TemporalCoxNet(input_dim) if kind=='temporal' else StaticCoxNet(input_dim,bottleneck=kind=='denoising')

def train_epochs(model,x,time,event,sequence,pairs,epochs,config,seed):
    seed_everything(seed); model.to(DEVICE); optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-3)
    model.train()
    for _ in range(max(int(epochs),1)):
        optimizer.zero_grad(); noisy=x; keep=None
        if config['reconstruction']>0:
            keep=(torch.rand_like(x)>.15).float(); noisy=x*keep
        risk,reconstruction=model(noisy,sequence); loss=torch_cox_loss(risk,time,event)
        if config['pair_alpha']>0: loss=loss+config['pair_alpha']*pair_logistic_loss(risk,pairs)
        if config['reconstruction']>0:
            missing=1-keep; reconstruction_loss=((reconstruction-x).pow(2)*missing).sum()/missing.sum().clamp_min(1.)
            loss=loss+config['reconstruction']*reconstruction_loss
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.); optimizer.step()
    return model

@torch.no_grad()
def predict_network(model,x,sequence):
    model.eval(); return model(x,sequence)[0].detach().cpu().numpy()

def fit_one_neural(name,tr,va,seed):
    config=NEURAL_CONFIGS[name]; state,ztr=fit_design(X_train.iloc[tr],COMPLETE_COLS)
    zva=apply_design(state,X_train.iloc[va]); zte=apply_design(state,X_test)
    token_mean,token_std=fit_token_scaler(visit_train,tr)
    seq_tr=transform_tokens(visit_train,token_mean,token_std,tr); seq_va=transform_tokens(visit_train,token_mean,token_std,va); seq_te=transform_tokens(visit_test,token_mean,token_std,np.arange(len(test)))
    inner_strata=strata.iloc[tr]; inner=StratifiedKFold(5 if len(tr)>=500 else 3,shuffle=True,random_state=seed)
    inner_fit,inner_valid=next(inner.split(ztr,inner_strata))
    predictions={'tr':[],'va':[],'te':[]}; epoch_choices=[]
    for init in range(NN_INITS):
        init_seed=seed*10+init; seed_everything(init_seed)
        model=make_network(config['kind'],ztr.shape[1]).to(DEVICE)
        xi=torch.as_tensor(ztr[inner_fit],dtype=torch.float32,device=DEVICE); xv=torch.as_tensor(ztr[inner_valid],dtype=torch.float32,device=DEVICE)
        ti=torch.as_tensor(duration.iloc[tr].to_numpy(float)[inner_fit],dtype=torch.float32,device=DEVICE)
        ei=torch.as_tensor(event.iloc[tr].to_numpy(float)[inner_fit],dtype=torch.float32,device=DEVICE)
        si=tensor_sequence({k:v[inner_fit] for k,v in seq_tr.items()}) if config['kind']=='temporal' else None
        sv=tensor_sequence({k:v[inner_valid] for k,v in seq_tr.items()}) if config['kind']=='temporal' else None
        pair=sample_pairs(ti.cpu().numpy(),ei.cpu().numpy(),PAIR_SAMPLE_CAP,init_seed)
        optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-3)
        best_epoch=1; best_score=-np.inf; bad=0
        for epoch in range(1,NN_MAX_EPOCHS+1):
            model.train(); optimizer.zero_grad(); noisy=xi; keep=None
            if config['reconstruction']>0: keep=(torch.rand_like(xi)>.15).float(); noisy=xi*keep
            risk,reconstruction=model(noisy,si); loss=torch_cox_loss(risk,ti,ei)
            if config['pair_alpha']>0: loss=loss+config['pair_alpha']*pair_logistic_loss(risk,pair)
            if config['reconstruction']>0:
                missing=1-keep; reconstruction_loss=((reconstruction-xi).pow(2)*missing).sum()/missing.sum().clamp_min(1.)
                loss=loss+config['reconstruction']*reconstruction_loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.); optimizer.step()
            if epoch%NN_CHECK_EVERY==0 or epoch==NN_MAX_EPOCHS:
                rv=predict_network(model,xv,sv); score=harrell_c(duration.iloc[tr].to_numpy()[inner_valid],event.iloc[tr].to_numpy()[inner_valid],rv)
                if score>best_score+1e-4: best_score=score; best_epoch=epoch; bad=0
                else: bad+=NN_CHECK_EVERY
                if bad>=NN_PATIENCE: break
        epoch_choices.append(best_epoch)
        # Reinitialize; epoch choice is the only information carried out of inner validation.
        seed_everything(init_seed); final=make_network(config['kind'],ztr.shape[1]).to(DEVICE)
        xt=torch.as_tensor(ztr,dtype=torch.float32,device=DEVICE); tt=torch.as_tensor(duration.iloc[tr].to_numpy(float),dtype=torch.float32,device=DEVICE); et=torch.as_tensor(event.iloc[tr].to_numpy(float),dtype=torch.float32,device=DEVICE)
        st=tensor_sequence(seq_tr) if config['kind']=='temporal' else None
        full_pairs=sample_pairs(tt.cpu().numpy(),et.cpu().numpy(),PAIR_SAMPLE_CAP,init_seed+1)
        train_epochs(final,xt,tt,et,st,full_pairs,best_epoch,config,init_seed)
        predictions['tr'].append(predict_network(final,xt,st))
        predictions['va'].append(predict_network(final,torch.as_tensor(zva,dtype=torch.float32,device=DEVICE),tensor_sequence(seq_va) if config['kind']=='temporal' else None))
        predictions['te'].append(predict_network(final,torch.as_tensor(zte,dtype=torch.float32,device=DEVICE),tensor_sequence(seq_te) if config['kind']=='temporal' else None))
        del model,final
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    return tuple(np.mean(np.vstack(predictions[k]),axis=0) for k in ['tr','va','te'])+({'epochs':epoch_choices},)
''')

md('''
## 15 · Exact M08.1 E5 anchor inside new folds

The reference is the selected M08.1 architecture: 50% M06, 20% compact Cox, 25% AFT
and 5% CatBoost for complete patients; conservative Cox residuals for missing-ECOG and
no-prior routes; M06 for sparse patients.  The trial prediction remains M06.
''')
code(r'''
def calibrate(raw):
    tr,va,te,info=raw
    return {'tr':training_percentile(tr,tr),'va':training_percentile(tr,va),'te':training_percentile(tr,te),'info':info}

def fit_m081_anchor_components(tr,va,seed):
    return {
      'm06':calibrate(fit_m06_cox(tr,va)),
      'complete_cox':calibrate(fit_custom_cox(COMPLETE_COLS,tr,va)),
      'complete_aft':calibrate(fit_custom_aft(COMPLETE_COLS,tr,va,seed)),
      'complete_cat':calibrate(fit_custom_cat(COMPLETE_COLS,tr,va,seed)),
      'missing_cox':calibrate(fit_custom_cox(MISSING_ECOG_COLS,tr,va)),
      'no_prior_core':calibrate(fit_custom_cox(NO_PRIOR_CORE_COLS,tr,va)),
    }

def m081_anchor(components,part,routes):
    base=components['m06'][part].copy(); final=base.copy(); routes=np.asarray(routes)
    complete=.50*base+.20*components['complete_cox'][part]+.25*components['complete_aft'][part]+.05*components['complete_cat'][part]
    missing=.80*base+.20*components['missing_cox'][part]; no_prior=.80*base+.20*components['no_prior_core'][part]
    final[routes=='complete']=complete[routes=='complete']; final[routes=='missing_ecog']=missing[routes=='missing_ecog']; final[routes=='no_prior']=no_prior[routes=='no_prior']
    return final

def complete_only_blend(anchor,neural,weight,routes):
    result=np.asarray(anchor,float).copy(); mask=np.asarray(routes)=='complete'
    result[mask]=(1-weight)*result[mask]+weight*np.asarray(neural,float)[mask]
    return result
''')

md('''
## 16 · New three-stage folds and fingerprinted neural checkpoints

All seeds are new relative to M08.1.  A checkpoint is reused only when the data,
features, neural configuration, seeds and candidate list match exactly.
''')
code(r'''
M09_PHASE_SEEDS={'development':DEV_SEEDS,'selection':SELECT_SEEDS,'locked':LOCKED_SEEDS}
M09_FOLDS={}; fold_balance=[]
for phase,seeds in M09_PHASE_SEEDS.items():
    for seed in seeds:
        splitter=StratifiedKFold(N_FOLDS,shuffle=True,random_state=seed)
        for fold,(tr,va) in enumerate(splitter.split(X_train,strata),1):
            M09_FOLDS[phase,seed,fold]=(tr,va)
            fold_balance.append({'phase':phase,'seed':seed,'fold':fold,'n':len(va),'events':int(event.iloc[va].sum()),
                                 **{route:int(availability_train.iloc[va].route.eq(route).sum()) for route in ['complete','missing_ecog','no_prior','sparse']}})
m09_fold_balance=pd.DataFrame(fold_balance); display(m09_fold_balance.groupby('phase').agg(folds=('fold','size'),events_min=('events','min'),events_max=('events','max'),complete_min=('complete','min')))
M09_RUN_SIGNATURE=hashlib.sha256(json.dumps({'version':M09_VERSION,'data':DATA_SIGNATURE,'shared':RUN_SIGNATURE,'folds':N_FOLDS,
    'seeds':{k:list(v) for k,v in M09_PHASE_SEEDS.items()},'nn':NEURAL_CONFIGS,'inits':NN_INITS,'epochs':NN_MAX_EPOCHS,
    'max_visits':MAX_VISITS,'blend_weights':NN_BLEND_WEIGHTS},sort_keys=True).encode()).hexdigest()
print('M09 run fingerprint:',M09_RUN_SIGNATURE[:16])
''')

md('''
## 17 · Component-once neural CV engine

The M08.1 anchor and neural architectures are fitted once per fold.  Every blend weight
is then evaluated without retraining.  Test predictions are retained separately by
study; neural corrections are never applied to trial patients in final assembly.
''')
code(r'''
def run_neural_phase(phase,architectures):
    architectures=list(architectures); seeds=M09_PHASE_SEEDS[phase]
    candidates=['M06_control','M081_anchor']+[f'{name}_w{int(100*w):02d}' for name in architectures for w in NN_BLEND_WEIGHTS]
    metadata={'signature':M09_RUN_SIGNATURE,'phase':phase,'architectures':architectures,'candidates':candidates,'seeds':list(seeds)}
    token=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()[:12]; checkpoint=CACHE_DIR/f'm09_{phase}_{token}.joblib'
    if RESUME and checkpoint.is_file() and not FORCE_MODELS:
        payload=joblib.load(checkpoint)
        if payload.get('metadata')==metadata: print('Loaded',checkpoint.name); return payload
    oof={name:{seed:np.full(len(train),np.nan) for seed in seeds} for name in candidates}; tests={name:[] for name in candidates}
    folds=[]; epochs=[]; correlations=[]; start=time.time()
    for seed in seeds:
        for fold in range(1,N_FOLDS+1):
            tr,va=M09_FOLDS[phase,seed,fold]; components=fit_m081_anchor_components(tr,va,seed*100+fold)
            routes_va=availability_train.iloc[va].route.to_numpy(); routes_te=availability_test.route.to_numpy()
            m06_va=components['m06']['va']; m06_te=components['m06']['te']
            oof['M06_control'][seed][va]=m06_va; tests['M06_control'].append(m06_te)
            base_va=m081_anchor(components,'va',routes_va); base_te=m081_anchor(components,'te',routes_te)
            oof['M081_anchor'][seed][va]=base_va; tests['M081_anchor'].append(base_te)
            fold_scores={'M06_control':harrell_c(duration.iloc[va],event.iloc[va],m06_va),'M081_anchor':harrell_c(duration.iloc[va],event.iloc[va],base_va)}
            for arch in architectures:
                ntr,nva,nte,info=fit_one_neural(arch,tr,va,seed*100+fold); nva=training_percentile(ntr,nva); nte=training_percentile(ntr,nte)
                epochs.append({'phase':phase,'seed':seed,'fold':fold,'architecture':arch,'epochs':info['epochs']})
                correlations.append({'phase':phase,'seed':seed,'fold':fold,'architecture':arch,'spearman':pd.Series(base_va).corr(pd.Series(nva),method='spearman'),
                                     'standalone_c':harrell_c(duration.iloc[va],event.iloc[va],nva)})
                for weight in NN_BLEND_WEIGHTS:
                    name=f'{arch}_w{int(100*weight):02d}'; pred=complete_only_blend(base_va,nva,weight,routes_va)
                    oof[name][seed][va]=pred; tests[name].append(complete_only_blend(base_te,nte,weight,routes_te)); fold_scores[name]=harrell_c(duration.iloc[va],event.iloc[va],pred)
            for name,score in fold_scores.items(): folds.append({'phase':phase,'candidate':name,'seed':seed,'fold':fold,'c_index':score,'events':int(event.iloc[va].sum())})
            print(phase,seed,fold,{k:round(v,4) for k,v in fold_scores.items()})
    repeats=[]
    for name in candidates:
        for seed in seeds: repeats.append({'phase':phase,'candidate':name,'seed':seed,'pooled_c':harrell_c(duration,event,oof[name][seed])})
    payload={'metadata':metadata,'oof':oof,'tests':tests,'folds':pd.DataFrame(folds),'repeats':pd.DataFrame(repeats),
             'epochs':pd.DataFrame(epochs),'correlations':pd.DataFrame(correlations),'elapsed_minutes':(time.time()-start)/60}
    joblib.dump(payload,checkpoint,compress=3); return payload

def neural_summary(payload):
    repeat=payload['repeats']; fold=payload['folds']; out=repeat.groupby('candidate').pooled_c.agg(['mean','std','min','max']); out['std']=out['std'].fillna(0)
    out['mean_fold']=fold.groupby('candidate').c_index.mean(); out['worst_fold']=fold.groupby('candidate').c_index.min()
    out['stability_score']=out['mean']-.5*out['std']+.1*(out['worst_fold']-out['mean'])
    return out.sort_values('stability_score',ascending=False)
''')

md('''
## 18 · Development: neural screening and stopping rule

All four small architectures run on development seeds.  For each architecture only its
best fixed blend weight may advance.  Standalone neural C-index and correlation measure
whether a model contributes useful diversity or merely noise.
''')
code(r'''
development=run_neural_phase('development',list(NEURAL_CONFIGS)); development_summary=neural_summary(development)
display(development_summary.round(4)); display(development['correlations'].groupby('architecture').agg(standalone_c=('standalone_c','mean'),spearman=('spearman','mean')).round(4))
best_by_arch=[]
for arch in NEURAL_CONFIGS:
    names=[x for x in development_summary.index if x.startswith(arch+'_w')]
    if names: best_by_arch.append(names[0])
advanced=development_summary.loc[best_by_arch].sort_values('stability_score',ascending=False).index[:3].tolist()
SELECTION_ARCHITECTURES=list(dict.fromkeys(name.rsplit('_w',1)[0] for name in advanced))
SELECTION_NAMES=['M06_control','M081_anchor']+advanced
print('Advanced fixed neural candidates:',advanced,'| architectures:',SELECTION_ARCHITECTURES)
''')

md('''
## 19 · Selection: freeze the neural residual

Selection reruns only advanced architectures.  Candidate weights remain those selected
on development; unselected weights are ignored.  The top candidate and runner-up are
frozen before locked confirmation.
''')
code(r'''
selection_all=run_neural_phase('selection',SELECTION_ARCHITECTURES)
selection_names=[name for name in SELECTION_NAMES if name in selection_all['oof']]
selection={**selection_all,'folds':selection_all['folds'].loc[selection_all['folds'].candidate.isin(selection_names)].copy(),
           'repeats':selection_all['repeats'].loc[selection_all['repeats'].candidate.isin(selection_names)].copy(),
           'oof':{k:v for k,v in selection_all['oof'].items() if k in selection_names},'tests':{k:v for k,v in selection_all['tests'].items() if k in selection_names}}
selection_summary=neural_summary(selection); display(selection_summary.round(4))
challengers=[x for x in selection_summary.index if x not in {'M06_control','M081_anchor'}]; SELECTED_PRIMARY=challengers[0]; SELECTED_RUNNER=challengers[1] if len(challengers)>1 else challengers[0]
LOCKED_NAMES=['M06_control','M081_anchor',SELECTED_PRIMARY]+([SELECTED_RUNNER] if SELECTED_RUNNER!=SELECTED_PRIMARY else [])
LOCKED_ARCHITECTURES=list(dict.fromkeys(name.rsplit('_w',1)[0] for name in LOCKED_NAMES if name not in {'M06_control','M081_anchor'}))
print('Frozen primary:',SELECTED_PRIMARY,'| runner-up:',SELECTED_RUNNER)
''')

md('''
## 20 · Locked neural confirmation

The primary is not changed after locked results are visible.  Promotion requires a
positive paired mean, fold wins, positive seed means, a bounded worst-seed loss and a
bootstrap probability above 0.80.
''')
code(r'''
locked_all=run_neural_phase('locked',LOCKED_ARCHITECTURES)
locked={**locked_all,'folds':locked_all['folds'].loc[locked_all['folds'].candidate.isin(LOCKED_NAMES)].copy(),
        'repeats':locked_all['repeats'].loc[locked_all['repeats'].candidate.isin(LOCKED_NAMES)].copy(),
        'oof':{k:v for k,v in locked_all['oof'].items() if k in LOCKED_NAMES},'tests':{k:v for k,v in locked_all['tests'].items() if k in LOCKED_NAMES}}
locked_summary=neural_summary(locked); display(locked_summary.round(4))

def averaged_oof(payload,name,seeds): return np.mean(np.vstack([payload['oof'][name][s] for s in seeds]),axis=0)
def neural_gate(payload,candidate,reference='M081_anchor'):
    fw=payload['folds'].pivot_table(index=['seed','fold'],columns='candidate',values='c_index'); fd=fw[candidate]-fw[reference]
    rw=payload['repeats'].pivot(index='seed',columns='candidate',values='pooled_c'); sd=rw[candidate]-rw[reference]; required=max(1,math.ceil(.8*len(sd)))
    result={'candidate':candidate,'mean_fold_delta':float(fd.mean()),'fold_win_rate':float(fd.gt(0).mean()),'worst_fold_delta':float(fd.min()),
            'positive_seeds':int(sd.gt(0).sum()),'required_positive_seeds':required,'worst_seed_delta':float(sd.min()),'mean_seed_delta':float(sd.mean())}
    result['structural_pass']=bool(result['mean_fold_delta']>=.0015 and result['fold_win_rate']>=.60 and result['positive_seeds']>=required and result['worst_seed_delta']>=-.004)
    return result

neural_promotion=neural_gate(locked,SELECTED_PRIMARY); anchor_oof=averaged_oof(locked,'M081_anchor',LOCKED_SEEDS); neural_oof=averaged_oof(locked,SELECTED_PRIMARY,LOCKED_SEEDS)
rng=np.random.default_rng(909); deltas=[]
for _ in range(BOOTSTRAPS):
    idx=rng.integers(0,len(train),len(train)); base=harrell_c(duration.iloc[idx],event.iloc[idx],anchor_oof[idx]); deltas.append(harrell_c(duration.iloc[idx],event.iloc[idx],neural_oof[idx])-base)
deltas=np.asarray(deltas,float); bootstrap_report={'mean_delta':float(np.nanmean(deltas)),'ci_low':float(np.nanquantile(deltas,.025)),'ci_high':float(np.nanquantile(deltas,.975)),'probability_positive':float(np.nanmean(deltas>0))}
PROMOTE_NEURAL_REGISTRY=bool(neural_promotion['structural_pass'] and bootstrap_report['mean_delta']>0 and bootstrap_report['probability_positive']>=.80)
PROMOTE_NEURAL_TRIAL=False
display(pd.DataFrame([neural_promotion])); display(pd.DataFrame([bootstrap_report])); print('PROMOTE_NEURAL_REGISTRY:',PROMOTE_NEURAL_REGISTRY,'| trial:',PROMOTE_NEURAL_TRIAL)
''')

md('''
## 21 · Pair corrections, route slices and initialization stability

The neural model is useful only if it fixes more M08.1 permissible pairs than it breaks
inside complete patients without creating cross-route discontinuities.  A full earlier ×
later route matrix exposes calibration damage between heads.
''')
code(r'''
def slice_result(label,mask):
    mask=np.asarray(mask,bool); return {'slice':label,'n':int(mask.sum()),'events':int(event[mask].sum()),
        'anchor_c':harrell_c(duration[mask],event[mask],anchor_oof[mask]),'neural_c':harrell_c(duration[mask],event[mask],neural_oof[mask])}
slices=[slice_result('all',np.ones(len(train),bool))]
for route in ['complete','missing_ecog','no_prior','sparse']: slices.append(slice_result('route_'+route,availability_train.route.eq(route)))
slice_results=pd.DataFrame(slices); slice_results['delta']=slice_results.neural_c-slice_results.anchor_c; display(slice_results.round(4))

pairs,_,_=permissible_pairs(duration,event,min(500000,max(PAIR_CAP,500000)),919)
def pair_credit(risk):
    difference=np.asarray(risk)[pairs[:,0]]-np.asarray(risk)[pairs[:,1]]; return np.where(difference>0,1.,np.where(difference==0,.5,0.))
base_credit=pair_credit(anchor_oof); new_credit=pair_credit(neural_oof); routes=availability_train.route.to_numpy()
pair_frame=pd.DataFrame({'earlier_route':routes[pairs[:,0]],'later_route':routes[pairs[:,1]],'fixed':new_credit>base_credit,'broken':new_credit<base_credit})
route_pair_matrix=pair_frame.groupby(['earlier_route','later_route']).agg(pairs=('fixed','size'),fixed=('fixed','sum'),broken=('broken','sum')).reset_index(); route_pair_matrix['net_gain']=route_pair_matrix.fixed-route_pair_matrix.broken
display(route_pair_matrix.pivot(index='earlier_route',columns='later_route',values='net_gain').fillna(0).astype(int))
display(locked_all['correlations'].groupby('architecture').agg(standalone_c=('standalone_c','mean'),standalone_sd=('standalone_c','std'),spearman=('spearman','mean')).round(4))
display(locked_all['epochs'].groupby('architecture').epochs.apply(lambda s:np.median(np.concatenate(s.to_list()))).rename('median_selected_epoch'))
''')

md('''
## 22 · Controlled submissions

- A: M06 in both domains.
- B: M08.1 E5 registry head, M06 trial head.
- C: neural residual registry head, M06 trial head.
- D: frozen neural runner-up registry head, M06 trial head.

The primary is C only when the locked neural gate passes; otherwise M09 falls back to B.
''')
code(r'''
def mean_test(payload,name): return np.mean(np.vstack(payload['tests'][name]),axis=0)
anchor_test=mean_test(locked,'M081_anchor'); m06_test=mean_test(locked,'M06_control'); neural_test=mean_test(locked,SELECTED_PRIMARY); runner_test=mean_test(locked,SELECTED_RUNNER) if SELECTED_RUNNER in locked['tests'] else neural_test
trial_mask=test_study.eq(1).to_numpy()
risk_a=rank_study(m06_test,test_study)
risk_b=rank_study(np.where(trial_mask,m06_test,anchor_test),test_study)
risk_c=rank_study(np.where(trial_mask,m06_test,neural_test),test_study)
risk_d=rank_study(np.where(trial_mask,m06_test,runner_test),test_study)
primary_risk=risk_c if PROMOTE_NEURAL_REGISTRY else risk_b; PRIMARY_NAME='C_neural_registry' if PROMOTE_NEURAL_REGISTRY else 'B_M081_registry'
sample_path=DATA_ROOT/'sample_submission.csv'; sample=pd.read_csv(sample_path,dtype={'USUBJID':'string'}) if sample_path.is_file() else pd.DataFrame({'USUBJID':test.index})
assert sample.USUBJID.is_unique and set(sample.USUBJID)==set(test.index)
def write_submission(filename,risk):
    mapping=pd.Series(np.asarray(risk,float),index=test.index); out=pd.DataFrame({'USUBJID':sample.USUBJID,'prediction':sample.USUBJID.map(mapping)})
    assert out.prediction.notna().all() and np.isfinite(out.prediction).all(); path=OUTPUT_DIR/filename; out.to_csv(path,index=False); return str(path)
submission_files={'A_control':write_submission('submission_m09_A_control.csv',risk_a),'B_M081':write_submission('submission_m09_B_M081.csv',risk_b),
                  'C_neural':write_submission('submission_m09_C_neural_registry.csv',risk_c),'D_runner':write_submission('submission_m09_D_neural_runner.csv',risk_d),
                  'primary':write_submission('submission.csv',primary_risk)}
display(pd.DataFrame([{'submission':k,'studytype':int(study),'n':int(test_study.eq(study).sum()),'unique':np.unique(r[test_study.eq(study)]).size}
 for k,r in {'A':risk_a,'B':risk_b,'C':risk_c,'D':risk_d,'primary':primary_risk}.items() for study in sorted(test_study.unique())]))
print('Primary:',PRIMARY_NAME); print(json.dumps(submission_files,indent=2))
''')

md('''
## 23 · Evidence bundle

The manifest records the frozen architecture, initialization regime, selected epochs,
new seed sets, pairwise diagnostics and independent registry/trial decisions.
''')
code(r'''
tables={'m09_fold_balance.csv':m09_fold_balance,'m09_development_folds.csv':development['folds'],'m09_development_repeats.csv':development['repeats'],
        'm09_selection_folds.csv':selection['folds'],'m09_selection_repeats.csv':selection['repeats'],'m09_locked_folds.csv':locked['folds'],
        'm09_locked_repeats.csv':locked['repeats'],'m09_locked_correlations.csv':locked_all['correlations'],'m09_locked_epochs.csv':locked_all['epochs'],
        'm09_route_slices.csv':slice_results,'m09_route_pair_matrix.csv':route_pair_matrix,'m09_visit_audit.csv':visit_audit.reset_index()}
for filename,frame in tables.items(): frame.to_csv(OUTPUT_DIR/filename,index=False)
def records(frame): return json.loads(frame.reset_index().replace({np.nan:None,np.inf:None,-np.inf:None}).to_json(orient='records'))
manifest={'version':M09_VERSION,'fingerprints':{'data':DATA_SIGNATURE,'shared':RUN_SIGNATURE,'m09':M09_RUN_SIGNATURE},
 'data':{'train_rows':len(train),'events':int(event.sum()),'test_rows':len(test),'placeholder':PLACEHOLDER,
         'test_study_counts':{str(k):int(v) for k,v in test_study.value_counts().sort_index().items()}},
 'runtime':{'mode':'smoke' if SMOKE else ('fast' if FAST else 'full'),'device':str(DEVICE),'initializations':NN_INITS,'folds':N_FOLDS,
            'development_seeds':list(DEV_SEEDS),'selection_seeds':list(SELECT_SEEDS),'locked_seeds':list(LOCKED_SEEDS)},
 'architectures':NEURAL_CONFIGS,'development_summary':records(development_summary),'selection_summary':records(selection_summary),'locked_summary':records(locked_summary),
 'selection':{'primary':SELECTED_PRIMARY,'runner_up':SELECTED_RUNNER},
 'promotion':{'registry':PROMOTE_NEURAL_REGISTRY,'trial':PROMOTE_NEURAL_TRIAL,'gate':neural_promotion,'bootstrap':bootstrap_report,'primary_submission':PRIMARY_NAME},
 'submissions':submission_files,'guard':'Neural correction is registry-only and complete-route-only; no causal claims and no neural trial extrapolation.'}
(OUTPUT_DIR/'M09_MANIFEST.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)); joblib.dump({'manifest':manifest,'anchor_oof':anchor_oof,'neural_oof':neural_oof},CACHE_DIR/f'M09_FINAL_{M09_RUN_SIGNATURE[:12]}.joblib',compress=3)
print(json.dumps(manifest['promotion'],indent=2)); print('Saved M09 evidence bundle to',OUTPUT_DIR)
''')

md('''
## 24 · Reading M09 honestly

1. A neural model that loses alone may still survive only if a small blend fixes more
   anchor pairs than it breaks.
2. The selected weight is frozen before locked confirmation.
3. No-prior, sparse and trial patients receive no neural correction.
4. The autoencoder reconstructs fold-local design features; it is not a biological latent
   representation.
5. The token encoder sees only records through Day 99 and explicit visit masks.
6. A bootstrap interval crossing zero means evidence remains uncertain.
7. The six placeholder patients test execution only.
8. If the neural gate fails, `submission.csv` is the M08.1 fallback by design.
9. Before final rerun, force one clean rebuild and archive `M09_MANIFEST.json`.
''')

notebook={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
          "language_info":{"name":"python","version":"3"},"colab":{"name":"NOVARTIS_M09_NEURAL_RESIDUAL_SURVIVAL_MASTER.ipynb","provenance":[]}},
          "nbformat":4,"nbformat_minor":5}
canonical=ROOT/'notebooks'/'NOVARTIS_M09_NEURAL_RESIDUAL_SURVIVAL_MASTER.ipynb'; root_copy=ROOT/'Novartis M09.ipynb'
canonical.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)); root_copy.write_text(json.dumps(notebook,indent=1,ensure_ascii=False))
print('Wrote',canonical,'and',root_copy,'with',len(cells),'cells')

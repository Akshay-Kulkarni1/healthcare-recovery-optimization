#!/usr/bin/env python3
"""
Federal IDR hybrid ensemble inference.

Provides encoded feature validation, specialist routing,
isolated estimator execution and probability aggregation.

Inputs must conform to the configured feature schema.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd

N = 540177
TOL = 2e-6
MODEL_FILES = ('catboost_global.cbm', 'catboost_offer_specialist.cbm', 'lightgbm_global.txt', 'neural_network_recency.pt')
def require(x,msg):
    if not x: raise ValueError(msg)

def read(p):return json.loads(p.read_text())

def save(p,obj):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False));t.replace(p)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def finite(p):
    p=np.asarray(p,dtype=float);require(p.ndim==1 and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Invalid probability array');return p

def contract(root):
    """Return the frozen config and validate shared vocabulary and estimator routing."""
    c = read(Path(root) / 'model_config.json')
    require(c['schema'] == 'idr-frozen-v2', 'Unexpected model schema')
    e, pe, r = c['encoding'], c['compact'], c['training']['nn2']
    prep = r['models']['nn2_recent']['preprocess']
    vocab, cols, cats = e['categorical_vocab_order_1_based'], e['features'], e['categorical']
    require(len(cols) == 202 and len(set(cols)) == 202 and cols == prep['features'], 'Feature order mismatch')
    require(set(vocab) == set(cats) and prep['categorical'] == cats, 'Categorical contract mismatch')
    require(prep['sizes'] == [len(vocab[k])+1 for k in cats], 'Vocabulary size mismatch')
    require(prep['numeric'] == [k for k in cols if k not in cats], 'Numeric order mismatch')
    require(len(prep['center']) == len(prep['scale']) == len(prep['numeric']) and np.isfinite(prep['center']).all() and np.isfinite(prep['scale']).all() and min(prep['scale']) > 0, 'Invalid scaling')
    require(len(pe['features']) == 60 and set(pe['features']) <= set(cols) and set(pe['categorical']) <= set(cats), 'Compact feature mismatch')
    require(r['weights']['incumbent'] == .75 and r['weights']['nn2_recent'] == .25 and sum(r['weights'].values()) == 1, 'Hybrid weight mismatch')
    require(e['weights'] == {'incumbent':.5,'catboost':0.,'lightgbm':.5} and abs(pe['blend_specialist_weight'] - .7) < 1e-12, 'Tree weight mismatch')
    require(abs(r['thresholds']['selected'] - .48595137772263064) < 1e-12, 'Frozen threshold changed')
    return r, e, pe, prep

def validate_frame(f,e):
    require(f.columns.is_unique and list(f.columns)==e['features'],'Feature schema/order mismatch');require(len(f)>0,'Empty batch');
    for k in e['categorical']:
        a=f[k].to_numpy();require(np.issubdtype(a.dtype,np.integer) and ((a>=0)&(a<=len(e['categorical_vocab_order_1_based'][k]))).all(),'Invalid category '+k)
    for k in e['numeric']:
        a=f[k].to_numpy();require(np.issubdtype(a.dtype,np.number) and not np.isinf(a).any() and not (np.abs(a[np.isfinite(a)])>np.finfo(np.float32).max).any(),'Invalid numeric '+k)

def reference_checks(root):
    _, e, _, _ = contract(root)
    expected = {'peer_'+g+'_'+k for g in e['peer_groups'] for k in e['peer_variables']}
    with np.load(Path(root)/'financial_reference.npz', allow_pickle=False) as a:
        require(set(a.files) == expected, 'Financial reference keys mismatch')
        for k in expected:
            x = a[k]
            require(x.dtype.names == ('g','v') and np.isfinite(x['v']).all(), 'Invalid reference '+k)
            require(not ((x['g'][1:] < x['g'][:-1]) | ((x['g'][1:] == x['g'][:-1]) & (x['v'][1:] < x['v'][:-1]))).any(), 'Unsorted reference '+k)
    return len(expected)


def frame_arrays(frame, prefix=''):
    """Preserve each column's numeric dtype and string value; no object arrays/pickle."""
    result = {}
    for k in frame.columns:
        a = frame[k].to_numpy()
        if a.dtype.kind == 'O' or a.dtype.kind in 'US':
            require(frame[k].notna().all() and all(isinstance(x,str) for x in a), 'Non-string object column '+k)
            a = np.asarray(a, dtype=str)
        require(a.dtype.kind in 'biufUS', 'Unsupported dtype '+k)
        result[prefix+k] = a
    return result


def read_frame(path, cols, prefix=''):
    with np.load(path, allow_pickle=False) as z:
        require(all(prefix+k in z.files for k in cols), 'Missing array in '+str(path))
        return pd.DataFrame({k:z[prefix+k] for k in cols})


def evaluation_features(root):
    _, e, _, _ = contract(root)
    return read_frame(Path(root)/'evaluation_dataset.npz',e['features'],'x__')

def tree_worker(root,xpath,out,batch):
    from catboost import CatBoostClassifier
    from lightgbm import Booster
    r,e,pe,prep=contract(root);f=read_frame(xpath,e['features']);validate_frame(f,e);cols=pe['features'];models=[]
    for name in ['catboost_global.cbm','catboost_offer_specialist.cbm']:
        m=CatBoostClassifier();m.load_model(str(root/name));require(m.feature_names_==cols,'CatBoost model feature order mismatch');models.append(m)
    lgb=Booster(model_file=str(root/'lightgbm_global.txt'));require(lgb.feature_name()==e['features'],'LightGBM feature order mismatch')
    # Resolve offer availability using the training-derived categorical vocabulary.
    code=e['categorical_vocab_order_1_based']['both_offers'].index('TRUE')+1;w=pe['blend_specialist_weight'];outp=[]
    for i in range(0,len(f),batch):
        x=f.iloc[i:i+batch];g,s=[m.predict_proba(x[cols],thread_count=1)[:,1] for m in models];q=np.where(x.both_offers.to_numpy()==code,(1-w)*g+w*s,g);outp.append(.5*q+.5*lgb.predict(x,num_threads=1))
    np.save(out,finite(np.concatenate(outp)),allow_pickle=False)

def nn_worker(root,xpath,out,batch):
    # Isolate PyTorch inference from the gradient-boosting runtimes.
    import torch
    from torch import nn
    KNOTS = [-4.,-2.,-1.,-.5,0.,.5,1.,2.,4.]
    class Residual(nn.Module):
        def __init__(self,width,dropout):
            super().__init__();self.net=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.GELU(),nn.Dropout(dropout),nn.Linear(width*2,width),nn.Dropout(dropout))
        def forward(self,x):return x+self.net(x)
    class Net(nn.Module):
        def __init__(self,sizes,nnum,width,emb_dim,blocks,dropout,cat_dropout,piecewise,knots=KNOTS):
            super().__init__();self.cat_dropout=cat_dropout;self.piecewise=piecewise
            self.register_buffer('offsets',torch.tensor(np.cumsum([0]+sizes[:-1]),dtype=torch.long));self.embed=nn.Embedding(sum(sizes),emb_dim)
            self.register_buffer('knots',torch.tensor(knots,dtype=torch.float32));self.register_buffer('widths',self.knots[1:]-self.knots[:-1])
            # Per-feature ramp basis, with learned projection into hidden units.
            # Original scaled value and missing mask retained; missing basis zeroed.
            d=len(sizes)*emb_dim+2*nnum+(nnum*(len(knots)-1) if piecewise else 0)
            self.input=nn.Sequential(nn.Linear(d,width),nn.LayerNorm(width),nn.GELU())
            self.blocks=nn.Sequential(*(Residual(width,dropout) for _ in range(blocks)));self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,1))
        def forward(self,c,n):
            c=c.long()
            if self.training and self.cat_dropout:c=torch.where(torch.rand(c.shape,device=c.device)<self.cat_dropout,0,c)
            e=self.embed(c+self.offsets).flatten(1);missing=~torch.isfinite(n);n=torch.where(missing,0.,n)
            parts=[e,n,missing.float()]
            if self.piecewise:
                b=((n.unsqueeze(-1)-self.knots[:-1])/self.widths).clamp(0.,1.)
                b=torch.where(missing.unsqueeze(-1),0.,b);parts.append(b.flatten(1))
            return self.head(self.blocks(self.input(torch.cat(parts,dim=1)))).squeeze(1)
    @torch.no_grad()
    def predict(m,data,device,batch):
        m.eval();out=[]
        for i in range(0,len(data[0]),batch):
            c,n=(a[i:i+batch].to(device) for a in data);out.append(torch.sigmoid(m(c,n)).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def transform(x,p):
        c=np.ascontiguousarray(x[p['categorical']].to_numpy(dtype=np.int32))
        for i,s in enumerate(p['sizes']):
            if (c[:,i]<0).any() or (c[:,i]>=s).any():raise ValueError('Category out of range: '+p['categorical'][i])
        n=np.array(x[p['numeric']].to_numpy(dtype=np.float32),dtype=np.float32,order='C',copy=True)
        for i,(m,s) in enumerate(zip(p['center'],p['scale'])):
            a=n[:,i].astype(np.float64);valid=np.isfinite(a);a[valid]=np.clip(np.arcsinh((a[valid]-m)/s),-8.,8.);a[~valid]=np.nan;n[:,i]=a.astype(np.float32)
        return torch.from_numpy(c),torch.from_numpy(n)
    torch.set_num_threads(2)
    r,e,pe,prep=contract(root)
    f=read_frame(xpath,e['features']);validate_frame(f,e)
    ck=torch.load(root/'neural_network_recency.pt',map_location='cpu',weights_only=True)
    require(ck['preprocess']==prep and ck['architecture']==r['models']['nn2_recent']['architecture'] and ck['best_epoch']==r['models']['nn2_recent']['best_epoch'],'Checkpoint metadata mismatch')
    m=Net(prep['sizes'],len(prep['numeric']),**ck['architecture'],knots=prep['knots'])
    m.load_state_dict(ck['state_dict'],strict=True);m.eval()
    require(all(torch.isfinite(v).all() for v in m.state_dict().values()),'Nonfinite checkpoint tensor')
    q=[]
    for i in range(0,len(f),batch):q.append(predict(m,transform(f.iloc[i:i+batch],prep),torch.device('cpu'),batch))
    np.save(out,finite(np.concatenate(q)),allow_pickle=False)


def predict_components(root, frame, batch=8192):
    """Return tree, NN and hybrid probabilities. Strict encoded schema."""
    root=Path(root).resolve(); _, e, _, _=contract(root)
    require(batch>0,'Invalid batch');validate_frame(frame,e)
    env=os.environ.copy()
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp); x=tmp/'input.npz'
        np.savez(x,**frame_arrays(frame))
        res=[]
        for stage in ('tree','nn'):
            out=tmp/(stage+'.npy')
            subprocess.run([sys.executable,'-X','faulthandler',str(Path(__file__).resolve()),'--root',str(root),'--worker',stage,'--input',str(x),'--array',str(out),'--batch',str(batch)],env=env,check=True)
            res.append(finite(np.load(out,allow_pickle=False)))
        require(all(len(a)==len(frame) for a in res),'Inference row mismatch')
        return res[0],res[1],finite(.75*res[0]+.25*res[1])


def predict(root,frame,batch=8192):
    p=predict_components(root,frame,batch)[2]
    threshold=contract(root)[0]['thresholds']['selected']
    return pd.DataFrame({'prob_provider_win':p,'predicted':(p>=threshold).astype(np.int8)},index=frame.index)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('outputs/idr'))
    ap.add_argument('--worker',choices=['tree','nn'],required=True)
    ap.add_argument('--input',type=Path,required=True);ap.add_argument('--array',type=Path,required=True)
    ap.add_argument('--batch',type=int,default=8192)
    a=ap.parse_args();require(a.batch>0,'Invalid batch')
    (tree_worker if a.worker=='tree' else nn_worker)(a.root,a.input,a.array,a.batch)

if __name__=='__main__': main()

#!/usr/bin/env python3
"""
Reproduce the IDR model training pipeline from preserved
source code without modifying the saved model artifacts.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

STAGES=('train_idr_final.py','push_idr_90.py','train_idr_best.py','train_idr_nn_fixed.py','improve_idr_nn.py')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,help='New empty directory outside project, for retraining outputs')
    ap.add_argument('--device',choices=['cpu','mps','cuda','auto'],default='auto')
    ap.add_argument('--list-source',action='store_true')
    a=ap.parse_args();root=Path(__file__).resolve().parent.parent
    with zipfile.ZipFile(Path(__file__).resolve().with_name('training_source.zip')) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or any(Path(n).name!=n or not n.endswith('.py') for n in names):raise ValueError('Invalid source archive')
        if a.list_source:
            print('\n'.join(names));return
        if a.out is None:ap.error('--out must specify a new external directory')
        out=a.out.expanduser().resolve()
        if out==root or root in out.parents or (out.exists() and (not out.is_dir() or any(out.iterdir()))):ap.error('Choose a new/empty directory outside project')
        out.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='idr-source-') as tmp:
            code=Path(tmp)
            for n in names:(code/n).write_bytes(z.read(n))
            def run(script,*args):
                print('Rebuild:',script,flush=True)
                subprocess.run([sys.executable,str(code/script),*map(str,args)],cwd=root,check=True)
            run('prepare_idr.py','--raw',root/'data/raw/cms_idr','--quarters',1,2,3,4,'--out',out/'parquet')
            for name in STAGES:
                opts=['--data',out/'parquet','--out',out]
                if name in STAGES[-2:]:opts+=['--device',a.device]
                run(name,*opts)
    print("Training pipeline completed. Outputs:", out)
    print("Original model artifacts preserved.")
if __name__=='__main__':main()

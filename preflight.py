"""Read-only structural verification of the completed FP2 delivery."""
from pathlib import Path
import json, sys, subprocess
from collections import Counter

ROOT = Path(__file__).resolve().parent
A = ROOT / 'artifacts'
def check(ok, message):
    if not ok:
        raise RuntimeError(message)
def file(p):
    check(p.is_file() and p.stat().st_size > 0, f'Missing/empty: {p}')
    return p
def read(p):
    return json.loads(file(p).read_text(encoding='utf-8-sig'))

def main():
    import numpy as np
    import pandas as pd
    import torch, transformers, kernels, nltk
    import textcommon as T
    subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True)
    check(not T.DEBUG and not T.TINY and T.SEED == 42 and T.THRESHOLD == .5, 'Unexpected project settings')
    check(torch.cuda.is_available(), 'CUDA unavailable')
    check((torch.ones(2, device='cuda') + 1).cpu().tolist() == [2,2], 'GPU compute failed')
    print('GPU:', torch.cuda.get_device_name(0), '| torch:', torch.__version__, '| transformers:', transformers.__version__)
    for name in ['01_Data_Preparation','02_RNN_LSTM','03_Transformers_Frozen','04_Transformers_FineTuning','05_Evaluation_and_Error_Analysis','06_Inference']:
        nb = read(ROOT / (name+'.ipynb'))
        check(not any(o.get('output_type') == 'error' for c in nb['cells'] for o in c.get('outputs',[])), f'Notebook saved error: {name}')
    for name in ['README.md','requirements.txt','requirements-lock.txt','Technical_Report.pdf','textcommon.py']:
        file(ROOT/name)
    d = pd.read_csv(file(A/'hc3_prepared.csv'), keep_default_na=False)
    check(len(d)==47730 and d.sample_id.is_unique, 'Dataset size/IDs')
    check(d.groupby('split').size().to_dict()=={'train':33418,'val':4770,'test':9542}, 'Split sizes')
    check(d.groupby('qid').split.nunique().max()==1 and d.groupby('group').split.nunique().max()==1, 'Split leakage')
    check(d.groupby('qid').label.agg(list).map(lambda x: sorted(x)==[0,1]).all(), 'Question pairs')
    check(d.text_pre.str.strip().ne('').all(), 'Empty preprocessed text')
    ids=pd.read_csv(file(A/'split_ids.csv'),keep_default_na=False)
    cols=['qid','source','group','split']
    check(ids.qid.is_unique and set(map(tuple,ids[cols].to_numpy()))==set(map(tuple,d[cols].drop_duplicates().to_numpy())), 'Split IDs mismatch')
    print('Dataset and grouped split: OK')
    histories={p.parent.name:read(p) for p in (A/'runs').glob('*/history.json')}
    check(len(histories)==62,'Expected 62 histories')
    stages=Counter(); epochs=0
    for name,h in histories.items():
        folder=A/'runs'/name; cfg=read(folder/'run_config.json'); n=int(h['epochs_run']); epochs+=n
        check(cfg==h['config'] and n>0, f'Run config: {name}')
        stages[cfg['stage']]+=1
        for key in ['train_loss','train_acc','val_loss','val_acc','val_f1','epoch_time']:
            check(len(h[key])==n and np.isfinite(h[key]).all(),f'History: {name}/{key}')
        file(folder/'best.pt')
        for i in range(1,n+1): file(folder/f'epoch_{i:02d}.pt')
    check(epochs==740 and stages=={'scratch':12,'frozen':40,'finetune':10},f'Run totals: {stages}, {epochs}')
    print('62 runs, 740 epoch checkpoints and 62 best checkpoints: OK (presence only)')
    results=pd.read_csv(file(A/'test_results.csv')); test=d[d.split=='test']; selected={}
    check(len(results)==8 and results.run.is_unique,'Expected eight results')
    for k in ['rnn','lstm','bert','roberta']:
        for v in ['raw','pre']:
            candidates={r:h for r,h in histories.items() if h['config']['kind']==k and h['config']['variant']==v}
            run=max(candidates,key=lambda r:(candidates[r]['best_val_acc'],-min(candidates[r]['val_loss'])))
            selected[f'{k}/{v}']=run
            row=results[results.run==run]; check(len(row)==1,f'Model selection: {run}'); row=row.iloc[0]
            if k in ['rnn','lstm']:
                vocab=read(A/f'vocab_{v}.json'); check(len(vocab)==histories[run]['config']['vocab_size'] and set(vocab.values())==set(range(len(vocab))),f'Vocabulary: {v}')
            with np.load(file(A/f'testpred_{k}_{v}.npz'),allow_pickle=False) as z:
                y,p=z['labels'],z['probs']
            check(y.shape==p.shape==(9542,) and np.array_equal(y,test.label.to_numpy()),f'Prediction alignment: {run}')
            check(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),f'Probabilities: {run}')
            for key,value in T.binary_metrics(y,p).items():
                if key in ['accuracy','precision','recall','specificity','f1','auc','tp','tn','fp','fn']:
                    check(abs(value-row[key]) <= (0 if key in ['tp','tn','fp','fn'] else .000051),f'Metric mismatch: {run}/{key}')
            check(np.isfinite(row.ms_per_text) and row.ms_per_text>0,f'Timing: {run}')
    demo=pd.read_csv(file(A/'inference_demo.csv')); audit=read(A/'inference_audit.json')
    check(len(demo)==32 and demo.groupby('model').size().to_dict()=={k:4 for k in selected},'Inference rows')
    check(not demo.duplicated(['model','sample']).any() and demo['sample'].nunique()==4,'Inference sample IDs')
    check(all(selected[k]==r for k,r in zip(demo.model,demo.run)), 'Inference run mapping')
    p=demo.ai_probability.to_numpy(); check(np.isfinite(p).all() and ((p>=0)&(p<=1)).all() and np.array_equal((p>=.5).astype(int),demo.predicted_class),'Inference probabilities')
    check(audit['demo_predictions']==32 and audit['models']==selected and audit['threshold']==.5,'Inference audit')
    print('8 saved test configurations and 32 inference records: OK')
    print('PREFLIGHT PASSED (structural checks only; no fresh inference or checkpoint deserialization)')

if __name__=='__main__':
    try: main()
    except Exception as exc:
        print(f'PREFLIGHT FAILED: {exc}',file=sys.stderr); sys.exit(1)

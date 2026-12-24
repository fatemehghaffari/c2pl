"""Recover row identities and construct a globally prompt-disjoint Reddit split."""
import hashlib
import json
import os
import pickle
from collections import defaultdict
from pathlib import Path
import torch
import pyarrow as pa
import pyarrow.ipc as ipc

ROOT=Path(os.environ['C2PL_WORK'])

def prompt_group(row):
    text=' '.join((row['info'].get('post') or row['info'].get('article') or '').split())
    if not text: raise ValueError('Missing prompt text; cannot establish group independence')
    return hashlib.sha256(text.encode()).hexdigest()

def main():
    assert os.environ.get('SLURM_JOB_ID')
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','2')))
    audit=json.loads((ROOT/'data_audit.json').read_text())
    rows=defaultdict(list)
    schemas={}
    for f in audit['arrow_files']:
        path=Path(f['staged'])
        source_split='eval' if 'validation' in path.name else 'train'
        with pa.memory_map(str(path),'r') as stream:
            reader=ipc.open_stream(stream)
            schemas[source_split]=str(reader.schema)
            for batch in reader:
                for row in batch.to_pylist(): rows[(str(row['worker']),source_split)].append(row)
    with open(audit['embedding_path'],'rb') as f: cached=pickle.load(f)
    prepared=[]
    report={'protocol':'SHA256 of whitespace-normalized prompt text; buckets 0-69 train, 70-84 validation, 85-99 test; shared across all workers and original splits',
            'label_convention':'y=1-choice; z=phi(summary0)-phi(summary1)',
            'features':'existing RoBERTa embeddings; each action vector normalized to unit L2 norm',
            'legacy_feature_limitation':'legacy mean pooling includes padding tokens; preserved cache variant is explicitly labeled',
            'schemas':schemas,'workers':[],'verified_source_rows':0,'split_groups':{}}
    all_groups={s:set() for s in ('train','val','test')}
    for raw_wid,old_splits in sorted(cached.items(),key=lambda x:str(x[0])):
        wid=hashlib.sha256(str(raw_wid).encode()).hexdigest()[:16]
        groups={s:[] for s in all_groups}
        features={s:[] for s in all_groups}
        labels={s:[] for s in all_groups}
        locators={s:[] for s in all_groups}
        for source_split,values in old_splits.items():
            source=rows[(str(raw_wid),source_split)]
            assert len(source)==len(values['pref']), (wid,source_split,'row count mismatch')
            expected=torch.tensor([r['choice'] for r in source],dtype=torch.long)
            assert torch.equal(expected,values['pref'].long()), (wid,'label sequence mismatch')
            emb=values['emb'].float()
            assert torch.isfinite(emb).all()
            emb=emb/emb.norm(dim=-1,keepdim=True).clamp_min(1e-12)
            for i,row in enumerate(source):
                g=prompt_group(row)
                bucket=int(g[:16],16)%100
                split='train' if bucket<70 else ('val' if bucket<85 else 'test')
                features[split].append(emb[i])
                labels[split].append(1-int(row['choice']))
                groups[split].append(g)
                locators[split].append((source_split,i))
                all_groups[split].add(g)
            report['verified_source_rows']+=len(source)
        user={'worker':wid,'source_worker':str(raw_wid)}
        for s in all_groups:
            user[s]={'phi':torch.stack(features[s]) if features[s] else torch.empty(0,2,768),
                'y':torch.tensor(labels[s],dtype=torch.float32),'groups':groups[s],'source_rows':locators[s]}
        prepared.append(user)
        report['workers'].append({'worker':wid,**{s:len(labels[s]) for s in all_groups}})
    assert all_groups['train'].isdisjoint(all_groups['val'])
    assert all_groups['train'].isdisjoint(all_groups['test'])
    assert all_groups['val'].isdisjoint(all_groups['test'])
    report['split_groups']={s:len(g) for s,g in all_groups.items()}
    report['eligible_users_100_20_20']=sum(w['train']>=100 and w['val']>=20 and w['test']>=20 for w in report['workers'])
    report['eligible_users_1000_20_20']=sum(w['train']>=1000 and w['val']>=20 and w['test']>=20 for w in report['workers'])
    torch.save({'users':prepared,'protocol':report},ROOT/'data'/'reddit_legacy_normalized.pt')
    (ROOT/'data'/'reddit_split_audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ('schemas','workers')}),flush=True)

if __name__=='__main__': main()

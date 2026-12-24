import json
import os
from pathlib import Path
import torch
ROOT=Path(os.environ['C2PL_WORK'])

def main():
    assert os.environ.get('SLURM_JOB_ID')
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','4')))
    vectors={}
    for path in sorted((ROOT/'data'/'masked_embedding_parts').glob('shard_*/part_*.pt')):
        part=torch.load(path,map_location='cpu',weights_only=False)
        for key,vector in zip(part['ids'],part['vectors']):
            assert key not in vectors
            vectors[key]=vector
    manifest=json.loads((ROOT/'data'/'embedding_inputs'/'manifest.json').read_text())
    assert len(vectors)==manifest['unique_context_summary_pairs']
    index=json.loads((ROOT/'data'/'embedding_inputs'/'row_index.json').read_text())
    data=torch.load(ROOT/'data'/'reddit_legacy_normalized.pt',map_location='cpu',weights_only=False)
    for user in data['users']:
        for split in ['train','val','test']:
            pairs=[]
            for source,position in user[split]['source_rows']:
                keys=index[user['source_worker']][source][position]
                pairs.append(torch.stack([vectors[k] for k in keys]))
            user[split]['phi']=torch.stack(pairs) if pairs else torch.empty(0,2,768)
            assert len(user[split]['phi'])==len(user[split]['y'])
    data['protocol']['features']=manifest['protocol']
    data['protocol']['model_manifest']=manifest
    data['protocol'].pop('legacy_feature_limitation',None)
    temp=ROOT/'data'/'reddit_masked_roberta.tmp'
    torch.save(data,temp); temp.replace(ROOT/'data'/'reddit_masked_roberta.pt')
    print(json.dumps({'workers':len(data['users']),'unique_vectors':len(vectors),'status':'complete'}),flush=True)

if __name__=='__main__': main()

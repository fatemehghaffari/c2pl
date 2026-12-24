import hashlib
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path
import pyarrow as pa
import pyarrow.ipc as ipc

ROOT=Path(os.environ['C2PL_WORK'])

def main():
    assert os.environ.get('SLURM_JOB_ID')
    audit=json.loads((ROOT/'data_audit.json').read_text())
    units={}; index=defaultdict(lambda:defaultdict(list))
    for source in audit['arrow_files']:
        path=Path(source['staged']); split='eval' if 'validation' in path.name else 'train'
        with pa.memory_map(str(path),'r') as stream:
            for batch in ipc.open_stream(stream):
                for row in batch.to_pylist():
                    post=row['info'].get('post') or row['info'].get('article') or ''
                    keys=[]
                    for summary in row['summaries']:
                        text=summary['text']
                        key=hashlib.sha256((post+'\0'+text).encode()).hexdigest()
                        units[key]={'id':key,'post':post,'summary':text}
                        keys.append(key)
                    index[str(row['worker'])][split].append(keys)
    dest=ROOT/'data'/'embedding_inputs'; dest.mkdir(exist_ok=True)
    handles=[(dest/f'shard_{i}.jsonl').open('w') for i in range(8)]
    counts=[0]*8
    for key,row in sorted(units.items()):
        shard=int(key[:8],16)%8
        handles[shard].write(json.dumps(row,ensure_ascii=False)+'\n'); counts[shard]+=1
    for handle in handles: handle.close()
    (dest/'row_index.json').write_text(json.dumps(index,separators=(',',':')))
    model_source=Path(os.environ['ROBERTA_SNAPSHOT'])
    model_dest=ROOT/'data'/'roberta-base'; model_dest.mkdir(exist_ok=True)
    model_files=[]
    for p in model_source.iterdir():
        if p.name in ['model.safetensors','config.json','merges.txt','tokenizer.json','tokenizer_config.json','vocab.json']:
            target=model_dest/p.name; shutil.copy2(p,target)
            h=hashlib.sha256()
            with target.open('rb') as handle:
                for block in iter(lambda:handle.read(8*1024*1024),b''): h.update(block)
            model_files.append({'name':p.name,'sha256':h.hexdigest(),'bytes':target.stat().st_size})
    report={'unique_context_summary_pairs':len(units),'shard_counts':counts,
        'model_revision':model_source.name,'model_files':model_files,
        'protocol':'RoBERTa-base frozen, penultimate hidden layer; attention-mask mean pooling; post and summary encoded as a text pair with longest_first truncation at 512 tokens'}
    (dest/'manifest.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)

if __name__=='__main__': main()

import argparse
import json
import os
import time
from pathlib import Path
import torch
from transformers import AutoModel,AutoTokenizer

ROOT=Path(os.environ['C2PL_WORK'])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--pilot',action='store_true')
    args=ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','4')))
    shard=int(os.environ.get('SLURM_ARRAY_TASK_ID','0'))
    source=ROOT/'data'/'embedding_inputs'
    rows=[json.loads(line) for line in (source/f'shard_{shard}.jsonl').open()]
    if args.pilot: rows=rows[:256]
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'data'/'roberta-base',local_files_only=True)
    model=AutoModel.from_pretrained(ROOT/'data'/'roberta-base',local_files_only=True,
        torch_dtype=torch.bfloat16,add_pooling_layer=False,attn_implementation='sdpa').to('cuda').eval()
    for parameter in model.parameters(): parameter.requires_grad_(False)
    @torch.inference_mode()
    def embed(batch):
        tokens=tokenizer([r['post'] for r in batch],[r['summary'] for r in batch],
            return_tensors='pt',padding=True,truncation='longest_first',max_length=512).to('cuda')
        hidden=model(**tokens,output_hidden_states=True).hidden_states[-2].float()
        mask=tokens['attention_mask'].unsqueeze(-1)
        vectors=(hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
        assert bool(torch.isfinite(vectors).all())
        vectors=vectors/vectors.norm(dim=1,keepdim=True).clamp_min(1e-12)
        return vectors.cpu()
    if args.pilot:
        together=embed(rows[:8]); alone=torch.cat([embed([r]) for r in rows[:8]])
        discrepancy=float((1-(together*alone).sum(1)).abs().max())
        assert discrepancy<1e-3, f'Pooling depends materially on padding: {discrepancy}'
    destination=ROOT/'data'/'masked_embedding_parts'/f'shard_{shard}'
    destination.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter(); completed=0
    for offset in range(0,len(rows),1024):
        output=destination/f'part_{offset//1024:04d}.pt'
        chunk=rows[offset:offset+1024]
        if not args.pilot and output.exists():
            old=torch.load(output,map_location='cpu',weights_only=False)
            assert old['ids']==[r['id'] for r in chunk]
            completed+=len(chunk); continue
        vectors=[]
        for i in range(0,len(chunk),128): vectors.append(embed(chunk[i:i+128]))
        if not args.pilot:
            temporary=output.with_suffix('.tmp')
            torch.save({'ids':[r['id'] for r in chunk],'vectors':torch.cat(vectors)},temporary)
            temporary.replace(output)
        completed+=len(chunk)
        print(json.dumps({'shard':shard,'completed':completed,'total':len(rows)}),flush=True)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    report={'shard':shard,'pilot':args.pilot,'rows':completed,'seconds':elapsed,
        'pairs_per_second':completed/elapsed,'gpu':torch.cuda.get_device_name(),
        'peak_gpu_gb':torch.cuda.max_memory_allocated()/2**30,'job_id':os.environ['SLURM_JOB_ID']}
    if args.pilot: report['max_batch_padding_cosine_discrepancy']=discrepancy
    (ROOT/'data'/('embedding_pilot.json' if args.pilot else f'embedding_shard_{shard}.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)

if __name__=='__main__': main()

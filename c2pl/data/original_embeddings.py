import os
# ---------------------------------------------------------------
# 0. Imports & config
# ---------------------------------------------------------------
from collections import defaultdict
import torch, pickle, random
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel

def embed():
    # ---------------------------------------------------------------
    # 0-bis.  Output path & warm-start
    # ---------------------------------------------------------------
    OUTDIR   = Path(os.environ["C2PL_DATA"])
    OUTDIR.mkdir(parents=True, exist_ok=True)
    OUTFILE  = OUTDIR / "worker_pairs_roberta_full.pkl"

    data_by_worker = {}
    if OUTFILE.exists():
        try:
            with open(OUTFILE, "rb") as f:
                data_by_worker = pickle.load(f)
            print(f"▶ Resuming: found {len(data_by_worker)} workers already embedded")
        except Exception as e:
            print("⚠️  Could not load existing pickle, starting fresh:", e)

    random.seed(42)
    torch.manual_seed(42)

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    DTYPE  = (
        torch.bfloat16 if DEVICE == "cuda" and torch.cuda.is_bf16_supported()
        else (torch.float16 if DEVICE == "cuda" else torch.float32)
    )

    # ---------------------------------------------------------------
    # 1. Helper: build prompt text from post+summary
    # ---------------------------------------------------------------
    def make_prompt(post: str, summary: str) -> str:
        return f"Original post:\n{post}\n\nCandidate summary:\n{summary}"

    # ---------------------------------------------------------------
    # 2. Gather *all* rows from both splits → per-worker pairs+labels
    # ---------------------------------------------------------------
    pairs_by_worker   = defaultdict(lambda: defaultdict(list))  # wid → split → list[(p0,p1)]
    prefs_by_worker   = defaultdict(lambda: defaultdict(list))  # wid → split → list[int]

    for split_name, hf_name in [("train", "train"), ("eval", "validation")]:
        # ds = load_dataset("openai/summarize_from_feedback",
        #                   "comparisons", split=hf_name)
        ds = load_dataset("openai/summarize_from_feedback", "comparisons", split=hf_name, cache_dir=os.environ.get("HF_DATASETS_CACHE"))
        
        for row in ds:
            wid      = row["worker"]
            post     = row["info"]["post"]
            sum0     = row["summaries"][0]["text"]
            sum1     = row["summaries"][1]["text"]
            choice   = row["choice"]                 # 0 or 1

            pairs_by_worker[wid][split_name].append((
                make_prompt(post, sum0),
                make_prompt(post, sum1)
            ))
            prefs_by_worker[wid][split_name].append(choice)
    # ---------------------------------------------------------------
    # 3. Load frozen RoBERTa + embed() helpers
    # ---------------------------------------------------------------
    model_name = "roberta-base"
    tok   = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"

    model = AutoModel.from_pretrained(
        model_name,
        output_hidden_states=True,
        torch_dtype=DTYPE
    ).to(DEVICE).eval()
    for p in model.parameters():
        p.requires_grad = False

    @torch.no_grad()
    def embed_batch(prompts, batch_size=64):
        """Vector-embed a *list* of prompts, return (N, 768) tensor on **CPU**."""
        out_vecs = []
        for i in range(0, len(prompts), batch_size):
            toks = tok(
                prompts[i : i + batch_size],
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512,
            ).to(DEVICE)
            hid = model(**toks).hidden_states[-2]         # 2nd-to-last layer
            out_vecs.append(hid.mean(1).cpu())            # (b, 768) on CPU
        return torch.cat(out_vecs)                        # (N, 768)

    # ---------------------------------------------------------------
    # 4. Embed & pack  →  data_by_worker[wid][split]
    # ---------------------------------------------------------------
    BATCH        = 64
    worker_ids   = list(pairs_by_worker.keys())
    total_workers = len(worker_ids)
    for idx, wid in enumerate(worker_ids, start=1):
        if wid in data_by_worker:                 # ← skip finished workers
            # print("Skipping worker ", idx)
            continue

        n_train = len(pairs_by_worker[wid]["train"])
        n_eval  = len(pairs_by_worker[wid]["eval"])
        print(f"[{idx:>3}/{total_workers}]  Worker {wid:<12}  "
            f"train_prompts={n_train:4d}   eval_prompts={n_eval:4d}")

        data_by_worker[wid] = {}

        for split in ("train", "eval"):
            pair_list = pairs_by_worker[wid][split]
            if not pair_list:
                continue

            emb_pairs = []
            for s in range(0, len(pair_list), BATCH):
                sub   = pair_list[s : s + BATCH]
                flat  = [p for pair in sub for p in pair]
                vecs  = embed_batch(flat, batch_size=BATCH * 2)

                for j in range(0, len(vecs), 2):
                    emb_pairs.append(torch.stack([vecs[j], vecs[j + 1]]))

            data_by_worker[wid][split] = {
                "emb" : torch.stack(emb_pairs),
                "pref": torch.tensor(prefs_by_worker[wid][split], dtype=torch.int8),
                "split": split,
            }

        # ---------- atomic check-point ---------------------------------
        tmp = OUTFILE.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(data_by_worker, f)
        tmp.replace(OUTFILE)                      # atomic on POSIX
        # ----------------------------------------------------------------

    print(f"\n✅  All done!  Saved {len(data_by_worker)} workers to {OUTFILE}")





    # # ---------------------------------------------------------------
    # # 5. Save to pickle   {wid → {"train": {...}, "eval": {...}}}
    # # ---------------------------------------------------------------
    # Path("embeddings").mkdir(exist_ok=True)

if __name__ == "__main__":
    embed()

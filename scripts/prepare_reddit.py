"""Stage the public comparison table and record paths for the masked Reddit pipeline."""
import json
import os
from pathlib import Path
from datasets import load_dataset

def main():
    root=Path(os.environ["C2PL_WORK"])
    dest=root/"data"
    dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    for split in ["train","validation"]:
        ds=load_dataset("openai/summarize_from_feedback","comparisons",split=split)
        for item in ds.cache_files:
            f=Path(item["filename"]).resolve()
            if ("validation" in f.name)!=(split=="validation"):
                raise ValueError(f"Expected split name in Arrow filename: {f}")
            rows.append({"staged":str(f)})
    pickle=Path(os.environ["C2PL_DATA"])/"worker_pairs_roberta_full.pkl"
    if not rows or not pickle.is_file():
        raise ValueError("Prepare the original Reddit embeddings and Arrow cache first")
    (root/"data_audit.json").write_text(json.dumps({"arrow_files":rows,"embedding_path":str(pickle.resolve())}))

if __name__=="__main__":
    main()

# Offline and active preference learning

Code for Experiments 1–5 in the [manuscript copy](https://www.overleaf.com/project/6b0494164cb7449c1150dd21), revision `91e572b`. Use the table to find the code for a result. The [reference folder](reference/) contains the exact panel files used in the manuscript.

| Experiment | What changes | Output | Command |
|---|---|---|---|
| 1. Offline preference learning | Increase the number of offline comparisons for the target user. Compare Off-C²PL with the offline baselines. | Figure 2, offline panels | `python scripts/figure2.py 1 synthetic` or `python scripts/figure2.py 1 reddit` |
| 2. Active preference learning | Start with 20% of the data. Add 500 comparisons using ADA-Off-C²PL, random selection, or APO. | Figure 2, hybrid panels | `python scripts/figure2.py 2 synthetic` or `python scripts/figure2.py 2 reddit` |
| 3. Feature dimension | Vary the dimension from 100 to 800 on synthetic data and from 100 to 768 on Reddit. Apply PCA on Reddit. | Figure 2, dimension panels | `python scripts/figure2.py 3 synthetic` or `python scripts/figure2.py 3 reddit` |
| 4. Clustering threshold | Vary the threshold used to select neighbors. The two threshold grids are in `configs/threshold-*.json`. | Figure 2, threshold panels | `python scripts/figure2.py 4 synthetic` or `python scripts/figure2.py 4 reddit` |
| 5. Controlled coverage | Change how much information comparisons give about weak features. Measure the offline policy gap, the spectrum before and after pooling, and the gap during active learning. | Figure 3(a–d) and active parameter selection counts | Run the three arrays below. |

## View Figure 3 without training

Run these commands from the repository root. This step needs Python, NumPy, and Matplotlib. It takes the saved means and intervals as input.

```bash
python -m pip install numpy matplotlib
python scripts/plot_figure3.py reference/figure3-values.json figures
```

Open the four PDFs under `figures/`. For the exact manuscript artwork, use the PDFs under `reference/`.

## Set up a full run

Use Python 3.11 and a CUDA GPU. The examples below use Slurm. Run them from the repository root in Bash. Replace the work path with a persistent compute-storage directory you can write to.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
export PYTHON="$VIRTUAL_ENV/bin/python"
export C2PL_WORK=/work/YOUR_PROJECT/YOUR_USER/c2pl
export C2PL_DATA="$C2PL_WORK/data"
export HF_HOME="$C2PL_WORK/huggingface"
mkdir -p "$C2PL_DATA" "$HF_HOME" "$C2PL_WORK/logs"
gpu=(sbatch --partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=1-00:00 --output="$C2PL_WORK/logs/%A_%a.log")
cpu=(sbatch --partition=cpu --cpus-per-task=4 --mem=32G --time=04:00:00 --output="$C2PL_WORK/logs/%A_%a.log")
```

Replace the partition and account flags if your cluster requires them. Submit long runs on compute nodes. Each run writes to `C2PL_WORK`. If your cluster shares an existing Python environment, set `PYTHON` to its interpreter.

## Prepare Reddit data

Use the comparisons subset of OpenAI's Summarize from Feedback dataset. Experiments 1–4 read the original per-worker embeddings. Experiment 5 uses a separate file with attention-mask mean pooling and prompt-disjoint splits. If you already have the files, place `worker_pairs_roberta_full.pkl` in `C2PL_DATA` and `reddit_masked_roberta.pt` in `$C2PL_WORK/data/`. Otherwise, run these commands in order. Each `--wait` returns when its job finishes. Use a GPU that supports bfloat16 for the masked embedding step.

```bash
"${gpu[@]}" --wait scripts/job.sh c2pl/data/original_embeddings.py
"${cpu[@]}" --wait scripts/job.sh scripts/prepare_reddit.py
"${cpu[@]}" --wait scripts/job.sh c2pl/data/prepare_reddit.py
export ROBERTA_SNAPSHOT=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('FacebookAI/roberta-base', revision='e2da8e2f811d1448a5b465c236feacd80ffbac7b', allow_patterns=['*.json','*.txt','model.safetensors']))")
"${cpu[@]}" --wait scripts/job.sh c2pl/data/prepare_embedding_inputs.py
"${gpu[@]}" --wait --array=0-7 scripts/job.sh c2pl/data/embedding_gpu.py
"${cpu[@]}" --wait scripts/job.sh c2pl/data/pack_embeddings.py
```

The dataset and model must be accessible on the downloading host. Skip the last five commands if you only need Figure 2. [Dataset](https://huggingface.co/datasets/openai/summarize_from_feedback) · [Model](https://huggingface.co/FacebookAI/roberta-base)

## Run Experiments 1–4

The launcher defaults to the manuscript's 20 repetitions. To submit all eight panels, run the loop below. Results go to `$C2PL_WORK/figure2/expN-DATASET/`; each directory contains the numerical results and a plot.

```bash
for n in 1 2 3 4; do
  for dataset in synthetic reddit; do
    "${gpu[@]}" scripts/job.sh scripts/figure2.py "$n" "$dataset"
  done
done
```

**What can be reproduced for Figure 2.** The panel images are from Overleaf. The launchers reconstruct the runs from recovered analysis code. Exact run records for all eight panels could not be confirmed. In particular:

- The saved Reddit dimension run contains four repetitions and uses dimensions 50, 150, …, 750. The launcher runs the manuscript setting of 20 repetitions at 100, 200, …, 700, 768.
- The recovered synthetic offline runners for Experiments 1, 3 and 4 use four preference groups. The paper describes eight. The synthetic hybrid launcher uses eight groups and the paper's 20% offline fraction. The saved synthetic hybrid run directory does not establish that fraction.
- For Experiment 1 on Reddit, the recovered evaluation code passes the comparison pool from before the 1,000-pair cap to the MLE reference fit. The paper describes a reference fitted after the cap. The reference policy can change with this choice.

Use the supplied Figure 2 images to identify each published panel. A new run of the recovered code is insufficient to confirm the exact published percentages.

## Run Experiment 5

| Array | Settings | Outputs used in the paper |
|---|---|---|
| `offline` | 40 users, eight clusters and 1,000 pairs per user. Cross two dimensions (32, 128), three weak-feature counts (1, 4, 16), four variance ratios (1, 0.1, 0.01, 0.001), and two patterns of weak features across users. Use 20 seeds per setting. | Panel (a) uses 128 dimensions, four weak features and complementary coverage. Panel (b) uses the same setting at ratio 0.01. |
| `reddit` | Use 128 PCA features and 1,000 training comparisons per eligible user. Repeat 20 times. | Reddit spectrum in panel (b). |
| `active` | Use 16 users in four clusters and 4,096 offline pairs per user. Compare ratios 1 and 0.001 at (dimension, weak features) = (32, 1) and (128, 4). Add up to 500 comparisons. Use 100 seeds per setting. | Active policy gaps in panels (c,d) and parameter counts. |

Submit these jobs after preparing Reddit. Each task reads its assigned seeds and settings from `configs/`. The final job starts after all three arrays succeed.

```bash
offline=$("${gpu[@]}" --parsable --array=0-47 scripts/job.sh scripts/figure3.py offline)
reddit=$("${gpu[@]}" --parsable scripts/job.sh scripts/figure3.py reddit)
active=$("${gpu[@]}" --parsable --array=0-39 scripts/job.sh scripts/figure3.py active)
summary=$("${cpu[@]}" --parsable --dependency="afterok:$offline:$reddit:$active" scripts/job.sh scripts/summarize.py "$C2PL_WORK")
"${cpu[@]}" --dependency="afterok:$summary" scripts/job.sh scripts/plot_figure3.py "$C2PL_WORK/figure3/values.json" "$C2PL_WORK/figure3/panels"
```

Find individual runs under `$C2PL_WORK/figure3/<setting>/<seed>.json.gz`. The summary produces `values.json` (means, spectra and intervals) and `parameter-counts.json` (counts for each selected threshold quantile and regularization value). The active curves have pointwise 95% Student intervals. We rebuilt all four panels’ statistics from the archived seed files and checked all 864 numerical entries against the supplied figure data. Rerun a failed array index with `--array=INDEX`; the launcher skips completed seed files.

## Find the implementation

- [Original algorithms](c2pl/original/) — offline graph and pooling in `off_crlhf.py`, active selection in `hybrid_crlhf.py`, and the evaluation driver in `run_hybrid_crlhf.py`.
- [Controlled offline experiments](c2pl/revision/) — synthetic and Reddit inputs, methods, parameter selection and coverage measurements.
- [Controlled active experiments](c2pl/followup/) — active comparisons, feedback and policy evaluation.
- [Data preparation](c2pl/data/), [settings and seeds](configs/), [run and plot scripts](scripts/), and [manuscript panels](reference/).

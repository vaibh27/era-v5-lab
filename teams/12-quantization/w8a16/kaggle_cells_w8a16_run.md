# W8A16 procedure of #1372: the real run (needs a GPU of compute capability 8.0 or higher)
Notebook settings: one such GPU, Internet On. Secrets: CKPT_URL, MANIFEST_URL, SUMMARY_URL (signed links of checkpoint.pt, manifest.json, summary.json), HF_TOKEN (Hugging Face read token of an account that accepted the ai4bharat/MILU terms).
Check first: `!nvidia-smi --query-gpu=memory.total,compute_cap --format=csv,noheader` must show compute_cap 8.0 or higher. If it shows 7.5 or lower, stop: the quantized run is refused.

## Cell 1: code, run folder, export, expected hash
```
import os, urllib.request
from kaggle_secrets import UserSecretsClient
S = UserSecretsClient()
!rm -rf /kaggle/working/lab /kaggle/working/run /kaggle/working/hf_export /kaggle/working/out
!git clone -q https://github.com/theschoolofai/era-v5-lab /kaggle/working/lab
!cd /kaggle/working/lab && git log --oneline -1 && ls teams/12-quantization/w8a16
RUN = "/kaggle/working/run"; os.makedirs(RUN); os.makedirs("/kaggle/working/out")
for name, key in (("checkpoint.pt", "CKPT_URL"), ("manifest.json", "MANIFEST_URL"), ("summary.json", "SUMMARY_URL")):
    urllib.request.urlretrieve(S.get_secret(key), f"{RUN}/{name}")
TOK = "/kaggle/working/lab/teams/03-tokenizer/release/tokenizer.json"
BT = "/kaggle/working/lab/teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz"
!sha256sum {RUN}/checkpoint.pt {RUN}/manifest.json
!pip -q install uv
!uv venv -q --python 3.12 /kaggle/working/venv-exp && uv pip install -q --python /kaggle/working/venv-exp/bin/python torch numpy safetensors "transformers==4.57.6" tokenizers pyyaml pyarrow
!/kaggle/working/venv-exp/bin/python /kaggle/working/lab/teams/12-quantization/scripts/export_hf.py --checkpoint {RUN} --out /kaggle/working/hf_export --tokenizer {TOK} --verify 8 --drop-router-bias --drop-head-bias
!cd /kaggle/working/hf_export && sha256sum model.safetensors config.json generation_config.json tokenizer_config.json tokenizer.json
```
Expect checkpoint 03378a4e11c21182e474cae5332f744dd6b7acf7ba2615f1f8e4ce8c455f93ac, manifest b9a9baa4b648add6bfdb1b294e52004abd2dd5f3fae8bd3247b66df9cd964124, model.safetensors cb545b17793fd721eefc554afda20dc325e886a40dd54d87d353b6ab33c3b129.
(This clones main: #1372 must be merged, otherwise add `-b g12-w8a16-procedure https://github.com/SomaKorada07/era-v5-lab`.)

## Cell 2: environment and Team 9's datasets
```
!uv venv -q --python 3.12 /kaggle/working/venv-vllm && uv pip install -q --python /kaggle/working/venv-vllm/bin/python "vllm==0.33.0" "lm_eval==0.4.13" pyyaml tokenizers pyarrow huggingface_hub
!/kaggle/working/venv-vllm/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
os.environ["HF_TOKEN"] = S.get_secret("HF_TOKEN")
!/kaggle/working/venv-vllm/bin/python /kaggle/working/lab/teams/12-quantization/scripts/stage_minibench_cache.py --yaml /kaggle/working/lab/teams/09-evaluation/harness_lab/minibench_v1.yaml --cache /kaggle/working/hf/hub
```
The gated set is ai4bharat/MILU at revision 846d7016558b (Hindi, Telugu, Tamil, Bengali test files); access: the Hugging Face account of the token accepted its terms. State this in the log you post.

## Cell 3: the two runs and the comparison (about 10 to 20 min)
```
M = "/kaggle/working/lab/teams/12-quantization/w8a16/minibench_vllm.py"
COMMON = f"--model-dir /kaggle/working/hf_export --dtype bfloat16 --model-config {RUN}/manifest.json --tokenizer {TOK} --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --byte-table {BT} --profile quick --cache /kaggle/working/hf/hub --batch 4"
!/kaggle/working/venv-vllm/bin/python {M} {COMMON} --format vllm_bf16 --out /kaggle/working/out/vllm_bf16.json 2>&1 | tail -30 > /kaggle/working/out/console_bf16.txt
!tail -3 /kaggle/working/out/console_bf16.txt
!/kaggle/working/venv-vllm/bin/python {M} {COMMON} --quantization experts_int8 --format vllm_W8A16 --out /kaggle/working/out/vllm_W8A16.json 2>&1 | tail -30 > /kaggle/working/out/console_W8A16.txt
!tail -3 /kaggle/working/out/console_W8A16.txt
!/kaggle/working/venv-vllm/bin/python /kaggle/working/lab/teams/09-evaluation/harness_lab/minibench_compare.py /kaggle/working/out/vllm_bf16.json /kaggle/working/out/vllm_W8A16.json > /kaggle/working/out/compare.json
```
If the W8A16 run fails to load or run, `console_W8A16.txt` holds the error: post it.

## Cell 4: the two result numbers and the files to post
```
import json
c = json.load(open("/kaggle/working/out/compare.json"))
big = max(c["tasks"], key=lambda k: abs(c["tasks"][k]["gold_bpb_delta"]))
print("held-out bpb delta (W8A16 minus bf16):", c["heldout_bpb_delta"]["val/bpb"])
print("largest task gold-text bpb delta:", big, c["tasks"][big]["gold_bpb_delta"], c["tasks"][big]["gold_bpb_ci95"])
for f in ("vllm_bf16", "vllm_W8A16"):
    d = json.load(open(f"/kaggle/working/out/{f}.json")); print(f, d["hardware"], d["dtype"], d["quantization"], d["software"].get("vllm"))
!ls -la /kaggle/working/out
```
Post in the PR: the two sidecars, compare.json, console_bf16.txt and console_W8A16.txt, the model file shas from cell 1, the two numbers, and the sentence about the gated set. The consoles may name the GPU: replace the name by "1 GPU, N GB" before posting.

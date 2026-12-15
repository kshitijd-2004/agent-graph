# Forecasting environment on DeltaAI (GH200, aarch64)

Status 2026-12-02.  Everything below was checked on the login node `gh-login03` (aarch64, no GPU)
with `forecasting/env/check_env.py`.  Items that need a compute node are marked **unverified on a
GPU node** and are covered by the `check_env.py --require-gpu` preflight that every Slurm script runs.

## 1. Reference environment (in use)

| item | value |
|---|---|
| interpreter | `/usr/bin/python3.11` (3.11.17) |
| venv | `/work/nvme/biha/kdhande_forecasting/venv`, created with `python3.11 -m venv --system-site-packages` |
| user site | `~/.local/lib/python3.11/site-packages` is **on the path** (after the venv): torch, torch_geometric, numpy, pytest, pandas come from there |
| torch | 2.13.0+cu130 (CUDA 13.0 build; CUDA runtime, cuDNN 9.20, NCCL ship as `nvidia-*` / `cuda-toolkit` 13.0.3 wheels) |
| torch_geometric | 2.8.0.post1, **no** compiled extensions (pyg_lib, torch_scatter, torch_sparse absent) |
| xgboost | 3.2.0 manylinux aarch64 wheel, built with CUDA 12.9 + NCCL (`xgboost.build_info()`: `USE_CUDA=True`) |
| encoders extra | transformers 5.25.1, tokenizers 0.23.3, safetensors 0.8.0, huggingface_hub 2.5.0, brotli 1.2.1 (installed into the venv for this work) |

Pinned list: `forecasting/env/requirements-forecasting.txt`.

### Recreate (same layout)

```bash
# login node; small, wheel-only installs; caches on /work (home is near its inode quota)
export PIP_CACHE_DIR=/work/nvme/biha/kdhande_forecasting/pip_cache
/usr/bin/python3.11 -m venv --system-site-packages /work/nvme/biha/kdhande_forecasting/venv
V=/work/nvme/biha/kdhande_forecasting/venv/bin/python
nice -n 19 $V -m pip install --no-cache-dir scipy==1.17.1 scikit-learn==1.9.1 pyyaml==6.0.4 xgboost==3.2.0
# content-encoder extra (only where pretrained encoders run) + the brotli fix (section 4)
nice -n 19 $V -m pip install --no-cache-dir transformers==5.25.1 tokenizers==0.23.3 safetensors==0.8.0 \
    huggingface_hub==2.5.0 'brotli>=1.2'
$V forecasting/env/check_env.py
```

torch / torch_geometric / numpy currently come from `~/.local`.  A **self-contained** venv
(recommended before the final runs, so `~/.local` changes cannot alter results) would add, without
`--system-site-packages`:

```bash
$V -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130   # several GB of CUDA wheels
$V -m pip install numpy==2.4.6 torch_geometric==2.8.0.post1 pytest==9.2.0
```

*Not executed here* (the CUDA wheels are several GB, which is over the download budget for this
task, and the install should not run on the shared login node during working hours).  Put the venv
on `/work/nvme` and set `PIP_CACHE_DIR` as above.

## 2. Compute nodes

* All `gh*` partitions are GPU partitions: every job requests `--gpus-per-node=1`.
* **Do not** `module load python/miniforge3_pytorch/2.10.0` together with this venv: that module
  provides a different Python (the repo's older sbatch files put `~/.local/lib/python3.12` on
  `PYTHONPATH`) and its own torch.  The forecasting Slurm scripts call the venv interpreter by
  absolute path and load no Python module.
* **Driver.** cu130 wheels bundle the CUDA runtime, so only the kernel driver matters.  CUDA 13.x
  needs driver branch **R580 or newer** (NVIDIA CUDA Toolkit release notes, Table 3: "13.x >= 580").
  On the login node the installed user-space driver library is `libcuda.so.595.71.05`; compute
  nodes probably use the same image, but this is **unverified on a GPU node**.  If a compute node
  has an older driver, `module load cuda-compat/13.0` (listed by `module avail` on the login node)
  is the documented fallback; otherwise use a cu12x torch wheel.
* `check_env.py --require-gpu` (exit 3 without a usable GPU) runs at the start of every job and
  also performs a tiny bf16 matmul + SDPA smoke test.

## 3. aarch64 / CUDA wheel notes

* PyTorch publishes aarch64 CUDA wheels only on its own index (`download.pytorch.org/whl/cu1xx`);
  the PyPI `torch` wheel for aarch64 is CPU-only.  Always pass `--index-url` for torch.
* PyG compiled extensions (`pyg_lib`, `torch_scatter`, `torch_sparse`, `torch_cluster`) have no
  wheels for torch 2.13 / cu130 / aarch64 and are **not required**: `torch_geometric.typing`
  reports `WITH_PYG_LIB=False, WITH_TORCH_SCATTER=False, WITH_TORCH_SPARSE=False`, and
  `RGCNConv` runs (checked on the login node: 13 relations, 4 bases) using its per-relation loop
  instead of `pyg_lib.ops.segment_matmul`.  The loop is slower but the graphs are small
  (about 60 nodes and 250 edges per execution, docs/COMPUTE.md).
* XGBoost's aarch64 wheel is a CUDA 12.9 build.  A 12.x build should run under an R580+ driver
  (drivers are backward compatible with older toolkits), but this is **unverified on a GPU node**.
  Its dependency `nvidia-nccl-cu12` is installed alongside torch's `nvidia-nccl-cu13`.  NCCL is
  only used for multi-GPU communication, which no forecasting job uses.  Both packages import in
  one process on the login node; GPU-side coexistence is unverified.
* `flash-attn` is not installed and is not needed: the encoders use PyTorch SDPA.

## 4. Known pitfalls on this system

* **Hub downloads fail with `TypeError: 'output_buffer_limit' is an invalid keyword argument`**:
  `~/.local` has `httpx2 2.13.1` with `Brotli 1.1.0`.  Fix: `pip install 'brotli>=1.2'` into the
  venv (venv precedes user site on `sys.path`).  Done in the reference venv (brotli 1.2.1).
* **`python -I` hides `~/.local`**, so numpy and torch disappear.  Do not use `-I` with this venv.
* **Inode quota on `/u`** (about 650k of 750k files used): set `PYTHONDONTWRITEBYTECODE=1`
  (the repo lives on `/u`), `HF_HOME=/work/nvme/biha/kdhande_forecasting/hf_cache`,
  `PIP_CACHE_DIR=/work/nvme/...`, and write all run outputs, logs and embedding stores under
  `/work/nvme/biha/kdhande_forecasting/`.  `/work/nvme` (Lustre): project quota 1.95 TB, 3.4M inodes
  (313 GB / 589k used on 2026-12-02).
* `HF_HUB_DISABLE_TELEMETRY=1`; set `HF_HUB_OFFLINE=1` on compute nodes once the model snapshot is
  cached, so jobs never reach the network and the pinned revision is what runs.
* Login node (`gh-login03`) is shared: `nice -n 19`, a single process, no GPU work, no corpus-scale
  scans.  Slurm account `biha-dtai-gh`; the `test` partition refuses this account.

## 5. Pre-fetching a model snapshot (login node, small models only)

```bash
export HF_HOME=/work/nvme/biha/kdhande_forecasting/hf_cache
V=/work/nvme/biha/kdhande_forecasting/venv/bin/python
nice -n 19 $V -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-Embedding-0.6B', \
  revision='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3', allow_patterns=['*.json','*.safetensors','*.txt']))"
```

This downloads about 1.19 GB (bf16 safetensors), which is **not done yet**: only tokenizer files are
cached.  After it, jobs can run with `HF_HUB_OFFLINE=1`.  The fallback `gte-modernbert-base` is
about 0.30 GB.

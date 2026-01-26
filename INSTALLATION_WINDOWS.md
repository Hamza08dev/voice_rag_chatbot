# Windows Installation Guide

## NeMo and IndicConformer on Windows

This project uses **AI4Bharat NeMo** for ASR (not the PyPI `nemo_toolkit`). On Windows, **do not ignore** NeMo install errors.

### "No matching distribution found for triton"

**Triton** is a NeMo dependency with **no Windows wheels** (Linux-only).  
`pip install -e .` in the NeMo repo will fail with:

```text
ERROR: No matching distribution found for triton
```

**Do not ignore this.** NeMo is not installed. Use WSL (recommended) or the workaround below.

### Recommended: WSL 2 + AI4Bharat NeMo

1. Install [WSL 2](https://learn.microsoft.com/en-us/windows/wsl/install).
2. Open your Linux distro (e.g. Ubuntu) and install base deps + NeMo:
   ```bash
   sudo apt-get update && sudo apt-get install -y libsndfile1 ffmpeg python3-pip
   cd /mnt/c/Users/YourUser/Desktop/ai4bharat/rag_voice_chat   # adjust path
   pip install -r requirements.txt
   git clone https://github.com/AI4Bharat/NeMo.git && cd NeMo && git checkout nemo-v2 && bash reinstall.sh
   cd ..
   ```
3. Place your `.nemo` checkpoint in `rag_voice_chat/checkpoints/`. See [QUICKSTART](QUICKSTART.md).
4. Run the ASR service and UI from WSL.

### Optional: Windows-native workaround (`--no-deps`)

If you cannot use WSL, you can try:

1. **Install base dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

2. **Install NeMo without dependencies** (skip triton):
   ```powershell
   git clone https://github.com/AI4Bharat/NeMo.git
   cd NeMo
   git checkout nemo-v2
   pip install -e . --no-deps
   cd ..
   ```

3. **Install NeMo’s deps manually, excluding triton** (versions from NeMo’s `requirements*.txt`):
   ```powershell
   pip install "huggingface_hub==0.23.2" numba "numpy>=1.22" "onnx>=1.7.0" python-dateutil ruamel.yaml scikit-learn tensorboard text-unidecode "tqdm>=4.41.0" wget wrapt
   pip install "hydra-core>1.3,<=1.3.2" "omegaconf<=2.3" "pytorch-lightning>=2.2.1" "torchmetrics>=0.11.0" "transformers>=4.36.0" webdataset
   ```
   **Note:** The ASR extras include **editdistance**, which has no Windows wheels on Python 3.13. You may hit import errors when using ASR. If so, use **WSL** (recommended).

4. **Verify**: `python -c "import nemo.collections.asr as nemo_asr; print('OK')"`

5. Place your `.nemo` checkpoint in `rag_voice_chat/checkpoints/`.

---

## Legacy: editdistance / PyPI `nemo_toolkit` on Python 3.13

If you use the PyPI `nemo_toolkit[asr]` instead of AI4Bharat NeMo, `editdistance` has no Windows wheels for Python 3.13 and must be built from source (Microsoft C++ Build Tools). We recommend **AI4Bharat NeMo** via **WSL** (see above).

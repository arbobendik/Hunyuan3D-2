# Hunyuan2 Environment (CUDA 12.8)

This environment runs Hunyuan3D-2 with CUDA 12.8 for hardware compatibility.

## Setup

```bash
# Create conda environment
conda env create -f environment-hunyuan2.yml
conda activate hunyuan2

# Install PyTorch with CUDA 12.8 and project dependencies
./setup_hunyuan2_env.sh
```

## Manual Setup (if script fails)

```bash
conda activate hunyuan2

# PyTorch with CUDA 12.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Project
pip install -r requirements.txt
pip install -e .

# CUDA 12.8 toolkit (fixes "CUDA version mismatch" when system has 13.x)
conda install -y -c nvidia cuda-toolkit=12.8

# Build extensions
cd hy3dgen/texgen/custom_rasterizer && python setup.py install && cd ../../..
cd hy3dgen/texgen/differentiable_renderer && python setup.py install && cd ../../..
```

## Verify CUDA

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda)"
```

## Troubleshooting: CUDA Version Mismatch

If the custom rasterizer build fails with:

```
RuntimeError: The detected CUDA version (XX.X) mismatches the version that was used to compile PyTorch (12.8)
```

Use the conda toolkit and force CUDA_HOME:

```bash
conda activate hunyuan2
conda install -y -c nvidia cuda-toolkit=12.8
export CUDA_HOME="${CONDA_PREFIX}"
cd hy3dgen/texgen/custom_rasterizer && python setup.py install && cd ../../..
cd hy3dgen/texgen/differentiable_renderer && python setup.py install && cd ../../..
```

## run_handposed_cutouts.py

This script mirrors Hunyuan3D-2.1 `run_handposed_cutouts` with these differences:

- **Model**: Hunyuan3D-2 (vs Hunyuan3D-2.1)
- **Output**: Standard textured GLB (vs PBR GLB with metallic/roughness maps)
- **Output folder**: `YYYYMMDD_HHMM_hunyuan2` (vs `hunyuan2.1`)

Usage is identical:

```bash
python run_handposed_cutouts.py [--dataset-path PATH] [--output-path PATH] [--scene-sets SET1,SET2] [--scenes S1,S2] [--skip-existing] [--retry-failed] [--low-vram]
```

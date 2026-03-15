#!/usr/bin/env bash
# Setup script for hunyuan2 conda environment with CUDA 12.8.
# Run after: conda activate hunyuan2
#
# Usage:
#   conda env create -f environment-hunyuan2.yml
#   conda activate hunyuan2
#   ./setup_hunyuan2_env.sh

set -e

echo "Installing PyTorch with CUDA 12.8..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

echo "Installing Hunyuan3D-2 requirements..."
pip install -r requirements.txt

echo "Installing hy3dgen package..."
pip install -e .

echo "Installing CUDA 12.8 toolkit (required for building custom extensions; system nvcc may report 13.x)..."
conda install -y -c nvidia cuda-toolkit=12.8

echo "Building custom rasterizer..."
# Force use of conda CUDA toolkit so nvcc version matches PyTorch cu128.
export CUDA_HOME="${CONDA_PREFIX:-}"
cd hy3dgen/texgen/custom_rasterizer
python setup.py install
cd ../../..

echo "Building differentiable renderer..."
export CUDA_HOME="${CONDA_PREFIX:-}"
cd hy3dgen/texgen/differentiable_renderer
python setup.py install
cd ../../..

echo "Done. Verify with: python -c \"import torch; print(torch.cuda.is_available())\""

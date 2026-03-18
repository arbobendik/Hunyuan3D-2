#!/usr/bin/env python3
import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent


def run(command: str) -> None:
    print(f"$ {command}", flush=True)
    subprocess.run(command, shell=True, check=True, cwd=str(ROOT_DIR))


def ensure_conda_env_active() -> None:
    if not os.environ.get("CONDA_PREFIX"):
        raise RuntimeError("No active conda environment found. Run conda activate <env> first.")


def install_conda_toolchain() -> None:
    run("conda install -y -c nvidia cuda-nvcc=12.4 cuda-cudart=12.4 cuda-cudart-dev=12.4 cuda-libraries-dev")
    run("conda install -y -c conda-forge gcc_linux-64=13 gxx_linux-64=13")


def install_python_packages() -> None:
    run(
        f"{sys.executable} -m pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 "
        "--index-url https://download.pytorch.org/whl/cu128"
    )
    run(f"{sys.executable} -m pip install -r {ROOT_DIR / 'requirements.txt'}")


def build_custom_rasterizer() -> None:
    conda_prefix = os.environ["CONDA_PREFIX"]
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    site = f"{conda_prefix}/lib/python{py_ver}/site-packages"
    cccl = f"{conda_prefix}/targets/x86_64-linux/include/cccl"
    rasterizer_dir = ROOT_DIR / "hy3dpaint" / "custom_rasterizer"
    # Create CCCL symlinks (cuda, thrust, cub, nv) so cuda_fp16.h can find <nv/target>.
    links = [
        (f"{cccl}/cuda", f"{conda_prefix}/include/cuda"),
        (f"{cccl}/thrust", f"{conda_prefix}/include/thrust"),
        (f"{cccl}/cub", f"{conda_prefix}/include/cub"),
        (f"{cccl}/nv", f"{conda_prefix}/include/nv"),
    ]
    for src, dst in links:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(src, dst)
    nv_inc = f"{site}/nvidia"
    cpath = ":".join(
        f"{nv_inc}/{p}/include" for p in ("cuda_runtime", "cublas", "cusparse", "cusolver", "cuda_nvrtc", "cudnn")
    )
    libpath = ":".join(
        f"{nv_inc}/{p}/lib" for p in ("cuda_runtime", "cublas", "cusparse", "cusolver", "cudnn")
    )
    command = (
        f"export CUDA_HOME=\"{conda_prefix}\" && "
        f"export PATH=\"{conda_prefix}/bin:$PATH\" && "
        f"export CC=\"{conda_prefix}/bin/x86_64-conda-linux-gnu-gcc\" && "
        f"export CXX=\"{conda_prefix}/bin/x86_64-conda-linux-gnu-g++\" && "
        "export TORCH_CUDA_ARCH_LIST=\"9.0+PTX\" && "
        f"export CPATH=\"{cpath}:$CPATH\" && "
        "export CPLUS_INCLUDE_PATH=\"$CPATH\" && "
        f"export LIBRARY_PATH=\"{libpath}:$LIBRARY_PATH\" && "
        f"cd \"{rasterizer_dir}\" && "
        f"{sys.executable} -m pip install --no-build-isolation -e ."
    )
    run(f"bash -lc '{command}'")


def build_differentiable_renderer() -> None:
    renderer_dir = ROOT_DIR / "hy3dpaint" / "DifferentiableRenderer"
    run(f"bash -lc 'cd \"{renderer_dir}\" && bash compile_mesh_painter.sh'")


def download_realesrgan() -> None:
    ckpt_dir = ROOT_DIR / "hy3dpaint" / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run(
        f"wget -q -O \"{ckpt_dir / 'RealESRGAN_x4plus.pth'}\" "
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Setup runtime dependencies for demo.py.")
    parser.add_argument("--skip-conda-toolchain", action="store_true")
    parser.add_argument("--skip-pip", action="store_true")
    parser.add_argument("--skip-rasterizer", action="store_true")
    parser.add_argument("--skip-renderer", action="store_true")
    parser.add_argument("--skip-ckpt", action="store_true")
    args = parser.parse_args()

    ensure_conda_env_active()

    if not args.skip_conda_toolchain:
        install_conda_toolchain()
    if not args.skip_pip:
        install_python_packages()
    if not args.skip_rasterizer:
        build_custom_rasterizer()
    if not args.skip_renderer:
        build_differentiable_renderer()
    if not args.skip_ckpt:
        download_realesrgan()

    print("Setup complete.", flush=True)
    print(f"Run demo with: {sys.executable} {ROOT_DIR / 'demo.py'}", flush=True)


if __name__ == "__main__":
    main()

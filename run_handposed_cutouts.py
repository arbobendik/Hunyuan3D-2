#!/usr/bin/env python3
"""
Batch process handposed_groundtruth cutouts with Hunyuan3D-2 mesh and texture generation.
Saves textured GLB files to output/YYYYMMDD_HHMM_hunyuan2/<scene_set>/<scene_name>/<stem>.glb

This script is directly comparable to Hunyuan3D-2.1 run_handposed_cutouts, with the only
differences being: (1) the model (Hunyuan3D-2 vs Hunyuan3D-2.1), and (2) Hunyuan3D-2.1
adds PBR materials (metallic, roughness); Hunyuan3D-2 produces standard textured GLB only.
"""

import argparse
import gc
import glob
import os
import sys
from datetime import datetime

OUTPUT_BASE = "/home/bendik/drz-bb8/topogang/thesis/2025_risedibs/output"


def default_output_path():
    """Return output/YYYYMMDD_HHMM_hunyuan2 using current date and time."""
    folder = datetime.now().strftime("%Y%m%d_%H%M_hunyuan2")
    return os.path.join(OUTPUT_BASE, folder)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PIL import Image


# Default scene sets to process.
SCENE_SETS = ["photoreal", "city_stills", "storyboard"]


def load_image_for_shape(cutout_path, rembg):
    """Load cutout image and prepare for shape generation (RGBA, background removed if needed)."""
    image = Image.open(cutout_path)
    if image.mode == "RGB":
        if rembg is None:
            from hy3dgen.rembg import BackgroundRemover
            rembg = BackgroundRemover()
        image = rembg(image)
    image = image.convert("RGBA")
    return image


def collect_cutouts(dataset_path, scene_sets, scenes, output_path=None, only_missing=False):
    """
    Scan dataset and return list of (scene_set, scene_name, cutout_path, stem).
    stem is the filename without extension (e.g. detection_1000).
    If only_missing and output_path are set, include only cutouts without an existing output GLB.
    """
    results = []
    scene_sets = scene_sets or SCENE_SETS
    for scene_set in scene_sets:
        set_path = os.path.join(dataset_path, scene_set)
        if not os.path.isdir(set_path):
            continue
        for scene_name in sorted(os.listdir(set_path)):
            if scenes and scene_name not in scenes:
                continue
            cutouts_dir = os.path.join(set_path, scene_name, "cutouts")
            if not os.path.isdir(cutouts_dir):
                continue
            for cutout_path in sorted(glob.glob(os.path.join(cutouts_dir, "detection_*.png"))):
                stem = os.path.splitext(os.path.basename(cutout_path))[0]
                if only_missing and output_path:
                    glb_path = os.path.join(output_path, scene_set, scene_name, f"{stem}.glb")
                    if os.path.exists(glb_path):
                        continue
                results.append((scene_set, scene_name, cutout_path, stem))
    return results


def process_cutout(
    cutout_path,
    output_glb_path,
    shape_pipeline,
    paint_pipeline,
    rembg,
    cleanup,
    verbose=False,
):
    """Run mesh generation and texture generation for a single cutout. Returns True on success, False on failure."""
    import time
    from hy3dgen.texgen.utils.uv_warp_utils import mesh_uv_wrap

    t0 = time.time()
    image = load_image_for_shape(cutout_path, rembg)
    if verbose:
        print(f"    [load] {time.time() - t0:.1f}s", flush=True)
    t1 = time.time()
    mesh = shape_pipeline(image=image)[0]
    if verbose:
        print(f"    [shape] {time.time() - t1:.1f}s", flush=True)
    t2 = time.time()
    mesh = mesh_uv_wrap(mesh)
    if verbose:
        print(f"    [xatlas] {time.time() - t2:.1f}s", flush=True)
    t3 = time.time()
    textured_mesh = paint_pipeline(mesh, image=cutout_path, skip_uv_wrap=True)
    if verbose:
        print(f"    [paint] {time.time() - t3:.1f}s", flush=True)
    textured_mesh.export(output_glb_path)
    if cleanup:
        pass
    if verbose:
        print(f"    [total] {time.time() - t0:.1f}s", flush=True)
    return os.path.exists(output_glb_path)


def main():
    parser = argparse.ArgumentParser(
        description="Batch process handposed_groundtruth cutouts with Hunyuan3D-2 mesh and texture generation."
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="/home/bendik/drz-bb8/topogang/thesis/2025_risedibs/datasets/handposed_groundtruth",
        help="Path to handposed_groundtruth dataset root.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help=f"Base path for output GLB files. Default: {OUTPUT_BASE}/YYYYMMDD_HHMM_hunyuan2",
    )
    parser.add_argument(
        "--scene-sets",
        type=str,
        default=None,
        help="Comma separated scene sets to process (default: photoreal,city_stills,storyboard).",
    )
    parser.add_argument(
        "--scenes",
        type=str,
        default=None,
        help="Comma separated scene names to process (default: all scenes).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip cutouts that already have a GLB in the output folder.",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Reserved for future use; Hunyuan3D-2 does not create intermediate OBJ/MTL files.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Only process cutouts that do not yet have an output GLB (no file dependency).",
    )
    parser.add_argument(
        "--low-vram",
        action="store_true",
        help="Empty CUDA cache and run gc between cutouts to reduce OOM. Also try PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-step timings (load, shape, paint) to locate hangs.",
    )
    args = parser.parse_args()

    if args.output_path is None:
        args.output_path = default_output_path()
    print(f"Output path: {args.output_path}")

    scene_sets = [s.strip() for s in args.scene_sets.split(",")] if args.scene_sets else None
    scenes = [s.strip() for s in args.scenes.split(",")] if args.scenes else None

    cutouts = collect_cutouts(
        args.dataset_path,
        scene_sets,
        scenes,
        output_path=args.output_path if args.retry_failed else None,
        only_missing=args.retry_failed,
    )
    if not cutouts:
        if args.retry_failed:
            print("No cutouts missing output GLB (all succeeded or already processed).")
        else:
            print("No cutouts found.")
        return
    if args.retry_failed:
        print(f"Retrying {len(cutouts)} cutouts without output GLB.")

    from hy3dgen.rembg import BackgroundRemover
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.texgen import Hunyuan3DPaintPipeline

    print(f"Processing {len(cutouts)} cutouts.")
    print("Loading models (shape + paint)...")
    shape_pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2")
    paint_pipeline = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
    rembg = BackgroundRemover()
    print("Models loaded.")

    done = 0
    failed = []
    for i, (scene_set, scene_name, cutout_path, stem) in enumerate(cutouts):
        scene_output_dir = os.path.join(args.output_path, scene_set, scene_name)
        os.makedirs(scene_output_dir, exist_ok=True)
        output_glb_path = os.path.join(scene_output_dir, f"{stem}.glb")

        if args.skip_existing and os.path.exists(output_glb_path):
            print(f"[{i + 1}/{len(cutouts)}] Skipping (exists): {scene_set}/{scene_name}/{stem}")
            done += 1
            continue

        print(f"[{i + 1}/{len(cutouts)}] Processing: {scene_set}/{scene_name}/{stem}")
        try:
            ok = process_cutout(
                cutout_path=cutout_path,
                output_glb_path=output_glb_path,
                shape_pipeline=shape_pipeline,
                paint_pipeline=paint_pipeline,
                rembg=rembg,
                cleanup=args.cleanup,
                verbose=args.verbose,
            )
            if ok:
                done += 1
                print(f"  -> {output_glb_path}")
            else:
                failed.append((cutout_path, "GLB not created"))
        except Exception as e:
            failed.append((cutout_path, str(e)))
            print(f"  ERROR: {e}")
        finally:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if args.low_vram:
                    gc.collect()
            except Exception:
                pass

    print(f"\nDone: {done}/{len(cutouts)} succeeded.")
    if failed:
        print(f"Failed ({len(failed)}):")
        for path, msg in failed:
            print(f"  {path}: {msg}")
        print("Run with --retry-failed to retry only cutouts without output GLB.")


if __name__ == "__main__":
    main()

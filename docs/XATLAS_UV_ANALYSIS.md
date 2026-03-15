# xatlas UV Unwrapping: Investigation Summary

## What Hunyuan3D-2 and Hunyuan3D-2.1 Use

Both projects use **identical** UV unwrapping code:

- **Hunyuan3D-2**: `hy3dgen/texgen/utils/uv_warp_utils.py` → `xatlas.parametrize()`
- **Hunyuan3D-2.1**: `hy3dpaint/utils/uvwrap_utils.py` → `xatlas.parametrize()`

The implementation is the same in both. xatlas uses a chart-based algorithm derived from thekla_atlas (used in The Witness).

## Requirement: Identical Output

You specified that any alternative must be **functionally equivalent** and produce **identical output**. That constraint rules out all other UV unwrapping methods.

## Alternatives Investigated (All Produce Different Output)

| Library / Method | Algorithm | Output vs xatlas |
|------------------|-----------|------------------|
| LSCM (libigl, lscm-python) | Least-squares conformal | Different UV coordinates |
| Trivial per-triangle (PyMeshLab) | Per-face planar | Different layout |
| Microsoft UVAtlas (pyatlas) | Proprietary | Different |
| ARAP, Harmonic, etc. | Various | Different |

Every alternative algorithm yields different chart boundaries, parameterization, and packing, so UV coordinates differ.

## Conclusion: No Drop-in Alternative

There is **no** alternative that produces identical output. The only way to preserve bit-identical results is to keep using xatlas.

## Practical Speedups (Without Changing Output)

### 1. Build xatlas from source with optimizations

The default pip wheel may not use the most aggressive compiler flags. Building from source with `-O3` and `-march=native` can give roughly 10–30% speedup on xatlas.

Use `scripts/build_xatlas_optimized.sh` or:

```bash
pip uninstall xatlas -y
CFLAGS="-O3 -march=native" CXXFLAGS="-O3 -march=native" pip install xatlas --no-binary xatlas
```

### 2. Ensure Release build (not Debug)

If you build xatlas yourself, use a Release build. Debug builds are usually much slower.

### 3. Hardware

xatlas is CPU-bound. Using a faster CPU or more cores (where xatlas uses them) will improve performance.

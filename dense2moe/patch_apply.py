"""Apply ``fmoe_trained.layer*.safetensors`` patches back into a checkpoint.

``dense2moe.train --export-dir`` writes only the tensors it touched, under their
original names.  This module merges those tensors into the shard files that
already hold them, leaving everything else byte-identical, and reports any
patch tensor that found no home (a mismatch that would otherwise be silent).
"""

from __future__ import annotations

import glob
import os

import numpy as np

from . import st_io, surgery


def load_patches(patch_dir: str) -> dict:
    """{tensor name: (array, dtype)} from every patch file in a directory."""
    out: dict = {}
    files = sorted(glob.glob(os.path.join(str(patch_dir), "fmoe_trained.layer*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no fmoe_trained.layer*.safetensors in {patch_dir}")
    for path in files:
        sh = st_io.Shard(path)
        for name in sh.meta:
            out[name] = (np.asarray(sh.get(name)), sh.dtype(name))
    return out


def apply_patches(dir_: str, patch_dir: str) -> dict:
    """Rewrite the shards of `dir_` in place with the tensors from `patch_dir`."""
    patches = load_patches(patch_dir)
    files, ordered, shards = surgery.discover(str(dir_))
    applied = 0
    touched_files = []
    seen = set()
    for f in files:
        sh = shards[f]
        names = [n for n in ordered[f] if n in patches]
        if not names:
            continue
        out = {}
        for name in ordered[f]:
            if name in patches:
                arr, dtype = patches[name]
                out[name] = (np.asarray(arr), dtype)
                applied += 1
                seen.add(name)
            else:
                out[name] = (np.asarray(sh.get(name)), sh.dtype(name))
        path = os.path.join(str(dir_), os.path.basename(f))
        tmp = path + ".new"
        st_io.write_file(tmp, out, metadata=sh.metadata)
        os.replace(tmp, path)
        touched_files.append(os.path.basename(f))
    missing = sorted(set(patches) - seen)
    return {
        "applied": applied,
        "files": touched_files,
        "unmatched_patches": missing,
        "patch_tensors": len(patches),
    }


def format_report(res: dict) -> str:
    lines = [f"applied {res['applied']} tensor(s) from {res['patch_tensors']} "
             f"patch tensors into {len(res['files'])} shard(s)"]
    if res["unmatched_patches"]:
        lines.append(f"  WARNING: {len(res['unmatched_patches'])} patch tensor(s) "
                     f"had no destination, e.g. {res['unmatched_patches'][:3]}")
    else:
        lines.append("  every patch tensor replaced an existing tensor")
    return "\n".join(lines)

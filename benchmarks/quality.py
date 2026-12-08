import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def quality(reference, candidate):
    a, b = (trimesh.load(path, force="mesh", process=True) for path in (reference, candidate))
    if min(len(a.faces), len(b.faces)) == 0 or not all(np.isfinite(m.vertices).all() for m in (a, b)):
        raise ValueError("Meshes must be nonempty and finite")
    points = [trimesh.sample.sample_surface(mesh, 10000, seed=42)[0] for mesh in (a, b)]
    radius = float(np.linalg.norm(a.extents))
    if radius <= 0.0:
        raise ValueError("Reference mesh bounds are degenerate")
    ab = cKDTree(points[1]).query(points[0])[0] / radius
    ba = cKDTree(points[0]).query(points[1])[0] / radius
    precision, recall = float((ba < .02).mean()), float((ab < .02).mean())
    return {"normalized_symmetric_surface_distance": float((ab.mean() + ba.mean()) / 2),
            "surface_f_score_at_2pct": 2 * precision * recall / max(precision + recall, 1e-9),
            "candidate_watertight": bool(b.is_watertight), "candidate_faces": len(b.faces),
            "candidate_extent": b.extents.tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = {str(path): quality(args.reference, path) for path in args.candidates}
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

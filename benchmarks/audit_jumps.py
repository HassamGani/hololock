import argparse
import csv
from collections import Counter
from pathlib import Path

from run_benchmarks import ROOT, SCROLLS, load_scroll, np
from scipy.spatial import cKDTree

from hololock.stage1_crest import compute_stage1_features, extract_crest_surfels
from hololock.stage2_holonomy import build_surfel_graph, solve_hololock_stage2


def audit(scroll, cache, output_dir):
    ct, m7, umb, lo, _, gt, _, wraps, _ = load_scroll(scroll, cache)
    features = compute_stage1_features(ct, m7, umb, lo)
    sf = extract_crest_surfels(features, cell_stride=6, prob_thresh=.24)
    graph = build_surfel_graph(sf, features["prob"], features["ct_smooth"])
    original = solve_hololock_stage2(sf, graph)
    current = solve_hololock_stage2(sf, graph, features=features)
    pos, normal, fiber = sf["pos"], sf["normal"], sf["fiber_dir"]
    step = max(1, len(gt) // 60000)
    d, nearest = cKDTree(gt[::step]).query(pos, distance_upper_bound=4.)
    label = np.full(len(pos), -1, np.int32)
    matched = np.isfinite(d)
    label[matched] = wraps[::step][nearest[matched]]

    for tag, result in [("b4c006c", original), ("WaveB", current)]:
        sid = result["sheet_id"]
        active = matched & (sid >= 0)
        counts = np.zeros((sid.max() + 1, wraps.max() + 1), int)
        np.add.at(counts, (sid[active], label[active]), 1)
        totals = counts.sum(1)
        errors = np.where(totals >= 8, totals - counts.max(1), 0)
        print(scroll, tag, "minority / matched", errors.sum(), active.sum(),
              "by chart", {int(i): int(errors[i]) for i in np.argsort(-errors) if errors[i]})
        u, v = result["edge_u"], result["edge_v"]
        valid = active[u] & active[v] & (sid[u] == sid[v])
        u, v = u[valid], v[valid]
        cross = label[u] != label[v]
        print("crossing / matched links", cross.sum(), len(u))
        values = dict(normal_cos=(normal[u] * normal[v]).sum(1),
                      offset=abs(((normal[u] + normal[v]) * (pos[u] - pos[v])).sum(1)) / 2,
                      fiber_cos=abs((fiber[u] * fiber[v]).sum(1)), risk_u=sf["junction_risk"][u])
        for mask in (cross, ~cross):
            if mask.any():
                print("crossing" if mask is cross else "other",
                      {key: round(float(np.median(val[mask])), 4) for key, val in values.items()})
        after = current["sheet_id"]
        outcomes = Counter()
        with (output_dir / f"{scroll}_{tag}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["chart", "u", "v", "wrap_u", "wrap_v", "x_u", "y_u", "z_u",
                             "x_v", "y_v", "z_v", *values, "wave_b_assignment"])
            for i in np.flatnonzero(cross):
                a, b = u[i], v[i]
                status = "same" if after[a] == after[b] else "split"
                if min(after[a], after[b]) < 0:
                    status = "excluded"
                outcomes[status] += 1
                writer.writerow([sid[a], a, b, label[a], label[b], *(pos[a] + lo), *(pos[b] + lo),
                                 *(val[i] for val in values.values()), status])
        print("Wave B endpoints", dict(outcomes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "data" / "cache")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for sc in SCROLLS:
        audit(sc, args.cache, args.output_dir)

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from . import hololock_core


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _compact(labels, minimum):
    sizes = np.bincount(labels[labels >= 0])
    order = np.argsort(-sizes, kind="stable")
    order = order[sizes[order] >= minimum]
    ids = np.full(len(sizes) + 1, -1, np.int32)
    ids[order] = np.arange(len(order))
    return ids[labels]


def _bridge_support(pos, normal, fiber, risk, u, v, prob, ct):
    d = pos[v] - pos[u]
    length = np.linalg.norm(d, axis=1)
    avg = (normal[u] + normal[v]) * .5
    bend = np.linalg.norm(normal[u] - normal[v], axis=1)
    residual = np.abs(_dot(d, avg))
    align = np.abs(_dot(fiber[u], fiber[v]))
    ok = ((length <= 18) & (length > 2) & (bend < np.minimum(.35, .035 * length))
          & (residual < np.minimum(1.6, .16 * length)) & (align > .70)
          & (np.maximum(risk[u], risk[v]) < .35))
    j = np.flatnonzero(ok)
    if not len(j):
        return j
    # Sample the quadratic continuation implied by both endpoint normals.
    t = np.array([.2, .4, .6, .8], np.float32)[None, :, None]
    a, b = u[j], v[j]
    n = avg[j]
    sag = .5 * _dot(d[j], normal[b] - normal[a])
    path = pos[a, None] + t * d[j, None] + t * (1 - t) * (sag[:, None] * n)[:, None]
    q = path.reshape(-1, 3)
    rays = np.repeat(n, 4, axis=0)
    mask = hololock_core.sample_rays(prob, q, rays, [[0]]).reshape(-1, 4)
    profile = hololock_core.sample_rays(ct, q, rays, [[-3, 0, 3]]).reshape(-1, 4, 3)
    ridge = profile[:, :, 1]
    shoulder = .5 * (profile[:, :, 0] + profile[:, :, 2])
    return j[(ridge.mean(1) > shoulder.mean(1)) & (ridge.min(1) > .65 * ridge.mean(1))
             & ((mask > .15) | (ridge > shoulder)).all(1)]


def stitch_charts(surfels, chart, winding, prob, ct, cut_u, cut_v):
    pos, normal, fiber, risk = (surfels[k] for k in ("pos", "normal", "fiber_dir", "junction_risk"))
    count = int(chart.max(initial=-1)) + 1
    parent = list(range(count))
    size = np.bincount(chart[chart >= 0], minlength=count)
    axes = np.zeros((count, 3))
    active = chart >= 0
    if count:
        levels = np.empty(count, winding.dtype)
        levels[chart[active]] = winding[active]
        if not np.array_equal(levels[chart[active]], winding[active]):
            raise ValueError("Mixed winding in a chart")
    np.add.at(axes, chart[active], normal[active])
    conflicts = [set() for _ in range(count)]

    def block(u, v):
        a, b = chart[u], chart[v]
        valid = (a != b) & (a >= 0) & (b >= 0)
        for key in np.unique(a[valid].astype(np.int64) * count + b[valid]).tolist():
            i, j = divmod(key, count)
            conflicts[i].add(j)
            conflicts[j].add(i)

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    block(cut_u, cut_v)
    candidates = []
    collisions, (u, v) = hololock_core.seam_pairs(pos, normal, chart, winding)
    block(*collisions)
    good = _bridge_support(pos, normal, fiber, risk, u, v, prob, ct)
    seams = {}
    for a, b in zip(u[good].tolist(), v[good].tolist()):
        if chart[a] > chart[b]:
            a, b = b, a
        i, j = int(chart[a]), int(chart[b])
        if j not in conflicts[i]:
            seams.setdefault((i, j), []).append((a, b))
    for (i, j), pairs in seams.items():
        if len(pairs) < 2:
            continue
        a, b = np.array(pairs).T
        distances = np.linalg.norm(pos[a] - pos[b], axis=1)
        k = distances.argmin()
        spread = np.minimum(np.linalg.norm(pos[a] - pos[a[k]], axis=1),
                            np.linalg.norm(pos[b] - pos[b[k]], axis=1))
        if spread.max() >= 5:
            candidates.append((-len(a), i, j, a[k], b[k], a[spread.argmax()], b[spread.argmax()]))

    links = []
    for _, i, j, a, b, c, d in sorted(candidates):
        i, j = root(i), root(j)
        if i == j or j in conflicts[i]:
            continue
        if np.linalg.norm(axes[i] + axes[j]) < .92 * (size[i] + size[j]):
            continue
        if size[i] < size[j]:
            i, j = j, i
        parent[j] = i
        size[i] += size[j]
        axes[i] += axes[j]
        for other in conflicts[j]:
            conflicts[other].remove(j)
            conflicts[other].add(i)
            conflicts[i].add(other)
        links.extend(((a, b), (c, d)))
    roots = np.array([root(i) for i in range(count)] + [-1], np.int32)
    return roots[chart], np.asarray(links, np.int32).reshape(-1, 2).T


def link_strength(surfels, a, b, weights):
    pos, n, fiber, coh, risk = (surfels[k] for k in (
        "pos", "normal", "fiber_dir", "fiber_coh", "junction_risk"))
    d = pos[a] - pos[b]
    bend = 2 * (1 - _dot(n[a], n[b])) / (_dot(d, d) + 9)
    offset = .5 * _dot(n[a] + n[b], d)
    discord = np.sqrt(coh[a] * coh[b]) * (1 - abs(_dot(fiber[a], fiber[b])))
    cost = 50 * bend + .25 * offset**2 + risk[a] + risk[b] + .6 * discord
    return weights * np.exp(-cost)


def grow(seeds, u, v, strength):
    if not len(u) or not (seeds >= 0).any():
        return seeds
    adjacency = coo_matrix((.4 / (.01 + strength), (u, v)), shape=(len(seeds), len(seeds)))
    dist, _, src = dijkstra(adjacency.tocsr(), directed=False, indices=np.flatnonzero(seeds >= 0),
                            min_only=True, limit=5., return_predecessors=True)
    out = seeds.copy()
    reached = np.isfinite(dist)
    out[reached] = seeds[src[reached]]
    return out


def precision_partition(surfels, chart, u, v, strength, minimum, seed_size):
    pos, n, risk, theta = (surfels[k] for k in ("pos", "normal", "junction_risk", "theta"))
    mean_risk = np.bincount(chart + 1, risk) / np.maximum(1, np.bincount(chart + 1))
    axes = np.zeros((len(mean_risk), 3))
    np.add.at(axes, chart + 1, n)
    coherence = np.linalg.norm(axes, axis=1) / np.maximum(1, np.bincount(chart + 1))
    high = (chart >= 0) & (mean_risk[chart + 1] > .04) & (coherence[chart + 1] < .99)
    local = high[u] & (chart[u] == chart[v])
    out = chart.copy()
    if local.any():
        a, b = u[local], v[local]
        seeds = hololock_core.partition_charts(
            pos, n, np.where(high, chart, -1), a, b, strength[local], seed_size, .99)
        # Bounded multi-source growth cannot cross an earlier cut or join two cores.
        grown = grow(seeds, a, b, strength[local])
        out[high] = -1
        out[grown >= 0] = grown[grown >= 0] + chart.max() + 1

    # Bound azimuthal foreshortening in a flat chart. Split off the flanks
    # when both the radial frame and the measured surface normals turn.
    stride = int(out.max(initial=-1)) + 1
    for i in np.flatnonzero(np.bincount(out + 1)[1:] >= 2 * minimum):
        g = np.flatnonzero(out == i)
        t = theta[g]
        if np.std(t) <= .20:
            continue
        mid = .5 * (t.min() + t.max())
        if np.linalg.norm(n[g].mean(0)) < .97:
            out[g] += np.searchsorted([mid - np.pi / 12, mid + np.pi / 12], t) * stride
        else:
            out[g] += (t >= np.median(t)) * stride
    selected = (out[u] >= 0) & (out[u] == out[v])
    labels = hololock_core.components(len(chart), u, v, selected)
    return _compact(np.where(out >= 0, labels, -1), minimum)


def continue_charts(surfels, chart, winding, u, v, strength, cut_u, cut_v):
    orphan = chart < 0
    fringe = (orphan[u] | orphan[v]) & (winding[u] == winding[v]) & (strength >= .08)
    a, b = u[fringe], v[fringe]
    pos, n = surfels["pos"], surfels["normal"]
    delta = pos[b] - pos[a]
    offset = abs(_dot(delta, n[a] + n[b])) * .5
    ok = (_dot(n[a], n[b]) >= .97) & (offset <= np.minimum(1.2, .16 * np.linalg.norm(delta, axis=1)))
    a, b = a[ok], b[ok]
    if not np.any(orphan[a] != orphan[b]):
        return chart

    # Decide once per connected orphan region, before any assignments can seed others.
    region = hololock_core.components(len(chart), a, b, orphan[a] & orphan[b])
    boundary = orphan[a] != orphan[b]
    edge_region = region[np.where(orphan[a], a, b)[boundary]]
    target = np.maximum(chart[a], chart[b])[boundary]
    low = np.full(len(chart), len(chart), np.int32)
    high = np.full(len(chart), -1, np.int32)
    np.minimum.at(low, edge_region, target)
    np.maximum.at(high, edge_region, target)
    unique = low == high
    proposal = np.where(orphan & unique[region], high[region], chart)

    # Test the entire proposed footprint, including simultaneous attachments.
    added = orphan & (proposal >= 0)
    separate = proposal.copy()
    separate[added] = np.arange(added.sum()) + chart.max() + 1
    (i, j), _ = hololock_core.seam_pairs(pos, n, separate, winding)
    i, j = np.r_[i, cut_u], np.r_[j, cut_v]
    conflict = (proposal[i] >= 0) & (proposal[i] == proposal[j])
    unique[region[i[conflict]]] = False
    unique[region[j[conflict]]] = False
    return np.where(orphan & unique[region], high[region], chart)


def ct_bridge_edges(
    surfels,
    graph,
    ct_smooth,
    d_min: float = 11.5,
    d_max: float = 22.0,
    ncos_min: float = 0.93,
    oop_max: float = 1.5,
    risk_max: float = 0.25,
    align_min: float = 0.75,
    weight_scale: float = 0.35,
):
    """Connect distinct raw sheet components across small cracks with CT ridge verification."""
    from scipy.spatial import cKDTree

    pos, nrm, fiber, risk = (surfels[k] for k in ("pos", "normal", "fiber_dir", "junction_risk"))
    n = len(pos)
    if n < 2:
        return graph
    comp = hololock_core.components(n, graph["u"], graph["v"], graph["kind"] == 0)
    pairs = cKDTree(pos).query_pairs(r=float(d_max), output_type="ndarray")
    if not len(pairs):
        return graph
    a, b = pairs[:, 0], pairs[:, 1]
    diff_c = comp[a] != comp[b]
    a, b = a[diff_c], b[diff_c]
    if not len(a):
        return graph

    d = pos[b] - pos[a]
    dist = np.linalg.norm(d, axis=1)
    avg = 0.5 * (nrm[a] + nrm[b])
    na = avg / (np.linalg.norm(avg, axis=1, keepdims=True) + 1e-9)
    oop = np.abs(_dot(d, na))
    ncos = _dot(nrm[a], nrm[b])
    align = np.abs(_dot(fiber[a], fiber[b]))
    max_risk = np.maximum(risk[a], risk[b])
    ok = (
        (dist >= d_min)
        & (dist <= d_max)
        & (ncos >= ncos_min)
        & (oop <= np.minimum(oop_max, 0.14 * dist))
        & (max_risk <= risk_max)
        & (align >= align_min)
    )
    a, b, d, na, oop = a[ok], b[ok], d[ok], na[ok], oop[ok]
    if not len(a):
        return graph

    t = np.array([0.2, 0.4, 0.6, 0.8], np.float32)[None, :, None]
    sag = 0.5 * _dot(d, nrm[b] - nrm[a])
    q = (pos[a, None] + t * d[:, None] + t * (1.0 - t) * (sag[:, None] * na)[:, None]).reshape(-1, 3)
    rays = np.repeat(na, 4, axis=0)
    prof = hololock_core.sample_rays(ct_smooth, q, rays, [[-3, 0, 3]]).reshape(-1, 4, 3)
    ridge = prof[:, :, 1]
    shoulder = 0.5 * (prof[:, :, 0] + prof[:, :, 2])
    good = (ridge.mean(1) > shoulder.mean(1)) & (ridge.min(1) > 0.65 * ridge.mean(1))
    a, b, oop = a[good].astype(np.int32), b[good].astype(np.int32), oop[good]
    if not len(a):
        return graph

    existing = set((graph["u"].astype(np.int64) * n + graph["v"]).tolist())
    keep = np.array(
        [
            (int(x) * n + int(y)) not in existing and (int(y) * n + int(x)) not in existing
            for x, y in zip(a.tolist(), b.tolist())
        ],
        dtype=bool,
    )
    if not keep.any():
        return graph
    a, b, oop = a[keep], b[keep], oop[keep]
    w_new = (float(weight_scale) * np.exp(-0.5 * (oop / 1.2) ** 2)).astype(np.float32)
    return {
        "u": np.r_[graph["u"], a],
        "v": np.r_[graph["v"], b],
        "k": np.r_[graph["k"], np.zeros(len(a), dtype=np.int32)],
        "w": np.r_[graph["w"], w_new],
        "kind": np.r_[graph["kind"], np.zeros(len(a), dtype=np.uint8)],
    }


def defrag_charts(
    surfels,
    chart,
    winding,
    prob,
    ct_smooth,
    cut_u,
    cut_v,
    d_max: float = 22.0,
    ncos_min: float = 0.92,
    oop_max: float = 1.6,
    min_links: int = 2,
    spread_min: float = 3.0,
    max_minor: int = 64,
    align_min: float = 0.65,
    risk_max: float = 0.35,
    prob_min: float = 0.12,
    axes_min: float = 0.90,
):
    """Post-continuation same-winding chart defragmentation via safe bridge merging.

    Enforces strict winding equality, zero crossed cut edges, tight normal/tangent/fiber
    continuity, quadratic CT ridge & probability support across the gap, global normal
    coherence, and transitive collision/foldover exclusion.
    Returns (merged_chart, (link_u, link_v), num_merges).
    """
    from scipy.spatial import cKDTree

    pos, nrm, fiber, risk = (surfels[k] for k in ("pos", "normal", "fiber_dir", "junction_risk"))
    chart = np.asarray(chart, dtype=np.int32)
    winding = np.asarray(winding, dtype=np.int32)
    empty_links = np.empty((2, 0), dtype=np.int32)
    count = int(chart.max(initial=-1)) + 1
    if count <= 1:
        return chart.copy(), empty_links, 0

    active = chart >= 0
    levels = np.empty(count, dtype=winding.dtype)
    levels[chart[active]] = winding[active]
    if not np.array_equal(levels[chart[active]], winding[active]):
        raise ValueError("Mixed winding in a chart")

    sizes = np.bincount(chart[active], minlength=count)
    axes = np.zeros((count, 3), dtype=np.float64)
    np.add.at(axes, chart[active], nrm[active])
    conflicts: list[set[int]] = [set() for _ in range(count)]

    cu_arr = np.asarray(cut_u, dtype=np.int32)
    cv_arr = np.asarray(cut_v, dtype=np.int32)
    if len(cu_arr):
        ca_s, cb_s = chart[cu_arr], chart[cv_arr]
        ok_c = (ca_s != cb_s) & (ca_s >= 0) & (cb_s >= 0)
        for key in np.unique(ca_s[ok_c].astype(np.int64) * count + cb_s[ok_c]).tolist():
            i, j = divmod(key, count)
            conflicts[i].add(j)
            conflicts[j].add(i)

    act_idx = np.nonzero(active)[0]
    pairs = cKDTree(pos[active]).query_pairs(r=float(max(28.0, d_max)), output_type="ndarray")
    if not len(pairs):
        return chart.copy(), empty_links, 0

    aa, bb = act_idx[pairs[:, 0]], act_idx[pairs[:, 1]]
    same_w_diff_c = (chart[aa] != chart[bb]) & (winding[aa] == winding[bb])
    aa, bb = aa[same_w_diff_c], bb[same_w_diff_c]
    if not len(aa):
        return chart.copy(), empty_links, 0

    diff = pos[bb] - pos[aa]
    d2 = np.sum(diff * diff, axis=1)
    dist = np.sqrt(d2) + 1e-9
    rad = np.maximum(np.abs(_dot(diff, nrm[aa])), np.abs(_dot(diff, nrm[bb])))
    is_conf = ((rad > 3.5) & (rad * rad > 0.55 * d2) & (d2 <= 28.0 * 28.0)) | (d2 < 4.0)
    if is_conf.any():
        sa_c, sb_c = chart[aa[is_conf]], chart[bb[is_conf]]
        for key in np.unique(sa_c.astype(np.int64) * count + sb_c).tolist():
            i, j = divmod(key, count)
            conflicts[i].add(j)
            conflicts[j].add(i)

    avg = 0.5 * (nrm[aa] + nrm[bb])
    oop = np.abs(_dot(diff, avg))
    ncos = _dot(nrm[aa], nrm[bb])
    align = np.abs(_dot(fiber[aa], fiber[bb]))
    max_risk = np.maximum(risk[aa], risk[bb])
    ok = (
        (dist <= d_max)
        & (dist > 2.0)
        & (ncos >= ncos_min)
        & (oop <= np.minimum(oop_max, 0.16 * dist))
        & (align >= align_min)
        & (max_risk <= risk_max)
    )
    ca, cb = aa[ok], bb[ok]
    if not len(ca):
        return chart.copy(), empty_links, 0

    t = np.array([0.2, 0.4, 0.6, 0.8], np.float32)[None, :, None]
    na = avg[ok]
    na = na / (np.linalg.norm(na, axis=1, keepdims=True) + 1e-9)
    sag = 0.5 * _dot(diff[ok], nrm[cb] - nrm[ca])
    q = (pos[ca, None] + t * diff[ok, None] + t * (1.0 - t) * (sag[:, None] * na)[:, None]).reshape(-1, 3)
    rays = np.repeat(na, 4, axis=0)
    prof = hololock_core.sample_rays(ct_smooth, q, rays, [[-3, 0, 3]]).reshape(-1, 4, 3)
    ridge = prof[:, :, 1]
    shoulder = 0.5 * (prof[:, :, 0] + prof[:, :, 2])
    good = (ridge.mean(1) > shoulder.mean(1)) & (ridge.min(1) > 0.65 * ridge.mean(1))
    if prob_min > 0:
        mask = hololock_core.sample_rays(prob, q, rays, [[0]]).reshape(-1, 4)
        good &= (mask > prob_min).all(1)
    ca, cb = ca[good], cb[good]
    if not len(ca):
        return chart.copy(), empty_links, 0

    seams: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for x, y in zip(ca.tolist(), cb.tolist()):
        i, j = int(chart[x]), int(chart[y])
        if i > j:
            i, j = j, i
            x, y = y, x
        if j not in conflicts[i]:
            seams.setdefault((i, j), []).append((x, y))

    candidates = []
    for (i, j), prs in seams.items():
        if len(prs) < min_links:
            continue
        xa, xb = np.array(prs, dtype=np.int32).T
        dists = np.linalg.norm(pos[xa] - pos[xb], axis=1)
        k = int(dists.argmin())
        if spread_min > 0:
            spread = np.minimum(
                np.linalg.norm(pos[xa] - pos[xa[k]], axis=1),
                np.linalg.norm(pos[xb] - pos[xb[k]], axis=1),
            )
            if float(spread.max()) < spread_min:
                continue
            k2 = int(spread.argmax())
            pair_list = [(int(xa[k]), int(xb[k])), (int(xa[k2]), int(xb[k2]))]
        else:
            pair_list = [(int(xa[k]), int(xb[k]))]
        candidates.append((-len(prs), i, j, pair_list))
    candidates.sort()

    parent = list(range(count))
    sz = sizes.copy()
    ax = axes.copy()

    def root(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    links: list[tuple[int, int]] = []
    merges = 0
    for _, i, j, pair_list in candidates:
        ri, rj = root(i), root(j)
        if ri == rj or rj in conflicts[ri]:
            continue
        if min(int(sz[ri]), int(sz[rj])) > max_minor:
            continue
        if axes_min > 0 and np.linalg.norm(ax[ri] + ax[rj]) < axes_min * (sz[ri] + sz[rj]):
            continue
        if sz[ri] < sz[rj]:
            ri, rj = rj, ri
        parent[rj] = ri
        sz[ri] += sz[rj]
        ax[ri] += ax[rj]
        for other in conflicts[rj]:
            conflicts[other].remove(rj)
            conflicts[other].add(ri)
            conflicts[ri].add(other)
        links.extend(pair_list)
        merges += 1

    roots = np.array([root(i) for i in range(count)] + [-1], dtype=np.int32)
    merged = roots[chart]
    link_arr = np.asarray(links, dtype=np.int32).reshape(-1, 2).T if links else empty_links
    return merged, link_arr, merges

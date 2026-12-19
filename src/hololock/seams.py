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

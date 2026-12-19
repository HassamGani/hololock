// HoloLock C++20 Core: Discrete Cycle Holonomy, Iterative Defect Cutting, and
// Exact Dinic Minimum-Cut L1 Integer Winding Solver.
// MIT License. Max 4 threads.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

#include "crest.hpp"
#include "charts.hpp"
#include "mesh.hpp"
#include "graph.hpp"
#include "flatten.hpp"

namespace py = pybind11;

namespace {

// ---------- Dinic max-flow (fast, exact, integer/int64 capacities) ----------
struct DinicEdge {
    int to;
    int rev;
    int64_t cap;
};

class Dinic {
public:
    explicit Dinic(int n) : adj_(n), level_(n), it_(n), queue_(n) {}

    void reserve(int node, int count) { adj_[node].reserve(count); }

    void add_edge(int u, int v, int64_t cap, int64_t back = 0) {
        if (cap <= 0) return;
        DinicEdge a{v, static_cast<int>(adj_[v].size()), cap};
        DinicEdge b{u, static_cast<int>(adj_[u].size()), back};
        adj_[u].push_back(a);
        adj_[v].push_back(b);
    }

    int64_t max_flow(int s, int t) {
        int64_t flow = 0;
        constexpr int64_t INF = std::numeric_limits<int64_t>::max() / 4;
        while (bfs(s, t)) {
            std::fill(it_.begin(), it_.end(), 0);
            while (int64_t pushed = dfs(s, t, INF)) {
                flow += pushed;
            }
        }
        return flow;
    }

    std::vector<uint8_t> source_side() const {
        // The terminating BFS has visited the entire residual source side.
        std::vector<uint8_t> vis(level_.size());
        for (size_t i = 0; i < vis.size(); ++i) vis[i] = level_[i] >= 0;
        return vis;
    }

private:
    bool bfs(int s, int t) {
        std::fill(level_.begin(), level_.end(), -1);
        level_[s] = 0;
        int end = 0;
        queue_[end++] = s;
        for (int start = 0; start < end; ++start) {
            int u = queue_[start];
            for (const auto& e : adj_[u]) {
                if (e.cap > 0 && level_[e.to] < 0) {
                    level_[e.to] = level_[u] + 1;
                    if (e.to == t) return true;
                    queue_[end++] = e.to;
                }
            }
        }
        return false;
    }

    int64_t dfs(int u, int t, int64_t pushed) {
        if (u == t || pushed == 0) return pushed;
        for (int& cid = it_[u]; cid < static_cast<int>(adj_[u].size()); ++cid) {
            auto& e = adj_[u][cid];
            if (e.cap > 0 && level_[e.to] == level_[u] + 1) {
                int64_t tr = dfs(e.to, t, std::min(pushed, e.cap));
                if (tr > 0) {
                    e.cap -= tr;
                    adj_[e.to][e.rev].cap += tr;
                    return tr;
                }
            }
        }
        level_[u] = -1;
        return 0;
    }

    std::vector<std::vector<DinicEdge>> adj_;
    std::vector<int> level_;
    std::vector<int> it_, queue_;
};

py::tuple decouple_necks(
    const graph::Array<float>& positions, const graph::Array<float>& normals,
    const graph::Array<int32_t>& edge_u, const graph::Array<int32_t>& edge_v,
    const graph::Array<float>& caps, const graph::Array<bool>& merge,
    int max_rounds, int min_patch_size
) {
    auto p = graph::vectors(positions), normal = graph::vectors(normals);
    int n = int(p.size()), m = graph::check_edges(n, edge_u, edge_v, caps, merge);
    if (normal.size() != p.size()) throw py::value_error("Expected one normal per surfel");
    for (auto v : normal) if (v.norm2() > 1.01f) throw py::value_error("Expected unit normals");
    auto u = edge_u.data(), v = edge_v.data();
    py::array_t<bool> output(m);
    bool* active = output.mutable_data();
    std::copy_n(merge.data(), m, active);

    // Splitting patches only removes candidate neighbors. Cache the outward
    // collisions once, then take the closest one still in the same patch.
    graph::SpatialIndex spatial(p, 10.f);
    std::vector<std::vector<std::pair<float,int>>> hits(n);
    graph::parallel_nodes(n, [&](int i) {
        spatial.visit(p[i], normal[i]*26.f, 3.61f, [&](int j) {
            auto diff = p[j] - p[i];
            float proj = diff.dot(normal[i]), d2 = diff.norm2();
            if (proj < 4.2f || proj > 26.f || d2 > 26.f*26.f || d2-proj*proj > 3.6f*3.6f) return;
            if (normal[i].dot(normal[j]) >= .72f) hits[i].emplace_back(proj,j);
        });
        std::sort(hits[i].begin(), hits[i].end());
    });

    std::vector<int> root(n), local(n);
    auto find = [&](int a) {
        while (root[a] != a) {
            root[a] = root[root[a]];
            a = root[a];
        }
        return a;
    };
    std::vector<std::vector<int>> members(n), edges(n);
    std::vector<int8_t> seed(n);
    int total = 0;
    for (int rd = 0; rd < max_rounds; ++rd) {
        std::iota(root.begin(), root.end(), 0);
        for (int e = 0; e < m; ++e) if (active[e]) {
            int a = find(u[e]), b = find(v[e]);
            root[b] = a;
        }
        for (int i = 0; i < n; ++i) {
            members[i].clear();
            edges[i].clear();
            seed[i] = 0;
        }
        for (int i = 0; i < n; ++i) {
            root[i] = find(i);
            auto& row = members[root[i]];
            local[i] = int(row.size());
            row.push_back(i);
        }
        for (int e = 0; e < m; ++e) if (active[e]) edges[root[u[e]]].push_back(e);
        int previous = total;
        for (int r = 0; r < n; ++r) {
            const auto& nodes = members[r];
            int size = int(nodes.size());
            if (size < min_patch_size || edges[r].empty()) continue;
            int first = -1;
            for (int j = 0; j < size; j += std::max(1, size/450)) {
                int a = nodes[j];
                if (seed[a] == -1) continue;
                for (auto hit : hits[a]) {
                    int b = hit.second;
                    if (root[b] != r) continue;
                    if (seed[b] != 1) {
                        seed[a] = 1;
                        seed[b] = -1;
                        if (first < 0) first = a;
                    }
                    break;
                }
            }
            if (first < 0) continue;
            int source = size, sink = size + 1;
            Dinic cut(size+2);
            std::vector<int> degrees(size);
            for (int e : edges[r]) {
                ++degrees[local[u[e]]];
                ++degrees[local[v[e]]];
            }
            for (int i = 0; i < size; ++i) cut.reserve(i, degrees[i] + 1);
            for (int e : edges[r]) {
                int a = local[u[e]], b = local[v[e]];
                if (a == b) continue;
                int64_t cap = std::max<int64_t>(1, std::llround(caps.data()[e]*1000.0));
                cut.add_edge(a, b, cap, cap);
            }
            constexpr auto inf = std::numeric_limits<int64_t>::max()/16;
            int src = 0, dst = 0;
            for (int a : nodes) {
                if (!seed[a] || (p[a]-p[first]).norm2() > 38*38) continue;
                if (seed[a] > 0 && src++ < 18) cut.add_edge(source, local[a], inf);
                if (seed[a] < 0 && dst++ < 18) cut.add_edge(local[a], sink, inf);
            }
            cut.max_flow(source, sink);
            auto side = cut.source_side();
            for (int e : edges[r]) if (side[local[u[e]]] != side[local[v[e]]]) {
                active[e] = false;
                ++total;
            }
        }
        if (total == previous) break;
    }
    return py::make_tuple(output,total);
}

// One exact unit-step (+1 or -1) submodular min-cut pass.
// Returns number of variables moved.
int unit_cut_pass(
    int n,
    int m,
    const int32_t* pu,
    const int32_t* pv,
    const int32_t* pk,
    const int64_t* pw,
    int32_t* x,
    int sign,
    int anchor_node
) {
    const int S = n;
    const int T = n + 1;
    std::vector<int64_t> unary(n, 0);
    Dinic d(n + 2);

    for (int i = 0; i < m; ++i) {
        int u = pu[i];
        int v = pv[i];
        int64_t w = pw[i];
        if (w <= 0 || u == v) continue;
        // Moving x'[j] = x[j] + sign * s_j
        // Let d_eff = sign * (x[v] - x[u] - pk[i]) so change is + (s_v - s_u)
        int64_t diff = static_cast<int64_t>(x[v]) - static_cast<int64_t>(x[u]) - pk[i];
        int64_t de = sign * diff;
        if (de > 0) {
            unary[v] += w;
            unary[u] -= w;
        } else if (de < 0) {
            unary[v] -= w;
            unary[u] += w;
        } else {
            d.add_edge(u, v, w, w);
        }
    }

    int64_t triv = 0;
    for (int i = 0; i < n; ++i) {
        if (i == anchor_node) {
            // Pin anchor node to Sink side (s = 0)
            d.add_edge(i, T, std::numeric_limits<int64_t>::max() / 8);
            continue;
        }
        if (unary[i] < 0) {
            int64_t g = -unary[i];
            d.add_edge(S, i, g);
            triv += g;
        } else if (unary[i] > 0) {
            d.add_edge(i, T, unary[i]);
        }
    }

    int64_t cut = d.max_flow(S, T);
    if (cut >= triv) return 0;
    auto side = d.source_side();
    int moved = 0;
    for (int i = 0; i < n; ++i) {
        if (i != anchor_node && side[i]) {
            x[i] += sign;
            ++moved;
        }
    }
    return moved;
}

std::vector<int32_t> solve_l1_internal(
    int n,
    int m,
    const int32_t* pu,
    const int32_t* pv,
    const int32_t* pk,
    const int64_t* pw,
    const std::vector<int32_t>& x_init,
    int max_iters
) {
    std::vector<int32_t> x = x_init;
    if (n <= 1 || m == 0) return x;

    // Anchor node = 0 in each connected component (prevent drifting)
    // For speed, pick one anchor per component (highest degree node).
    std::vector<int> deg(n, 0);
    for (int i = 0; i < m; ++i) {
        deg[pu[i]]++;
        deg[pv[i]]++;
    }
    // Union-find for components
    std::vector<int> parent(n);
    for (int i = 0; i < n; ++i) parent[i] = i;
    auto find = [&](int a) {
        while (parent[a] != a) {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        return a;
    };
    for (int i = 0; i < m; ++i) {
        if (pw[i] <= 0) continue;
        int ra = find(pu[i]), rb = find(pv[i]);
        if (ra != rb) parent[rb] = ra;
    }
    std::unordered_map<int, int> comp_anchor;
    for (int i = 0; i < n; ++i) {
        int r = find(i);
        auto it = comp_anchor.find(r);
        if (it == comp_anchor.end() || deg[i] > deg[it->second]) {
            comp_anchor[r] = i;
        }
    }

    // Solve each component independently for huge speedup!
    std::unordered_map<int, std::vector<int>> comp_nodes;
    for (int i = 0; i < n; ++i) comp_nodes[find(i)].push_back(i);
    std::unordered_map<int, std::vector<int>> comp_edges;
    for (int e = 0; e < m; ++e) {
        if (pw[e] <= 0 || pu[e] == pv[e]) continue;
        comp_edges[find(pu[e])].push_back(e);
    }

    std::vector<int> local_id(n, -1);
    for (auto& [r, nodes] : comp_nodes) {
        auto it_e = comp_edges.find(r);
        if (it_e == comp_edges.end() || nodes.size() <= 1) continue;
        const auto& eidx = it_e->second;
        int cn = static_cast<int>(nodes.size());
        int cm = static_cast<int>(eidx.size());
        for (int i = 0; i < cn; ++i) local_id[nodes[i]] = i;

        std::vector<int32_t> cu(cm), cv(cm), ck(cm), cx(cn);
        std::vector<int64_t> cw(cm);
        for (int i = 0; i < cn; ++i) cx[i] = x[nodes[i]];
        for (int i = 0; i < cm; ++i) {
            int e = eidx[i];
            cu[i] = local_id[pu[e]];
            cv[i] = local_id[pv[e]];
            ck[i] = pk[e];
            cw[i] = pw[e];
        }
        int anchor = local_id[comp_anchor[r]];

        // Optional BFS warm start along spanning tree when x_init is all zero
        // (avoids dozens of +1 steps when winding spans 20 turns!)
        bool all_zero = true;
        for (int i = 0; i < cn; ++i) {
            if (cx[i] != 0) {
                all_zero = false;
                break;
            }
        }
        if (all_zero) {
            // Maximum-weight spanning tree initialization (Prim via priority queue)
            std::vector<std::vector<std::pair<int, std::pair<int32_t, int64_t>>>> cadj(cn);
            for (int i = 0; i < cm; ++i) {
                cadj[cu[i]].push_back({cv[i], {ck[i], cw[i]}});
                cadj[cv[i]].push_back({cu[i], {-ck[i], cw[i]}});
            }
            std::vector<uint8_t> vis(cn, 0);
            std::priority_queue<std::tuple<int64_t, int, int32_t>> pq;
            pq.push({std::numeric_limits<int64_t>::max(), anchor, 0});
            while (!pq.empty()) {
                auto [wt, u, val] = pq.top();
                pq.pop();
                if (vis[u]) continue;
                vis[u] = 1;
                cx[u] = val;
                for (auto& [v, ek] : cadj[u]) {
                    if (!vis[v]) pq.push({ek.second, v, val + ek.first});
                }
            }
        }

        // Exact alternating +1 / -1 submodular min-cut passes until convergence
        for (int it = 0; it < max_iters; ++it) {
            int m1 = unit_cut_pass(cn, cm, cu.data(), cv.data(), ck.data(), cw.data(), cx.data(), +1, anchor);
            int m2 = unit_cut_pass(cn, cm, cu.data(), cv.data(), ck.data(), cw.data(), cx.data(), -1, anchor);
            if (m1 == 0 && m2 == 0) break;
        }
        int32_t shift = cx[anchor];
        for (int i = 0; i < cn; ++i) x[nodes[i]] = cx[i] - shift;
    }
    return x;
}

// ---------- Discrete short-cycle holonomy enumeration & iterative cutting ----------
struct AdjItem {
    int to;
    int eid;
    int32_t k;  // signed winding delta from u -> to
};

py::dict holonomy_lock_cpp(
    int n_nodes,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> edge_u,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> edge_v,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> edge_k,
    py::array_t<float, py::array::c_style | py::array::forcecast> edge_w,
    py::array_t<float, py::array::c_style | py::array::forcecast> hodge_res,
    int max_rounds,
    float res_weight
) {
    int m = graph::check_edges(n_nodes, edge_u, edge_v, edge_k, edge_w, hodge_res);
    const int32_t* pu = edge_u.data();
    const int32_t* pv = edge_v.data();
    const int32_t* pk = edge_k.data();
    const float* pw = edge_w.data();
    const float* pr = hodge_res.data();

    std::vector<uint8_t> alive(m, 1);
    std::vector<std::vector<AdjItem>> adj(n_nodes);
    for (int e = 0; e < m; ++e) {
        int u = pu[e], v = pv[e];
        if (u == v) {
            alive[e] = 0;
            continue;
        }
        if (pk[e] == std::numeric_limits<int32_t>::min()) throw py::value_error("Invalid edge winding");
        adj[u].push_back({v, e, pk[e]});
        adj[v].push_back({u, e, -pk[e]});
    }
    for (int u = 0; u < n_nodes; ++u) {
        std::sort(adj[u].begin(), adj[u].end(), [](const AdjItem& a, const AdjItem& b) {
            return a.to < b.to;
        });
    }

    struct Cycle {
        std::array<int,4> edges;
        bool bad;
    };
    std::vector<Cycle> cycles;
    std::vector<int> bad_cnt(m), good_cnt(m);
    int init_bad_tri = 0, init_bad_quad = 0;
    int init_tot_tri = 0, init_tot_quad = 0;
    std::vector<int> mark(n_nodes, -1), mark_e1(n_nodes), mark_k1(n_nodes);
    for (int u = 0; u < n_nodes; ++u) {
        const auto& nu = adj[u];
        for (size_t i = 0; i < nu.size(); ++i) {
            const auto& uv = nu[i];
            int v = uv.to;
            if (v <= u) continue;
            for (const auto& vx : adj[v]) {
                if (vx.to <= u) continue;
                mark[vx.to] = uv.eid;
                mark_e1[vx.to] = vx.eid;
                mark_k1[vx.to] = vx.k;
            }
            for (size_t j = i+1; j < nu.size(); ++j) {
                const auto& uw = nu[j];
                int w = uw.to;
                if (w == v) continue;
                if (mark[w] == uv.eid) {
                    bool bad = int64_t(uv.k) + mark_k1[w] != uw.k;
                    ++init_tot_tri;
                    init_bad_tri += bad;
                    cycles.push_back({{uv.eid, uw.eid, mark_e1[w], -1}, bad});
                }
                // The smallest node need not itself touch the ray.
                for (const auto& wx : adj[w]) {
                    int x = wx.to;
                    if (x <= u || mark[x] != uv.eid) continue;
                    if (!(uv.k || mark_k1[x] || uw.k || wx.k)) continue;
                    bool bad = int64_t(uv.k) + mark_k1[x] != int64_t(uw.k) + wx.k;
                    ++init_tot_quad;
                    init_bad_quad += bad;
                    cycles.push_back({{uv.eid, uw.eid, mark_e1[x], wx.eid}, bad});
                }
            }
        }
    }

    // An edge deletion can only destroy existing cycles. Only cycles sharing
    // an edge with an initial defect can ever influence a cut score.
    for (const auto& c : cycles) if (c.bad)
        for (int e : c.edges) if (e >= 0) bad_cnt[e] = 1;
    std::erase_if(cycles, [&](const Cycle& c) {
        for (int e : c.edges) if (e >= 0 && bad_cnt[e]) return false;
        return true;
    });

    int rounds_run = 0, total_cut = 0;
    int final_bad_tri = 0, final_bad_quad = 0;
    std::vector<std::pair<float,int>> candidates;
    for (;;) {
        std::fill(bad_cnt.begin(), bad_cnt.end(), 0);
        std::fill(good_cnt.begin(), good_cnt.end(), 0);
        final_bad_tri = final_bad_quad = 0;
        for (const auto& c : cycles) {
            auto [a,b,d,e] = c.edges;
            if (!alive[a] || !alive[b] || !alive[d] || (e >= 0 && !alive[e])) continue;
            if (c.bad) ++(e < 0 ? final_bad_tri : final_bad_quad);
            auto& counts = c.bad ? bad_cnt : good_cnt;
            int weight = c.bad && e < 0 ? 2 : 1;
            counts[a] += weight;
            counts[b] += weight;
            counts[d] += weight;
            if (e >= 0) counts[e] += weight;
        }
        if (rounds_run >= max_rounds) break;
        ++rounds_run;
        if (!final_bad_tri && !final_bad_quad) break;
        candidates.clear();
        for (int e = 0; e < m; ++e) {
            if (!bad_cnt[e]) continue;
            float support = 1.f + .35f * good_cnt[e];
            float score = bad_cnt[e] / support * (1.f + res_weight * std::abs(pr[e]))
                          / (std::max(.02f, pw[e]) + .08f);
            candidates.emplace_back(score, e);
        }
        int batch = std::min(64, int(candidates.size()/20) + 1);
        std::partial_sort(candidates.begin(), candidates.begin()+batch, candidates.end(),
            [](const auto& a, const auto& b) {
                return a.first == b.first ? a.second < b.second : a.first > b.first;
            });
        for (int i = 0; i < batch; ++i) alive[candidates[i].second] = 0;
        total_cut += batch;
    }

    py::array_t<uint8_t> out_alive(m);
    auto buf = out_alive.mutable_data();
    for (int e = 0; e < m; ++e) buf[e] = alive[e];

    py::dict res;
    res["alive"] = out_alive;
    res["rounds"] = rounds_run;
    res["edges_cut"] = total_cut;
    res["init_tri_total"] = init_tot_tri;
    res["init_tri_bad"] = init_bad_tri;
    res["init_quad_total"] = init_tot_quad;
    res["init_quad_bad"] = init_bad_quad;
    res["final_tri_bad"] = final_bad_tri;
    res["final_quad_bad"] = final_bad_quad;
    return res;
}

// ---------- Exact L1 Winding Solve (deterministic) ----------
py::array_t<int32_t> solve_l1_winding_cpp(
    int n_nodes,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> edge_u,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> edge_v,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> edge_k,
    py::array_t<float, py::array::c_style | py::array::forcecast> edge_w,
    int max_iters
) {
    int m = graph::check_edges(n_nodes, edge_u, edge_v, edge_k, edge_w);
    std::vector<int64_t> iw(m);
    const float* fw = edge_w.data();
    for (int i = 0; i < m; ++i) {
        iw[i] = std::max<int64_t>(1, static_cast<int64_t>(std::llround(fw[i] * 1000.0)));
    }
    std::vector<int32_t> x0(n_nodes, 0);
    auto x = solve_l1_internal(n_nodes, m, edge_u.data(), edge_v.data(), edge_k.data(), iw.data(), x0, max_iters);
    py::array_t<int32_t> out(n_nodes);
    std::copy(x.begin(), x.end(), out.mutable_data());
    return out;
}

// ---------- HerculeX-style Reweighted Parametric Min-Cut (N draws, agreement votes) ----------
py::dict solve_herculex_reweighted_cpp(
    int n_nodes,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> edge_u,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> edge_v,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> edge_k,
    py::array_t<float, py::array::c_style | py::array::forcecast> edge_w,
    int draws,
    int max_iters,
    uint64_t seed
) {
    int m = graph::check_edges(n_nodes, edge_u, edge_v, edge_k, edge_w);
    const float* fw = edge_w.data();
    const int32_t* pu = edge_u.data();
    const int32_t* pv = edge_v.data();
    const int32_t* pk = edge_k.data();

    // Base deterministic solution
    std::vector<int64_t> base_w(m);
    for (int i = 0; i < m; ++i) {
        base_w[i] = std::max<int64_t>(1, static_cast<int64_t>(std::llround(fw[i] * 1000.0)));
    }
    std::vector<int32_t> x0(n_nodes, 0);
    auto x_base = solve_l1_internal(n_nodes, m, pu, pv, pk, base_w.data(), x0, max_iters);

    std::vector<int32_t> votes(m, 0);
    std::vector<int64_t> rw(m);
    std::mt19937_64 rng(seed);
    std::exponential_distribution<double> exp_dist(1.0);

    for (int d = 0; d < draws; ++d) {
        // Exponential reweighting matching HerculeX level_solver.c draw_worker
        for (int i = 0; i < m; ++i) {
            double gain = 0.5 * (exp_dist(rng) + exp_dist(rng));  // Gamma(2, 0.5) ~ HerculeX join_shape=2
            gain = std::max(0.05, std::min(5.0, gain));
            rw[i] = std::max<int64_t>(1, static_cast<int64_t>(std::llround(fw[i] * gain * 1000.0)));
        }
        auto xd = solve_l1_internal(n_nodes, m, pu, pv, pk, rw.data(), x_base, std::max(10, max_iters / 2));
        for (int i = 0; i < m; ++i) {
            if (xd[pv[i]] - xd[pu[i]] == pk[i]) votes[i]++;
        }
    }

    py::array_t<int32_t> out_x(n_nodes);
    std::copy(x_base.begin(), x_base.end(), out_x.mutable_data());
    py::array_t<int32_t> out_v(m);
    std::copy(votes.begin(), votes.end(), out_v.mutable_data());

    py::dict res;
    res["winding"] = out_x;
    res["votes"] = out_v;
    return res;
}

// ---------- Exact s-t Minimum Cut for Y-Junction Neck Decoupling ----------
// Given an internal patch graph (u, v, cap) and inner/outer colliding seed sets,
// finds the minimum-capacity cut separating inner wraps (source) from outer wraps (sink).
py::array_t<uint8_t> min_st_cut_cpp(
    int n_nodes,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> edge_u,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> edge_v,
    py::array_t<float, py::array::c_style | py::array::forcecast> edge_cap,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> src_seeds,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> dst_seeds
) {
    int m = graph::check_edges(n_nodes, edge_u, edge_v, edge_cap);
    const int32_t* pu = edge_u.data();
    const int32_t* pv = edge_v.data();
    const float* pc = edge_cap.data();
    const int S = n_nodes;
    const int T = n_nodes + 1;
    constexpr int64_t INF = std::numeric_limits<int64_t>::max() / 16;

    Dinic d(n_nodes + 2);
    for (int i = 0; i < m; ++i) {
        int u = pu[i], v = pv[i];
        if (u == v) continue;
        int64_t c = std::max<int64_t>(1, static_cast<int64_t>(std::llround(pc[i] * 1000.0)));
        d.add_edge(u, v, c, c);
    }
    if (src_seeds.ndim() != 1 || dst_seeds.ndim() != 1)
        throw py::value_error("Expected seed vectors");
    std::vector<int8_t> assigned(n_nodes);
    for (int side : {1,-1}) {
        const auto& seeds = side > 0 ? src_seeds : dst_seeds;
        for (int i = 0; i < seeds.size(); ++i) {
            int node = seeds.data()[i];
            if (node < 0 || node >= n_nodes) throw py::value_error("Seed index out of range");
            if (assigned[node] == -side) throw py::value_error("Source and sink seeds must be disjoint");
            if (assigned[node]) continue;
            assigned[node] = side;
            if (side > 0) d.add_edge(S, node, INF);
            else d.add_edge(node, T, INF);
        }
    }
    d.max_flow(S, T);
    auto side = d.source_side();
    py::array_t<uint8_t> out(n_nodes);
    auto buf = out.mutable_data();
    for (int i = 0; i < n_nodes; ++i) buf[i] = side[i];
    return out;
}

}  // namespace

PYBIND11_MODULE(hololock_core, m) {
    bind_crest(m);
    bind_charts(m);
    bind_mesh(m);
    bind_flatten(m);
    m.def("components", &graph::components);
    m.def("build_surfel_graph", &graph::build);
    m.def("decouple_necks", &decouple_necks);
    m.doc() = "HoloLock C++20 core: cycle holonomy locking, Y-junction min-cut, and exact L1 winding solver";
    m.def("holonomy_lock", &holonomy_lock_cpp,
          py::arg("n_nodes"), py::arg("edge_u"), py::arg("edge_v"),
          py::arg("edge_k"), py::arg("edge_w"), py::arg("hodge_res"),
          py::arg("max_rounds") = 60, py::arg("res_weight") = 4.0f);
    m.def("solve_l1_winding", &solve_l1_winding_cpp,
          py::arg("n_nodes"), py::arg("edge_u"), py::arg("edge_v"),
          py::arg("edge_k"), py::arg("edge_w"), py::arg("max_iters") = 40);
    m.def("solve_herculex_reweighted", &solve_herculex_reweighted_cpp,
          py::arg("n_nodes"), py::arg("edge_u"), py::arg("edge_v"),
          py::arg("edge_k"), py::arg("edge_w"),
          py::arg("draws") = 8, py::arg("max_iters") = 30, py::arg("seed") = 20261219ULL);
    m.def("min_st_cut", &min_st_cut_cpp,
          py::arg("n_nodes"), py::arg("edge_u"), py::arg("edge_v"),
          py::arg("edge_cap"), py::arg("src_seeds"), py::arg("dst_seeds"));
}

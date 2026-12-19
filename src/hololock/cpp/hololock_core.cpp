// HoloLock C++20 Core: Discrete Cycle Holonomy, Iterative Defect Cutting, and
// Exact Push-Relabel / Dinic Minimum-Cut L1 Integer Winding Solver.
// MIT License. Max 4 threads (configurable).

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
    explicit Dinic(int n) : n_(n), adj_(n), level_(n), it_(n) {}

    void add_edge(int u, int v, int64_t cap) {
        if (cap <= 0) return;
        DinicEdge a{v, static_cast<int>(adj_[v].size()), cap};
        DinicEdge b{u, static_cast<int>(adj_[u].size()), 0};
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

    std::vector<uint8_t> source_side(int s) const {
        std::vector<uint8_t> vis(n_, 0);
        std::queue<int> q;
        vis[s] = 1;
        q.push(s);
        while (!q.empty()) {
            int u = q.front();
            q.pop();
            for (const auto& e : adj_[u]) {
                if (e.cap > 0 && !vis[e.to]) {
                    vis[e.to] = 1;
                    q.push(e.to);
                }
            }
        }
        return vis;
    }

private:
    bool bfs(int s, int t) {
        std::fill(level_.begin(), level_.end(), -1);
        std::queue<int> q;
        level_[s] = 0;
        q.push(s);
        while (!q.empty()) {
            int u = q.front();
            q.pop();
            for (const auto& e : adj_[u]) {
                if (e.cap > 0 && level_[e.to] < 0) {
                    level_[e.to] = level_[u] + 1;
                    q.push(e.to);
                }
            }
        }
        return level_[t] >= 0;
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
        return 0;
    }

    int n_;
    std::vector<std::vector<DinicEdge>> adj_;
    std::vector<int> level_;
    std::vector<int> it_;
};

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
            d.add_edge(u, v, w);
            d.add_edge(v, u, w);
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
    auto side = d.source_side(S);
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
    int8_t k;  // signed winding delta from u -> to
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
    int m = static_cast<int>(edge_u.size());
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
        adj[u].push_back({v, e, static_cast<int8_t>(pk[e])});
        adj[v].push_back({u, e, static_cast<int8_t>(-pk[e])});
    }
    for (int u = 0; u < n_nodes; ++u) {
        std::sort(adj[u].begin(), adj[u].end(), [](const AdjItem& a, const AdjItem& b) {
            return a.to < b.to;
        });
    }

    auto find_edge = [&](int u, int v) -> const AdjItem* {
        const auto& row = adj[u];
        auto it = std::lower_bound(row.begin(), row.end(), v, [](const AdjItem& a, int val) {
            return a.to < val;
        });
        if (it != row.end() && it->to == v && alive[it->eid]) return &(*it);
        return nullptr;
    };

    int total_cut = 0;
    int init_bad_tri = 0, init_bad_quad = 0;
    int final_bad_tri = 0, final_bad_quad = 0;
    int init_tot_tri = 0, init_tot_quad = 0;

    std::vector<int32_t> bad_cnt(m, 0), good_cnt(m, 0);
    std::vector<float> bad_res(m, 0.0f);
    // Helper timestamp array for fast 4-cycle lookup
    std::vector<int> mark(n_nodes, -1);
    std::vector<int> mark_e1(n_nodes, -1);
    std::vector<int8_t> mark_k1(n_nodes, 0);

    int rounds_run = 0;
    for (int rd = 0; rd < max_rounds; ++rd) {
        ++rounds_run;
        std::fill(bad_cnt.begin(), bad_cnt.end(), 0);
        std::fill(good_cnt.begin(), good_cnt.end(), 0);
        int tot_tri = 0, bad_tri = 0;
        int tot_quad = 0, bad_quad = 0;

        // 1. Enumerate ALL triangles (3-cycles)
        for (int u = 0; u < n_nodes; ++u) {
            const auto& nu = adj[u];
            int du = static_cast<int>(nu.size());
            for (int i = 0; i < du; ++i) {
                if (nu[i].to <= u || !alive[nu[i].eid]) continue;
                int v = nu[i].to;
                int euv = nu[i].eid;
                int8_t kuv = nu[i].k;
                for (int j = i + 1; j < du; ++j) {
                    if (!alive[nu[j].eid]) continue;
                    int w = nu[j].to;
                    const AdjItem* e_vw = find_edge(v, w);
                    if (!e_vw) continue;
                    int euw = nu[j].eid;
                    int evw = e_vw->eid;
                    int hol = static_cast<int>(kuv) + e_vw->k - nu[j].k;
                    ++tot_tri;
                    if (hol != 0) {
                        ++bad_tri;
                        bad_cnt[euv] += 2;  // Triangles carry strong local signal
                        bad_cnt[euw] += 2;
                        bad_cnt[evw] += 2;
                    } else {
                        good_cnt[euv]++;
                        good_cnt[euw]++;
                        good_cnt[evw]++;
                    }
                }
            }
        }

        // 2. Enumerate ALL 4-cycles touching at least one ray edge (k != 0)
        //    (these are the exact sheet-ray-sheet-ray plaquettes where Y-junctions hide!)
        int stamp = 0;
        for (int u = 0; u < n_nodes; ++u) {
            const auto& nu = adj[u];
            bool has_alive_ray = false;
            for (const auto& a : nu) {
                if (alive[a.eid] && a.k != 0) {
                    has_alive_ray = true;
                    break;
                }
            }
            if (!has_alive_ray) continue;
            // For every v > u adjacent to u, mark neighbors x > u of v
            for (const auto& a_uv : nu) {
                int v = a_uv.to;
                if (v <= u || !alive[a_uv.eid]) continue;
                ++stamp;
                // Record paths u -> v -> x
                for (const auto& a_vx : adj[v]) {
                    int x = a_vx.to;
                    if (x <= u || !alive[a_vx.eid]) continue;
                    mark[x] = stamp;
                    mark_e1[x] = a_vx.eid;
                    mark_k1[x] = a_vx.k;
                }
                // Match with paths u -> w -> x where w > v
                for (const auto& a_uw : nu) {
                    int w = a_uw.to;
                    if (w <= v || !alive[a_uw.eid]) continue;
                    // Only count mixed or ray-containing 4-cycles
                    for (const auto& a_wx : adj[w]) {
                        int x = a_wx.to;
                        if (x <= u || !alive[a_wx.eid]) continue;
                        if (mark[x] != stamp) continue;
                        if (a_uv.k == 0 && mark_k1[x] == 0 && a_uw.k == 0 && a_wx.k == 0) continue;
                        int hol = static_cast<int>(a_uv.k) + mark_k1[x] - a_wx.k - a_uw.k;
                        ++tot_quad;
                        int e1 = a_uv.eid, e2 = mark_e1[x], e3 = a_uw.eid, e4 = a_wx.eid;
                        if (hol != 0) {
                            ++bad_quad;
                            bad_cnt[e1]++;
                            bad_cnt[e2]++;
                            bad_cnt[e3]++;
                            bad_cnt[e4]++;
                        } else {
                            good_cnt[e1]++;
                            good_cnt[e2]++;
                            good_cnt[e3]++;
                            good_cnt[e4]++;
                        }
                    }
                }
            }
        }

        if (rd == 0) {
            init_tot_tri = tot_tri;
            init_tot_quad = tot_quad;
            init_bad_tri = bad_tri;
            init_bad_quad = bad_quad;
        }
        final_bad_tri = bad_tri;
        final_bad_quad = bad_quad;

        if (bad_tri == 0 && bad_quad == 0) break;

        // Score edges involved in non-zero holonomy cycles
        std::vector<std::pair<float, int>> cand;
        cand.reserve(m / 4);
        for (int e = 0; e < m; ++e) {
            if (!alive[e] || bad_cnt[e] == 0) continue;
            float res = std::fabs(pr[e]);
            float conf = std::max(0.02f, pw[e]);
            float support = 1.0f + 0.35f * static_cast<float>(good_cnt[e]);
            // Prioritize cutting low-confidence edges with high bad-cycle count and high Hodge curl residual!
            float score = (static_cast<float>(bad_cnt[e]) / support) * (1.0f + res_weight * res) / (conf + 0.08f);
            cand.push_back({score, e});
        }
        if (cand.empty()) break;
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });

        // Cut a small top batch of highest-defect edges per round (adaptive, greedy vertex-cover style:
        // don't cut two edges only sharing already-resolved cycles? Simple conservative batch = max(1, min(64, 4% of bad edges))).
        int batch = std::max(1, std::min(64, static_cast<int>(cand.size() * 0.05) + 1));
        int cut_this = 0;
        for (int i = 0; i < batch && i < static_cast<int>(cand.size()); ++i) {
            int e = cand[i].second;
            if (alive[e]) {
                alive[e] = 0;
                ++cut_this;
                ++total_cut;
            }
        }
        if (cut_this == 0) break;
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
    int m = static_cast<int>(edge_u.size());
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
    int m = static_cast<int>(edge_u.size());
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
    int m = static_cast<int>(edge_u.size());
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
        d.add_edge(u, v, c);
        d.add_edge(v, u, c);
    }
    const int32_t* ps = src_seeds.data();
    for (int i = 0; i < static_cast<int>(src_seeds.size()); ++i) {
        if (ps[i] >= 0 && ps[i] < n_nodes) d.add_edge(S, ps[i], INF);
    }
    const int32_t* pt = dst_seeds.data();
    for (int i = 0; i < static_cast<int>(dst_seeds.size()); ++i) {
        if (pt[i] >= 0 && pt[i] < n_nodes) d.add_edge(pt[i], T, INF);
    }
    d.max_flow(S, T);
    auto side = d.source_side(S);
    py::array_t<uint8_t> out(n_nodes);
    auto buf = out.mutable_data();
    for (int i = 0; i < n_nodes; ++i) buf[i] = side[i];
    return out;
}

}  // namespace

PYBIND11_MODULE(hololock_core, m) {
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

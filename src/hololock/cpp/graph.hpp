#pragma once

#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <numeric>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace graph {
namespace py = pybind11;
template<class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

template<class... Arrays>
int check_edges(int n, const Array<int32_t>& u, const Array<int32_t>& v, const Arrays&... data) {
    if (n < 0 || n > std::numeric_limits<int>::max() - 2 ||
        u.ndim() != 1 || v.ndim() != 1 || u.size() != v.size() ||
        u.size() > std::numeric_limits<int>::max() ||
        ((data.ndim() != 1 || data.size() != u.size()) || ...))
        throw py::value_error("Expected a nonnegative node count and matching edge vectors");
    for (int i = 0; i < u.size(); ++i) {
        if (u.data()[i] < 0 || v.data()[i] < 0 || u.data()[i] >= n || v.data()[i] >= n)
            throw py::value_error("Edge endpoint out of range");
    }
    auto validate = [](const auto& values) {
        using T = typename std::decay_t<decltype(values)>::value_type;
        if constexpr (std::is_floating_point_v<T>) {
            for (py::ssize_t i = 0; i < values.size(); ++i)
                if (!std::isfinite(values.data()[i])) throw py::value_error("Nonfinite edge data");
        }
    };
    (validate(data), ...);
    return static_cast<int>(u.size());
}

inline py::array_t<int32_t> components(int n, const Array<int32_t>& u, const Array<int32_t>& v,
                                         const Array<bool>& selected) {
    int m = check_edges(n,u,v,selected);
    std::vector<int> parent(n), labels(n,-1);
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&](int a) {
        while (parent[a] != a) {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        return a;
    };
    for (int e = 0; e < m; ++e) if (selected.data()[e]) {
        int a = find(u.data()[e]), b = find(v.data()[e]);
        parent[b] = a;
    }
    py::array_t<int32_t> ids(n);
    int next = 0;
    for (int i = 0; i < n; ++i) {
        auto& label = labels[find(i)];
        if (label < 0) label = next++;
        ids.mutable_data()[i] = label;
    }
    return ids;
}

template<class F>
void parallel_nodes(int n, F run) {
    const int count = n < 2048 ? 1 : 4;
    std::array<std::exception_ptr, 4> errors{};
    auto task = [&](int t) {
        try {
            for (int i = int(int64_t(n)*t/count); i < int64_t(n)*(t+1)/count; ++i) run(i);
        } catch (...) {
            errors[t] = std::current_exception();
        }
    };
    {
        std::vector<std::jthread> workers;
        for (int t = 1; t < count; ++t) workers.emplace_back(task, t);
        task(0);
    }
    for (auto& e : errors) if (e) std::rethrow_exception(e);
}

struct Vec {
    float x, y, z;
    Vec operator-(Vec b) const { return {x-b.x, y-b.y, z-b.z}; }
    Vec operator+(Vec b) const { return {x+b.x, y+b.y, z+b.z}; }
    Vec operator*(float s) const { return {x*s, y*s, z*s}; }
    float dot(Vec b) const { return x*b.x + y*b.y + z*b.z; }
    float norm2() const { return dot(*this); }
    float norm() const { return std::sqrt(norm2()); }
};

inline std::vector<Vec> vectors(const Array<float>& a) {
    if (a.ndim() != 2 || a.shape(1) != 3 || a.shape(0) > std::numeric_limits<int>::max())
        throw py::value_error("Expected N x 3 surfel vectors");
    std::vector<Vec> out(a.shape(0));
    for (int i = 0; i < a.shape(0); ++i) {
        auto p = a.data(i);
        out[i] = {p[0], p[1], p[2]};
        if (!(out[i].norm2() < 1e18f)) throw py::value_error("Invalid surfel vector");
    }
    return out;
}

using Bin = std::array<int, 3>;
struct BinHash {
    size_t operator()(const Bin& k) const {
        return k[0]*73856093u ^ k[1]*19349663u ^ k[2]*83492791u;
    }
};

class SpatialIndex {
    float step;
    std::unordered_map<Bin, std::vector<int>, BinHash> cells;
    Bin key(Vec p) const {
        return {int(std::floor(p.x / step)), int(std::floor(p.y / step)), int(std::floor(p.z / step))};
    }
public:
    SpatialIndex(const std::vector<Vec>& pos, float size) : step(size) {
        for (size_t i = 0; i < pos.size(); ++i) cells[key(pos[i])].push_back(int(i));
    }
    template<class F>
    void visit(Vec p, Vec ray, float radius, F accept) const {
        // Conservative bounding box around the link sphere and outward ray tube.
        auto lo = key(p + Vec{std::min(0.f,ray.x)-radius, std::min(0.f,ray.y)-radius, std::min(0.f,ray.z)-radius});
        auto hi = key(p + Vec{std::max(0.f,ray.x)+radius, std::max(0.f,ray.y)+radius, std::max(0.f,ray.z)+radius});
        for (int z = lo[2]; z <= hi[2]; ++z)
            for (int y = lo[1]; y <= hi[1]; ++y)
                for (int x = lo[0]; x <= hi[0]; ++x) {
                    auto it = cells.find({x, y, z});
                    if (it != cells.end()) for (int j : it->second) accept(j);
                }
    }
};

struct Edge {
    int u, v, k;
    float w;
};

inline py::dict build(
    const Array<float>& positions, const Array<float>& normals, const Array<float>& fibers,
    const Array<float>& coherence, const Array<float>& junction, const Array<float>& scores,
    const Array<float>& prob, int stride, float radius, float ray_min, float ray_max,
    bool gate, bool fiber_weights, bool fork_cut
) {
    auto p = vectors(positions), normal = vectors(normals), fiber = vectors(fibers);
    int n = int(p.size());
    if (normal.size() != p.size() || fiber.size() != p.size() ||
        coherence.ndim() != 1 || junction.ndim() != 1 || scores.ndim() != 1 ||
        coherence.size() != n || junction.size() != n || scores.size() != n ||
        prob.ndim() != 3 || (n && !prob.size()) || stride < 1 || !(radius > 0 && radius <= 1e8f) ||
        !(0 <= ray_min && ray_min <= ray_max && ray_max <= 1e8f))
        throw py::value_error("Invalid surfel arrays or graph geometry");
    for (auto v : normal) if (v.norm2() > 1.01f) throw py::value_error("Expected unit normals");
    for (int i = 0; i < n; ++i)
        if (!std::isfinite(scores.data()[i]) || !std::isfinite(junction.data()[i]) ||
            !std::isfinite(coherence.data()[i]) || coherence.data()[i] < 0)
            throw py::value_error("Invalid surfel confidence");
    auto vol = prob.unchecked<3>();
    auto sample = [&](Vec q) {
        auto index = [](float x, py::ssize_t len) {
            return std::clamp<py::ssize_t>(std::lrint(x), 0, len-1);
        };
        return vol(index(q.z,vol.shape(0)), index(q.y,vol.shape(1)), index(q.x,vol.shape(2)));
    };
    auto risk = junction.data(), coh = coherence.data(), score = scores.data();
    SpatialIndex index(p, std::max({10.f, radius, ray_max * .25f}));
    std::vector<std::vector<Edge>> rows(n);
    parallel_nodes(n, [&](int i) {
        int best = -1;
        float best_proj = std::numeric_limits<float>::infinity(), best_perp = 0, best_cos = 0;
        index.visit(p[i], normal[i]*ray_max, std::max(4.01f, radius), [&](int j) {
            if (j == i) return;
            Vec d = p[j] - p[i];
            float d2 = d.norm2(), cos = normal[i].dot(normal[j]);
            if (cos < .78f) return;
            float proj = normal[i].dot(d);
            if (proj >= ray_min && proj <= best_proj && d2 <= ray_max*ray_max && d2 >= ray_min*ray_min) {
                float perp2 = std::max(0.f, d2 - proj*proj);
                if (perp2 <= 16 && (proj < best_proj || j < best)) {
                    best = j;
                    best_proj = proj;
                    best_perp = std::sqrt(perp2);
                    best_cos = cos;
                }
            }
            if (j < i || d2 > radius*radius || cos < .85f) return;
            Vec avg = normal[i] + normal[j];
            float oop = std::abs(d.dot(avg * (1.f/(avg.norm()+1e-9f))));
            float dist = std::sqrt(d2) + 1e-9f;
            if (oop > 2.15f || oop > .27f*dist) return;
            float threshold = std::max(.18f, .45f*std::min(score[i],score[j]));
            float mean = 0;
            for (float f : {.17f, .33f, .50f, .67f, .83f}) {
                float val = sample(p[i] + d*f);
                if (val < threshold) return;
                mean += val;
            }
            mean /= 5;
            if (mean < .25f) return;
            float a = std::clamp((cos-.7f)/.3f,.05f,1.f), b = oop/1.8f, c = dist/(stride*1.4f);
            float w = a * std::sqrt(a) * std::exp(-.5f*b*b - .25f*c*c) * std::clamp(mean/.65f,.15f,1.2f);
            if (fiber_weights) w *= .75f + .50f*std::sqrt(coh[i]*coh[j])*std::abs(fiber[i].dot(fiber[j]));
            if (gate) {
                float r = .5f*(risk[i]+risk[j]);
                w *= std::exp(-3.f*r*r);
            }
            rows[i].push_back({i,j,0,w});
        });
        if (best < 0) return;
        float endpoint = std::min(score[i], score[best]), low = endpoint;
        for (int s = 2; s <= 6; ++s) low = std::min(low, sample(p[i] + (p[best]-p[i])*(s/8.f)));
        float bonus = std::clamp((endpoint-low)/std::max(.15f,endpoint),0.f,1.f);
        if (best_proj < 7 && bonus < .22f) return;
        float b = best_perp/2.4f;
        float w = .9f*std::clamp((best_cos-.7f)/.3f,.1f,1.f)*std::exp(-.5f*b*b)
                * (.35f+.65f*std::max(bonus,best_proj >= 8.5f ? .45f : 0.f));
        if (gate) {
            float r = .5f*(risk[i]+risk[best]);
            w *= std::exp(-1.5f*r*r);
        }
        if (w >= .08f) rows[i].push_back({std::min(i,best), std::max(i,best), i < best ? 1 : -1, w});
    });
    std::vector<Edge> edges;
    edges.reserve(size_t(n)*6);
    for (const auto& row : rows) edges.insert(edges.end(), row.begin(), row.end());
    std::sort(edges.begin(), edges.end(), [](auto& a, auto& b) {
        return std::tie(a.u,a.v,a.k) < std::tie(b.u,b.v,b.k);
    });
    std::vector<uint8_t> cut(edges.size());
    if (fork_cut) {
        struct Neighbor { Vec tangent; float dn; size_t eid; };
        std::vector<std::vector<Neighbor>> by_node(n);
        for (size_t e = 0; e < edges.size(); ++e) {
            auto [u,v,k,w] = edges[e];
            if (k != 0) continue;
            for (int i : {u,v}) {
                Vec d = p[i == u ? v : u]-p[i];
                float dn = d.dot(normal[i]);
                Vec t = d - normal[i]*dn;
                by_node[i].push_back({t*(1.f/(t.norm()+1e-6f)),dn,e});
            }
        }
        for (const auto& row : by_node) {
            for (size_t i = 0; i < row.size(); ++i) for (size_t j = i+1; j < row.size(); ++j) {
                auto a = row[i], b = row[j];
                if (std::abs(a.dn-b.dn) <= 2.4f || a.tangent.dot(b.tangent) <= .85f) continue;
                float delta = std::abs(a.dn) - std::abs(b.dn);
                bool drop_a = delta > .5f || (delta >= -.5f && edges[a.eid].w < edges[b.eid].w);
                cut[drop_a ? a.eid : b.eid] = 1;
            }
        }
    }
    size_t m = 0;
    for (size_t i = 0; i < edges.size(); ++i) {
        auto e = edges[i];
        if (cut[i] || e.w < .04f) continue;
        if (m && e.u == edges[m-1].u && e.v == edges[m-1].v) {
            auto& prev = edges[m-1];
            if (prev.k && e.k) {
                if (e.w > prev.w) prev = e;
            } else {
                auto ray = prev.k ? prev : e, sheet = prev.k ? e : prev;
                Vec d = p[e.v] - p[e.u];
                float r = ray.k > 0 ? d.dot(normal[e.u]) : -d.dot(normal[e.v]);
                prev = r >= 6 && ray.w > .8f*sheet.w ? ray : sheet;
            }
        } else edges[m++] = e;
    }
    py::array_t<int32_t> u(m), v(m), k(m);
    py::array_t<float> w(m);
    py::array_t<uint8_t> kind(m);
    for (size_t i = 0; i < m; ++i) {
        u.mutable_data()[i] = edges[i].u;
        v.mutable_data()[i] = edges[i].v;
        k.mutable_data()[i] = edges[i].k;
        w.mutable_data()[i] = edges[i].w;
        kind.mutable_data()[i] = edges[i].k != 0;
    }
    py::dict result;
    result["u"] = u;
    result["v"] = v;
    result["k"] = k;
    result["w"] = w;
    result["kind"] = kind;
    return result;
}
}

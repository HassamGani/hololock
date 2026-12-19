#pragma once

#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <vector>
#include <unordered_map>

namespace hololock_mesh {
namespace py = pybind11;
template <typename T>
using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

template <typename F>
void parallel_for(int count, F fn) {
    std::atomic<int> next{0};
    auto run = [&] {
        for (;;) {
            const int i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= count) break;
            fn(i);
        }
    };
    std::vector<std::jthread> workers;
    for (int i = 1; i < std::min(4, count); ++i) workers.emplace_back(run);
    run();
}

struct Point {
    float x, y, z;
    Point operator+(Point p) const { return {x + p.x, y + p.y, z + p.z}; }
    Point operator-(Point p) const { return {x - p.x, y - p.y, z - p.z}; }
    Point operator*(float s) const { return {x * s, y * s, z * s}; }
    float dot(Point p) const { return x * p.x + y * p.y + z * p.z; }
    float length() const { return std::sqrt(dot(*this)); }
};

inline Point xyz(const float* p, int i) {
    return {p[3*i], p[3*i+1], p[3*i+2]};
}

inline void check_xyz(const Array<float>& a, int count) {
    if (a.ndim() != 2 || a.shape(1) != 3 || a.shape(0) != count)
        throw py::value_error("Expected matching (N,3) point arrays");
}

struct Adam {
    float m = 0, v = 0;
    float update(float gradient, float lr, float epsilon) {
        m += 0.1f * (gradient - m);
        v += 0.001f * (gradient * gradient - v);
        return lr * m / (std::sqrt(v) + epsilon);
    }
};

struct Step {
    float lr, epsilon;
    Step(int t, float rate) {
        const float correction = std::sqrt(1.0 - std::pow(0.999, t));
        lr = rate * correction / (1.0 - std::pow(0.9, t));
        epsilon = 1.e-8f * correction;
    }
};

inline py::tuple optimize(
    const Array<float>& positions, const Array<float>& normals,
    const Array<float>& target, const Array<float>& confidence,
    const Array<int>& edge_a, const Array<int>& edge_b, const Array<float>& weights,
    const Array<int>& bar_a, const Array<int>& bar_b,
    const std::vector<int>& offsets, const std::vector<int>& edge_offsets,
    std::array<int,3> shape, float step, float d_min, int iterations
) {
    const int count = target.size(), edges = edge_a.size(), barriers = bar_a.size();
    check_xyz(positions, count);
    check_xyz(normals, count);
    if (confidence.size() != count || edge_b.size() != edges || weights.size() != edges ||
        bar_b.size() != barriers || offsets.empty() || offsets.size() != edge_offsets.size() ||
        offsets.front() != 0 || offsets.back() != count || !std::is_sorted(offsets.begin(), offsets.end()) ||
        edge_offsets.front() != 0 || edge_offsets.back() != edges ||
        !std::is_sorted(edge_offsets.begin(), edge_offsets.end()))
        throw py::value_error("Invalid mesh array lengths or sheet boundaries");
    const int *a = edge_a.data(), *b = edge_b.data(), *u = bar_a.data(), *v = bar_b.data();
    const int sheets = static_cast<int>(offsets.size()) - 1;
    for (int s = 0; s < sheets; ++s) {
        for (int j = edge_offsets[s]; j < edge_offsets[s+1]; ++j) {
            if (std::min(a[j], b[j]) < offsets[s] || std::max(a[j], b[j]) >= offsets[s+1])
                throw py::value_error("Mesh edge outside its sheet");
        }
    }
    for (int j = 0; j < barriers; ++j) {
        if (std::min(u[j], v[j]) < 0 || std::max(u[j], v[j]) >= count)
            throw py::value_error("Invalid barrier endpoint");
    }
    py::array_t<float> result({count, 3});
    float* out = result.mutable_data();
    int violations = 0;
    const float *t = target.data(), *c = confidence.data(), *w = weights.data();
    const float *p0 = positions.data(), *n0 = normals.data();
    {
        py::gil_scoped_release release;
        std::vector<Point> p(count), n(count), cur(count), grad(count);
        std::vector<float> delta(count), g(count), rest(edges);
        std::vector<Adam> adam(count);
        for (int i = 0; i < count; ++i) {
            p[i] = xyz(p0, i);
            n[i] = xyz(n0, i);
        }
        for (int j = 0; j < edges; ++j) rest[j] = (p[b[j]] - p[a[j]]).length();

        // Accumulate exact derivatives of the four mean energies along each vertex normal.
        const float data_scale = 2.0f / std::max(1, count);
        const float edge_scale = 1.0f / std::max(1, edges);
        const float bar_scale = 36.0f / std::max(1, barriers);
        // Whole sheets have disjoint edges. Both owners read a cross-sheet contact
        // in its original order, but each writes only its own endpoint's gradient.
        const int lanes = count < 8192 ? 1 : std::min(4, sheets);
        std::array<int,5> split{};
        split[lanes] = sheets;
        for (int k = 1; k < lanes; ++k) {
            const int target_node = int(int64_t(count) * k / lanes);
            split[k] = std::lower_bound(offsets.begin(), offsets.end(), target_node) - offsets.begin();
        }
        std::array<std::vector<int>,4> contacts;
        for (int k = 0; k < lanes; ++k) {
            const int lo = offsets[split[k]], hi = offsets[split[k+1]];
            for (int j = 0; j < barriers; ++j)
                if ((lo <= u[j] && u[j] < hi) || (lo <= v[j] && v[j] < hi))
                    contacts[k].push_back(j);
        }
        std::barrier<> phase(lanes);
        auto solve = [&](int k) {
            const int lo = offsets[split[k]], hi = offsets[split[k+1]];
            const int start = edge_offsets[split[k]], end = edge_offsets[split[k+1]];
            for (int iter = 1; iter <= iterations; ++iter) {
                for (int i = lo; i < hi; ++i) {
                    const float diff = delta[i] - t[i];
                    g[i] = data_scale * c[i] * diff / std::sqrt(diff * diff + 0.25f);
                    cur[i] = p[i] + n[i] * delta[i];
                }
                for (int j = start; j < end; ++j) {
                    const int l = a[j], r = b[j];
                    const Point d = cur[r] - cur[l];
                    const float len = d.length();
                    const float iso = len > 0 ? 0.5f * (len - rest[j]) / len : 0.f;
                    const float smooth = 2.4f * w[j] * (delta[r] - delta[l]);
                    g[l] -= edge_scale * (smooth + iso * d.dot(n[l]));
                    g[r] += edge_scale * (smooth + iso * d.dot(n[r]));
                }
                if (lanes > 1 && barriers) phase.arrive_and_wait();
                for (int j : contacts[k]) {
                    const int l = u[j], r = v[j];
                    const float gap = d_min - (cur[r] - cur[l]).dot(n[l]);
                    if (gap > 0) {
                        if (lo <= l && l < hi) g[l] += bar_scale * gap * n[l].dot(n[l]);
                        if (lo <= r && r < hi) g[r] -= bar_scale * gap * n[l].dot(n[r]);
                    }
                }
                const Step update(iter, 0.18f);
                for (int i = lo; i < hi; ++i)
                    delta[i] = std::clamp(delta[i] - adam[i].update(g[i], update.lr, update.epsilon), -3.f, 3.f);
                if (lanes > 1 && barriers) phase.arrive_and_wait();
            }
        };
        {
            std::vector<std::jthread> workers;
            workers.reserve(lanes-1);
            try {
                for (int k = 1; k < lanes; ++k) workers.emplace_back(solve, k);
            } catch (...) {
                for (int k = int(workers.size()); k < lanes; ++k) phase.arrive_and_drop();
                throw;
            }
            solve(0);
        }
        for (int i = 0; i < count; ++i) cur[i] = p[i] + n[i] * delta[i];
        for (int j = 0; j < barriers; ++j)
            violations += (cur[v[j]] - cur[u[j]]).dot(n[u[j]]) < d_min - 0.2f;

        auto clip = [&](Point pt) {
            return Point{std::clamp(pt.x, 0.f, shape[2]-1.f),
                         std::clamp(pt.y, 0.f, shape[1]-1.f),
                         std::clamp(pt.z, 0.f, shape[0]-1.f)};
        };
        std::vector<std::array<Adam,3>> moments(count);
        for (int i = 0; i < count; ++i) p[i] = cur[i] = clip(cur[i]);
        parallel_for(sheets, [&](int s) {
            const int lo = offsets[s], hi = offsets[s+1];
            const int start = edge_offsets[s], end = edge_offsets[s+1];
            if (hi-lo < 24 || start == end) return;
            const float length_scale = 15.f / (end - start);
            const float anchor_scale = 1.f / (hi - lo);
            for (int iter = 1; iter <= 64; ++iter) {
                const Step update(iter, 0.13f);
                for (int i = lo; i < hi; ++i) {
                    const Point d = cur[i] - p[i];
                    grad[i] = (n[i] * (24.f * d.dot(n[i])) + d * 0.36f) * anchor_scale;
                }
                for (int j = start; j < end; ++j) {
                    const int l = a[j], r = b[j];
                    const Point d = cur[r] - cur[l];
                    const float len = d.length();
                    if (len == 0) continue;
                    const Point force = d * (length_scale * (len - step) / len);
                    grad[l] = grad[l] - force;
                    grad[r] = grad[r] + force;
                }
                for (int i = lo; i < hi; ++i) {
                    cur[i].x -= moments[i][0].update(grad[i].x, update.lr, update.epsilon);
                    cur[i].y -= moments[i][1].update(grad[i].y, update.lr, update.epsilon);
                    cur[i].z -= moments[i][2].update(grad[i].z, update.lr, update.epsilon);
                }
            }
        });
        for (int i = 0; i < count; ++i) {
            const Point pt = clip(cur[i]);
            out[i*3] = pt.x;
            out[i*3+1] = pt.y;
            out[i*3+2] = pt.z;
        }
    }
    return py::make_tuple(result, violations);
}

inline py::array_t<float> sample_rays(
    const Array<float>& volume, const Array<float>& positions,
    const Array<float>& normals, const Array<float>& offsets
) {
    const int count = positions.size() / 3;
    check_xyz(positions, count);
    check_xyz(normals, count);
    if (volume.ndim() != 3 || volume.size() == 0 || offsets.ndim() != 2 ||
        (offsets.shape(0) != 1 && offsets.shape(0) != count))
        throw py::value_error("Expected nonempty volume and shared or per-point offsets");
    const int samples = offsets.shape(1);
    const int stride = offsets.shape(0) == 1 ? 0 : samples;
    const int z = volume.shape(0), y = volume.shape(1), x = volume.shape(2);
    const float *data = volume.data(), *p = positions.data(), *n = normals.data(), *t = offsets.data();
    py::array_t<float> result({count, samples});
    float* out = result.mutable_data();
    py::gil_scoped_release release;
    parallel_for((count + 1023)/1024, [&](int block) {
        for (int i = block*1024; i < std::min(count, (block+1)*1024); ++i) {
            const Point point = xyz(p, i), normal = xyz(n, i);
            for (int k = 0; k < samples; ++k) {
                const Point q = point + normal * t[i*stride+k];
                auto bound = [](float f, int size) {
                    return std::max(0.f, std::min(f, size - 1.001f));
                };
                const float px = bound(q.x,x), py = bound(q.y,y), pz = bound(q.z,z);
                const int ix = int(px), iy = int(py), iz = int(pz);
                const double dx = px-ix, dy = py-iy, dz = pz-iz;
                auto slice = [&](int z0) {
                    auto row = [&](int y0) {
                        const float* r = data + (std::size_t(z0) * y + y0) * x;
                        return r[ix] * (1-dx) + r[std::min(ix+1,x-1)] * dx;
                    };
                    return row(iy) * (1-dy) + row(std::min(iy+1,y-1)) * dy;
                };
                out[i*samples+k] = slice(iz) * (1-dz) + slice(std::min(iz+1,z-1)) * dz;
            }
        }
    });
    return result;
}

using Cell = std::array<int, 3>;
struct CellHash {
    std::size_t operator()(const Cell& c) const {
        return c[0]*73856093u ^ c[1]*19349663u ^ c[2]*83492791u;
    }
};

inline py::array_t<float> clearances(
    const Array<float>& positions, const Array<float>& normals, const Array<int>& sheet,
    const Array<std::int64_t>& neighbors, float half, bool adaptive
) {
    const int count = sheet.size();
    check_xyz(positions, count);
    check_xyz(normals, count);
    if (neighbors.ndim() != 2 || neighbors.shape(0) != count || !(half > 0 && std::isfinite(half)))
        throw py::value_error("Invalid neighbor matrix or half slab");
    const int k = neighbors.shape(1);
    const auto* idx = neighbors.data();
    const int* sid = sheet.data();
    const float *pts = positions.data(), *nrm = normals.data();
    py::array_t<float> result({count, 4});
    float* out = result.mutable_data();
    py::gil_scoped_release release;
    const float width = 2.f * half;
    auto cell = [width](Point p) {
        return Cell{int(std::floor(p.x / width)), int(std::floor(p.y / width)), int(std::floor(p.z / width))};
    };
    std::unordered_map<Cell, std::vector<int>, CellHash> bins;
    if (adaptive) {
        for (int i = 0; i < count; ++i) {
            Point p = xyz(pts, i);
            if (!(std::max({std::abs(p.x), std::abs(p.y), std::abs(p.z)}) / width < 1.e9f))
                throw std::invalid_argument("Mesh coordinates outside spatial index range");
            bins[cell(p)].push_back(i);
        }
    }
    const auto& cells = bins;
    parallel_for((count + 1023)/1024, [&](int block) {
        for (int i = block * 1024; i < std::min(count, (block+1)*1024); ++i) {
            const Point p = xyz(pts, i), n = xyz(nrm, i);
            float *bounds = out + 4*i;
            // Keep the original 20-neighbor cone distances for the common bleed metric.
            bounds[0] = bounds[1] = 2.5f * half;
            for (int off = 0; off < k; ++off) {
                const auto j = idx[i*k+off];
                if (j < 0 || j >= count || sid[i] == sid[j]) continue;
                const Point d = xyz(pts,j) - p;
                const float proj = d.dot(n);
                if (std::abs(proj) >= 2.5f && d.dot(d) - proj*proj <= 5.5f * 5.5f) {
                    float& bound = bounds[proj > 0];
                    bound = std::min(bound, std::abs(proj));
                }
            }
            bounds[2] = bounds[0];
            bounds[3] = bounds[1];
            if (!adaptive) continue;
            // Along p + t*n the bisector with p+d lies at t = |d|²/(2 n·d).
            // Any competitor within the slab is at most two half-widths away.
            auto [x, y, z] = cell(p);
            for (int iz = z-1; iz <= z+1; ++iz)
            for (int iy = y-1; iy <= y+1; ++iy)
            for (int ix = x-1; ix <= x+1; ++ix) {
                const auto iter = cells.find({ix, iy, iz});
                if (iter == cells.end()) continue;
                for (int j : iter->second) {
                    if (sid[j] == sid[i]) continue;
                    const Point d = xyz(pts,j) - p;
                    const float d2 = d.dot(d);
                    if (d2 == 0) {
                        bounds[2] = bounds[3] = 0;
                        continue;
                    }
                    if (d2 > width * width) continue;
                    const float proj = d.dot(n);
                    if (proj == 0) continue;
                    float& bound = bounds[2 + (proj > 0)];
                    bound = std::min(bound, d2 / std::abs(proj));
                }
            }
        }
    });
    return result;
}
} // namespace hololock_mesh

inline void bind_mesh(pybind11::module_& m) {
    m.def("optimize_mesh", &hololock_mesh::optimize);
    m.def("sample_rays", &hololock_mesh::sample_rays);
    m.def("mesh_clearances", &hololock_mesh::clearances);
}

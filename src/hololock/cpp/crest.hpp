#pragma once

#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace crest {
namespace py = pybind11;
using Volume = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Tensor = std::array<Volume, 6>;
using Index = py::ssize_t;

inline auto histogram(const py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>& ct) {
    std::array<Index, 256> counts{};
    const auto* values = ct.data();
    const Index size = ct.size();
    py::gil_scoped_release release;
    for (Index i = 0; i < size; ++i) ++counts[values[i]];
    return counts;
}

template<typename F>
void parallel(Index size, F task) {
    if (size < 256) return task(0, size);
    std::array<std::thread, 3> workers;
    try {
        for (int i = 0; i < 3; ++i)
            workers[i] = std::thread(task, size*i/4, size*(i+1)/4);
        task(size*3/4, size);
    } catch (...) {
        for (auto& t : workers) if (t.joinable()) t.join();
        throw;
    }
    for (auto& t : workers) t.join();
}

// Separate the replicated border from the contiguous interior so each tap vectorizes over x.
template<int K>
void filter(const float* in, float* out, const float* weights, Index z, Index y, Index x, int axis) {
    constexpr int r = K / 2;
    const Index stride = axis == 0 ? y*x : x;
    const Index height = axis == 0 ? z : y;
    parallel(z*y, [=](Index start, Index end) {
        for (Index row = start; row < end; ++row) {
            float* dst = out + row*x;
            const float* src = in + row*x;
            Index lo = 0, hi = x;
            const float* lines[K];
            if (axis == 2) {
                lo = std::min<Index>(r, x);
                hi = std::max(lo, x - r);
                auto border = [&](Index i) {
                    float val = 0;
                    for (int k = 0; k < K; ++k)
                        val += weights[k]*src[std::clamp<Index>(i+k-r, 0, x-1)];
                    dst[i] = val;
                };
                for (Index i = 0; i < lo; ++i) border(i);
                for (Index i = hi; i < x; ++i) border(i);
                if (lo == hi) continue;
                for (int k = 0; k < K; ++k) lines[k] = src+k;
            } else {
                const Index q = axis == 0 ? row/y : row%y;
                for (int k = 0; k < K; ++k)
                    lines[k] = src + (std::clamp<Index>(q+k-r, 0, height-1) - q)*stride;
            }
            for (Index i = 0; i < hi-lo; ++i) {
                float val = 0;
                for (int k = 0; k < K; ++k) val += weights[k]*lines[k][i];
                dst[i+lo] = val;
            }
        }
    });
}

inline Volume convolve(const Volume& src, const Volume& kernel, int axis) {
    if (src.ndim() != 3 || src.size() == 0 || kernel.ndim() != 1 || axis < 0 || axis > 2)
        throw py::value_error("Expected nonempty 3D volume, 1D Gaussian kernel and axis 0..2");
    Index z = src.shape(0), y = src.shape(1), x = src.shape(2);
    Volume dst({z,y,x});
    const auto* data = src.data();
    const auto* w = kernel.data();
    auto* output = dst.mutable_data();
    py::gil_scoped_release release;
    switch (kernel.size()) {
        case 7:  filter<7>(data, output, w, z,y,x,axis); break;
        case 13: filter<13>(data, output, w, z,y,x,axis); break;
        case 17: filter<17>(data, output, w, z,y,x,axis); break;
        default: throw std::invalid_argument("Unsupported Gaussian kernel length");
    }
    return dst;
}

inline std::array<const float*,6> components(const Tensor& tensor) {
    std::array<const float*,6> data{};
    for (size_t k=0; k<data.size(); ++k) {
        const auto& a = tensor[k];
        if (a.ndim()!=3 || !a.size() || !std::equal(a.shape(), a.shape()+3, tensor[0].shape()))
            throw py::value_error("Expected six matching nonempty 3D tensors");
        data[k] = a.data();
    }
    return data;
}

struct Symmetric {
    double a, b, c, d, e, f;
    Symmetric(const std::array<const float*,6>& v, Index i) :
        a(v[0][i]), b(v[1][i]), c(v[2][i]), d(v[3][i]), e(v[4][i]), f(v[5][i]) {}

    double norm2() const { return a*a+b*b+c*c+2*(d*d+e*e+f*f); }

    // Cardano eigenvalues for a real symmetric matrix, in increasing order.
    std::array<double,3> eigenvalues() const {
        const double t = (a+b+c)/3;
        const double u = a-t, v = b-t, w = c-t;
        const double p = std::sqrt((u*u+v*v+w*w+2*(d*d+e*e+f*f))/6);
        if (p == 0) return {t,t,t};
        const double det = u*(v*w-f*f) - d*(d*w-e*f) + e*(d*f-e*v);
        const double angle = std::acos(std::clamp(det/(2*p*p*p), -1., 1.))/3;
        const double hi = t+2*p*std::cos(angle);
        const double lo = t+2*p*std::cos(angle+2*std::numbers::pi/3);
        return {lo, 3*t-lo-hi, hi};
    }

    void normal(double hi, float* out) const {
        // Use the largest diagonal cofactor to choose a stable column of adj(A - hi I).
        const double x = a-hi, y = b-hi, z = c-hi;
        const double xx = y*z-f*f, yy = x*z-e*e, zz = x*y-d*d;
        double u, v, w;
        if (xx >= yy && xx >= zz) {
            u = xx; v = e*f-d*z; w = d*f-e*y;
        } else if (yy >= zz) {
            u = e*f-d*z; v = yy; w = e*d-f*x;
        } else {
            u = d*f-e*y; v = e*d-f*x; w = zz;
        }
        double n = std::sqrt(u*u+v*v+w*w);
        if (n == 0) {
            out[0] = out[1] = 0; out[2] = 1;
        } else {
            out[0] = u/n; out[1] = v/n; out[2] = w/n;
        }
    }
};

inline Volume sheetness(const Tensor& hessian, float scale) {
    if (!std::isfinite(scale) || scale<=0) throw py::value_error("Expected positive Hessian scale");
    const auto data = components(hessian);
    const Index z=hessian[0].shape(0), y=hessian[0].shape(1), x=hessian[0].shape(2);
    Volume result({z,y,x});
    auto* plate = result.mutable_data();
    py::gil_scoped_release release;
    std::vector<float> sample;
    sample.reserve(((z+1)/2)*((y+1)/2)*((x+1)/2));
    for (Index k=0; k<z; k+=2)
        for (Index j=0; j<y; j+=2)
            for (Index i=0; i<x; i+=2)
                sample.push_back(scale*std::sqrt(Symmetric(data,(k*y+j)*x+i).norm2()));
    const double q = (sample.size()-1)*0.75;
    const size_t upper = static_cast<size_t>(std::ceil(q));
    auto it = sample.begin()+upper;
    std::nth_element(sample.begin(), it, sample.end());
    const double lower = upper > q ? *std::max_element(sample.begin(), it) : *it;
    const double threshold = std::max(0.25, *it + (upper-q)*(lower-*it));
    const double strength = scale*scale/(2*threshold*threshold);
    parallel(z*y*x, [=](Index start, Index end) {
        for (Index i=start; i<end; ++i) {
            Symmetric h(data,i);
            auto [lo,mid,hi] = h.eigenvalues();
            plate[i] = 0;
            if (lo >= 0) continue;
            const double ratio = (mid*mid+hi*hi)/std::max(lo*lo, 1e-12/(scale*scale));
            plate[i] = std::exp(-ratio/(2*0.45*0.45))*(1-std::exp(-h.norm2()*strength));
        }
    });
    return result;
}

inline py::tuple coarse_frames(const Tensor& tensor) {
    const auto data = components(tensor);
    const Index z=tensor[0].shape(0), y=tensor[0].shape(1), x=tensor[0].shape(2);
    const Index nz=(z+1)/2, ny=(y+1)/2, nx=(x+1)/2;
    Volume normal({nz,ny,nx,Index(3)}), planarity({nz,ny,nx});
    auto* n = normal.mutable_data();
    auto* p = planarity.mutable_data();
    {
        py::gil_scoped_release release;
        parallel(nz*ny, [=](Index start, Index end) {
            for (Index row=start; row<end; ++row) {
                Index base = (row/ny*y+row%ny)*2*x;
                for (Index i=0; i<nx; ++i) {
                    Symmetric a(data,base+2*i);
                    const auto eig = a.eigenvalues();
                    const double hi = std::max(eig[2],0.);
                    p[row*nx+i] = (hi-std::max(eig[1],0.))/(hi+1e-6);
                    a.normal(hi,n+3*(row*nx+i));
                }
            }
        });
    }
    return py::make_tuple(normal,planarity);
}

inline py::array_t<bool> deduplicate(const Volume& positions, py::array_t<Index> order) {
    if (positions.ndim()!=2 || positions.shape(1)!=3 || order.ndim()!=1 || order.size()!=positions.shape(0))
        throw py::value_error("Expected N x 3 positions and N indices");
    py::array_t<bool> keep(order.size());
    std::fill_n(keep.mutable_data(), order.size(), false);
    const auto p = positions.unchecked<2>();
    const auto idx = order.unchecked<1>();
    auto valid = keep.mutable_unchecked<1>();
    std::unordered_map<int64_t, Index> seen;
    seen.reserve(order.size());
    constexpr int64_t sy = 1LL<<20, sz = sy*sy;
    for (Index k=0; k<order.size(); ++k) {
        Index i = idx(k);
        if (i<0 || i>=order.size()) throw py::index_error("Invalid surfel index");
        int64_t key = 0;
        for (int d=2; d>=0; --d) {
            if (!(p(i,d)>=0 && p(i,d)<2.5*sy-5)) throw py::value_error("Invalid surfel position");
            key = key*sy+static_cast<int64_t>(p(i,d)/2.5);
        }
        valid(i) = true;
        for (int dz=-1; dz<=1 && valid(i); ++dz)
            for (int dy=-1; dy<=1 && valid(i); ++dy)
                for (int dx=-1; dx<=1; ++dx) {
                    auto it = seen.find(key+dz*sz+dy*sy+dx);
                    if (it==seen.end()) continue;
                    Index j = it->second;
                    float x=p(i,0)-p(j,0), y=p(i,1)-p(j,1), z=p(i,2)-p(j,2);
                    if (x*x+y*y+z*z<2.1*2.1) {
                        valid(i) = false;
                        break;
                    }
                }
        if (valid(i)) seen[key] = i;
    }
    return keep;
}
} // namespace crest

inline void bind_crest(pybind11::module_& m) {
    m.def("crest_histogram", &crest::histogram);
    m.def("crest_convolve", &crest::convolve);
    m.def("crest_sheetness", &crest::sheetness);
    m.def("crest_coarse_frames", &crest::coarse_frames);
    m.def("crest_deduplicate", &crest::deduplicate);
}

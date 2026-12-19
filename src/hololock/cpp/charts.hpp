#pragma once

#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <unordered_set>
#include <vector>

namespace charts {
namespace py = pybind11;
template<class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

inline auto partition(Array<float> pos, Array<float> normals, Array<int> sid,
                      Array<int> u, Array<int> v, Array<float> weights,
                      int minimum, float coherence) {
    const int n = sid.size();
    if (sid.ndim()!=1 || pos.ndim()!=2 || pos.shape(1)!=3 || pos.shape(0)!=n ||
        normals.ndim()!=2 || normals.shape(1)!=3 || normals.shape(0)!=n ||
        u.ndim()!=1 || v.ndim()!=1 || weights.ndim()!=1 ||
        v.size()!=u.size() || weights.size()!=u.size() || minimum<1)
        throw py::value_error("Invalid chart input");
    const auto p = pos.unchecked<2>(), normal = normals.unchecked<2>();
    const int *s = sid.data(), *a = u.data(), *b = v.data();
    const float *w = weights.data();
    std::vector<int> parent(n), size(n,1), order;
    std::vector<std::array<float,3>> axis(n);
    std::vector<std::unordered_set<int>> conflicts(n);
    std::iota(parent.begin(),parent.end(),0);
    for (int i=0; i<n; ++i) {
        for (int k=0; k<3; ++k) axis[i][k] = normal(i,k);
    }

    // Sweep each sheet separately. Two facing layers may carry the same winding
    // after the L1 solve but must never be projected onto the same UV chart.
    auto sweep = parent;
    std::sort(sweep.begin(),sweep.end(),[&](int i,int j) {
        return s[i]!=s[j] ? s[i]<s[j] : p(i,2)<p(j,2);
    });
    constexpr float radius = 20;
    for (int l=0; l<n; ++l) {
        const int i = sweep[l];
        if (s[i]<0) continue;
        for (int r=l+1; r<n; ++r) {
            const int j = sweep[r];
            if (s[j]!=s[i] || p(j,2)-p(i,2)>radius) break;
            float dist2=0, projection=0, cosine=0;
            for (int k=0; k<3; ++k) {
                const float d = p(j,k)-p(i,k);
                dist2 += d*d;
                projection += d*(normal(i,k)+normal(j,k))*0.5f;
                cosine += normal(i,k)*normal(j,k);
            }
            if (dist2 <= radius*radius && cosine>0.6f && std::abs(projection)>3.6f &&
                projection*projection > 0.75f*0.75f*dist2) {
                conflicts[i].insert(j);
                conflicts[j].insert(i);
            }
        }
    }
    auto root = [&](int i) {
        while (parent[i]!=i) {
            parent[i]=parent[parent[i]];
            i=parent[i];
        }
        return i;
    };
    for (int e=0; e<u.size(); ++e) {
        if (a[e]<0 || b[e]<0 || a[e]>=n || b[e]>=n)
            throw py::value_error("Invalid chart endpoint");
        if (s[a[e]]>=0 && s[a[e]]==s[b[e]]) order.push_back(e);
    }
    std::stable_sort(order.begin(),order.end(),[&](int i,int j){return w[i]>w[j];});
    for (int e:order) {
        int i=root(a[e]), j=root(b[e]);
        if (i==j || conflicts[i].contains(j)) continue;
        if (size[i]<size[j]) std::swap(i,j);
        float sum2=0;
        for (int k=0; k<3; ++k) {
            float c=axis[i][k]+axis[j][k];
            sum2+=c*c;
        }
        const float bound = coherence*(size[i]+size[j]);
        if (sum2 < bound*bound) continue;
        parent[j]=i;
        size[i]+=size[j];
        for (int k=0; k<3; ++k) axis[i][k]+=axis[j][k];
        for (int z:conflicts[j]) {
            conflicts[z].erase(j);
            conflicts[z].insert(i);
            conflicts[i].insert(z);
        }
    }
    std::vector<int> ids(n,-1), roots;
    for (int i=0; i<n; ++i)
        if (s[i]>=0 && root(i)==i && size[i]>=minimum) roots.push_back(i);
    std::stable_sort(roots.begin(),roots.end(),[&](int i,int j){return size[i]>size[j];});
    int next=0;
    for (int i:roots) ids[i]=next++;
    py::array_t<int> result(n);
    for (int i=0; i<n; ++i) result.mutable_data()[i]=ids[root(i)];
    return result;
}
}
inline void bind_charts(pybind11::module_& m) {
    m.def("partition_charts", &charts::partition);
}

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace flatten {

inline std::tuple<py::array_t<float>, py::array_t<float>, py::array_t<bool>>
rasterize_uv_mesh_cpp(
    py::array_t<double, py::array::c_style | py::array::forcecast> uv_arr,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> faces_arr,
    py::array_t<float, py::array::c_style | py::array::forcecast> xyz_arr,
    py::array_t<float, py::array::c_style | py::array::forcecast> nrm_arr,
    double u_min,
    double v_min,
    double step_vx,
    int H,
    int W) {
    if (uv_arr.ndim() != 2 || uv_arr.shape(1) != 2)
        throw py::value_error("Expected uv of shape (V, 2)");
    if (faces_arr.ndim() != 2 || faces_arr.shape(1) != 3)
        throw py::value_error("Expected faces of shape (F, 3)");
    const py::ssize_t n_verts = uv_arr.shape(0);
    const py::ssize_t n_faces = faces_arr.shape(0);
    if (xyz_arr.ndim() != 2 || xyz_arr.shape(0) != n_verts || xyz_arr.shape(1) != 3)
        throw py::value_error("Expected xyz of shape (V, 3)");
    if (nrm_arr.ndim() != 2 || nrm_arr.shape(0) != n_verts || nrm_arr.shape(1) != 3)
        throw py::value_error("Expected nrm of shape (V, 3)");
    if (H <= 0 || W <= 0 || !(step_vx > 0.0) || !std::isfinite(step_vx))
        throw py::value_error("Expected positive H, W, and finite step_vx");

    py::array_t<float> xyz_out({H, W, 3});
    py::array_t<float> nrm_out({H, W, 3});
    py::array_t<bool> valid_out({H, W});

    float* p_xyz_out = xyz_out.mutable_data();
    float* p_nrm_out = nrm_out.mutable_data();
    bool* p_val_out = valid_out.mutable_data();

    const py::ssize_t n_px = static_cast<py::ssize_t>(H) * static_cast<py::ssize_t>(W);
    for (py::ssize_t i = 0; i < n_px; ++i) {
        p_xyz_out[3 * i + 0] = -1.0f;
        p_xyz_out[3 * i + 1] = -1.0f;
        p_xyz_out[3 * i + 2] = -1.0f;
        p_nrm_out[3 * i + 0] = 0.0f;
        p_nrm_out[3 * i + 1] = 0.0f;
        p_nrm_out[3 * i + 2] = 0.0f;
        p_val_out[i] = false;
    }

    const double* p_uv = uv_arr.data();
    const int32_t* p_f = faces_arr.data();
    const float* p_xyz = xyz_arr.data();
    const float* p_nrm = nrm_arr.data();
    const double inv_step = 1.0 / step_vx;
    constexpr double kEps = 1e-4;

    for (py::ssize_t fi = 0; fi < n_faces; ++fi) {
        const int32_t ia = p_f[3 * fi + 0];
        const int32_t ib = p_f[3 * fi + 1];
        const int32_t ic = p_f[3 * fi + 2];
        if (ia < 0 || ib < 0 || ic < 0 ||
            ia >= n_verts || ib >= n_verts || ic >= n_verts) {
            continue;
        }

        const double ua = p_uv[2 * ia + 0], va = p_uv[2 * ia + 1];
        const double ub = p_uv[2 * ib + 0], vb = p_uv[2 * ib + 1];
        const double uc = p_uv[2 * ic + 0], vc = p_uv[2 * ic + 1];

        const double area2 = (ub - ua) * (vc - va) - (vb - va) * (uc - ua);
        if (std::fabs(area2) < 1e-12) continue;
        const double inv_area2 = 1.0 / area2;

        const double u_lo = std::min({ua, ub, uc});
        const double u_hi = std::max({ua, ub, uc});
        const double v_lo = std::min({va, vb, vc});
        const double v_hi = std::max({va, vb, vc});

        int c0 = std::max(0, static_cast<int>(std::floor((u_lo - u_min) * inv_step - 1e-3)));
        int c1 = std::min(W - 1, static_cast<int>(std::ceil((u_hi - u_min) * inv_step + 1e-3)));
        int r0 = std::max(0, static_cast<int>(std::floor((v_lo - v_min) * inv_step - 1e-3)));
        int r1 = std::min(H - 1, static_cast<int>(std::ceil((v_hi - v_min) * inv_step + 1e-3)));
        if (c0 > c1 || r0 > r1) continue;

        for (int r = r0; r <= r1; ++r) {
            const double vp = v_min + static_cast<double>(r) * step_vx;
            const py::ssize_t row_off = static_cast<py::ssize_t>(r) * static_cast<py::ssize_t>(W);
            for (int c = c0; c <= c1; ++c) {
                const double up = u_min + static_cast<double>(c) * step_vx;
                const double w_b = ((up - ua) * (vc - va) - (vp - va) * (uc - ua)) * inv_area2;
                const double w_c = ((ub - ua) * (vp - va) - (vb - va) * (up - ua)) * inv_area2;
                const double w_a = 1.0 - w_b - w_c;

                if (w_a >= -kEps && w_b >= -kEps && w_c >= -kEps) {
                    double ca = std::max(0.0, w_a);
                    double cb = std::max(0.0, w_b);
                    double cc = std::max(0.0, w_c);
                    const double s = ca + cb + cc;
                    if (s <= 0.0) continue;
                    const double inv_s = 1.0 / s;
                    ca *= inv_s;
                    cb *= inv_s;
                    cc *= inv_s;

                    const py::ssize_t px = row_off + c;
                    p_xyz_out[3 * px + 0] = static_cast<float>(
                        ca * p_xyz[3 * ia + 0] + cb * p_xyz[3 * ib + 0] + cc * p_xyz[3 * ic + 0]);
                    p_xyz_out[3 * px + 1] = static_cast<float>(
                        ca * p_xyz[3 * ia + 1] + cb * p_xyz[3 * ib + 1] + cc * p_xyz[3 * ic + 1]);
                    p_xyz_out[3 * px + 2] = static_cast<float>(
                        ca * p_xyz[3 * ia + 2] + cb * p_xyz[3 * ib + 2] + cc * p_xyz[3 * ic + 2]);

                    double nx = ca * p_nrm[3 * ia + 0] + cb * p_nrm[3 * ib + 0] + cc * p_nrm[3 * ic + 0];
                    double ny = ca * p_nrm[3 * ia + 1] + cb * p_nrm[3 * ib + 1] + cc * p_nrm[3 * ic + 1];
                    double nz = ca * p_nrm[3 * ia + 2] + cb * p_nrm[3 * ib + 2] + cc * p_nrm[3 * ic + 2];
                    const double nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
                    if (nlen > 1e-12) {
                        const double inv_n = 1.0 / nlen;
                        nx *= inv_n;
                        ny *= inv_n;
                        nz *= inv_n;
                    }
                    p_nrm_out[3 * px + 0] = static_cast<float>(nx);
                    p_nrm_out[3 * px + 1] = static_cast<float>(ny);
                    p_nrm_out[3 * px + 2] = static_cast<float>(nz);
                    p_val_out[px] = true;
                }
            }
        }
    }

    return std::make_tuple(std::move(xyz_out), std::move(nrm_out), std::move(valid_out));
}

}  // namespace flatten

inline void bind_flatten(py::module_& m) {
    m.def("rasterize_uv_mesh", &flatten::rasterize_uv_mesh_cpp,
          py::arg("uv"), py::arg("faces"), py::arg("xyz"), py::arg("nrm"),
          py::arg("u_min"), py::arg("v_min"), py::arg("step_vx"),
          py::arg("H"), py::arg("W"),
          "Barycentric rasterization of a 2D UV triangle mesh onto a regular grid");
}

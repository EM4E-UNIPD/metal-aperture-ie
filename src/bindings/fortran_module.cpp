// pybind11 module metal_aperture_ie.core._fortran: the Fortran/OpenMP kernels
// of co-lib-IEoperators. Arrays are taken in Fortran (column-major) order, as
// the kernels expect; outputs are returned as Fortran-ordered NumPy arrays.
// Every kernel requires an explicit positive number of OpenMP threads.
// Use the Python wrappers of metal_aperture_ie.core.kernels, not this module.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <omp.h>

#include <cstdint>
#include <stdexcept>
#include <string>

extern "C" {
// C ABI adapters defined in fortran_c_bindings.F90.
void ie_project_rwg_modes(const double* triangle_x, const double* triangle_y,
                          const double* opposite_xy, const double* basis_signs,
                          int n_edges, const double* kx, const double* ky,
                          int n_modes, const double* quad_u,
                          const double* quad_v, const double* quad_weights,
                          int n_quad, int method_code, double phase_threshold,
                          int parity, int n_threads, double* bx, double* by,
                          std::int64_t* counts);
void ie_evaluate_static_ewald_real_block(
    const double* xy, int n_points, int first_target, int n_targets,
    double dim_x, double dim_y, double alpha, const double* image_p,
    const double* image_q, const double* image_sx, const double* image_sy,
    int n_images, int n_threads, int want_nn, int nn_rows, int nn_cols,
    double* kdd, double* knd, double* kdn, double* knn,
    double* elapsed_seconds);
void ie_p_tri_num_an(const double* NN, const int* FP, int nFaces, int nNodes,
                     int n_thread, double* P);
void ie_l_tri_num_an(const double* NN, const int* EP, int nEdges, int nNodes,
                     int n_thread, double eps, double* Matrix_L);
}

namespace py = pybind11;

namespace {

template <typename T>
using FArray = py::array_t<T, py::array::f_style | py::array::forcecast>;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

void require_threads(int n_threads) {
    require(n_threads >= 1, "n_threads must be a positive integer");
}

template <typename Array>
void require_shape(const Array& array, const char* name, py::ssize_t rows,
                   py::ssize_t cols) {
    require(array.ndim() == 2 && array.shape(0) == rows &&
                array.shape(1) == cols,
            std::string(name) + " must have shape (" + std::to_string(rows) +
                ", " + std::to_string(cols) + ")");
}

template <typename Array>
void require_size(const Array& array, const char* name, py::ssize_t size) {
    require(array.size() == size,
            std::string(name) + " must have " + std::to_string(size) +
                " entries");
}

py::array_t<double> fortran_matrix(py::ssize_t rows, py::ssize_t cols) {
    return py::array_t<double>(
        {rows, cols},
        {static_cast<py::ssize_t>(sizeof(double)),
         static_cast<py::ssize_t>(sizeof(double) * rows)});
}

py::tuple project_rwg_modes(FArray<double> triangle_x, FArray<double> triangle_y,
                            FArray<double> opposite_xy,
                            FArray<double> basis_signs, FArray<double> kx,
                            FArray<double> ky, FArray<double> quad_u,
                            FArray<double> quad_v, FArray<double> quad_weights,
                            int method_code, double phase_threshold,
                            int parity, int n_threads) {
    require(triangle_x.ndim() == 2 && triangle_x.shape(0) == 3 &&
                triangle_x.shape(1) % 2 == 0,
            "triangle_x must have shape (3, 2*n_edges)");
    const py::ssize_t n_supports = triangle_x.shape(1);
    require_shape(triangle_y, "triangle_y", 3, n_supports);
    require_shape(opposite_xy, "opposite_xy", 2, n_supports);
    require_size(basis_signs, "basis_signs", n_supports);
    require(kx.size() > 0, "at least one mode is required");
    require_size(ky, "ky", kx.size());
    require(quad_u.size() > 0, "the quadrature must not be empty");
    require_size(quad_v, "quad_v", quad_u.size());
    require_size(quad_weights, "quad_weights", quad_u.size());
    require(method_code >= 0 && method_code <= 2,
            "method_code must be 0 (hybrid), 1 (analytic) or 2 (duffy)");
    require(parity == 0 || parity == 1,
            "parity must be 0 (metal) or 1 (aperture, crossed parities)");
    require_threads(n_threads);

    const int n_edges = static_cast<int>(n_supports / 2);
    const int n_modes = static_cast<int>(kx.size());
    const int n_quad = static_cast<int>(quad_u.size());
    py::array_t<double> bx = fortran_matrix(n_edges, n_modes);
    py::array_t<double> by = fortran_matrix(n_edges, n_modes);
    py::array_t<std::int64_t> counts(2);
    {
        py::gil_scoped_release release;
        ie_project_rwg_modes(triangle_x.data(), triangle_y.data(),
                             opposite_xy.data(), basis_signs.data(), n_edges,
                             kx.data(), ky.data(), n_modes, quad_u.data(),
                             quad_v.data(), quad_weights.data(), n_quad,
                             method_code, phase_threshold, parity,
                             n_threads, bx.mutable_data(), by.mutable_data(),
                             counts.mutable_data());
    }
    return py::make_tuple(bx, by, counts);
}

py::tuple evaluate_static_ewald_real_block(
    FArray<double> xy, int first_target, int n_targets, double dim_x,
    double dim_y, double alpha, FArray<double> image_p, FArray<double> image_q,
    FArray<double> image_sx, FArray<double> image_sy, int n_threads,
    bool with_nn) {
    require(xy.ndim() == 2 && xy.shape(0) == 2, "xy must have shape (2, N)");
    const int n_points = static_cast<int>(xy.shape(1));
    require(first_target >= 1 && n_targets >= 1 &&
                first_target + n_targets - 1 <= n_points,
            "the target rows must lie inside xy");
    const int n_images = static_cast<int>(image_p.size());
    require_size(image_q, "image_q", n_images);
    require_size(image_sx, "image_sx", n_images);
    require_size(image_sy, "image_sy", n_images);
    require_threads(n_threads);
    py::array_t<double> kdd = fortran_matrix(n_targets, n_points);
    py::array_t<double> knd = fortran_matrix(n_targets, n_points);
    py::array_t<double> kdn = fortran_matrix(n_targets, n_points);
    // The Neumann-Neumann kernel only on request (1-by-1 placeholder
    // otherwise, not written by the kernel).
    const int nn_rows = with_nn ? n_targets : 1;
    const int nn_cols = with_nn ? n_points : 1;
    py::array_t<double> knn = fortran_matrix(nn_rows, nn_cols);
    double seconds = 0.0;
    {
        py::gil_scoped_release release;
        ie_evaluate_static_ewald_real_block(
            xy.data(), n_points, first_target, n_targets, dim_x, dim_y, alpha,
            image_p.data(), image_q.data(), image_sx.data(), image_sy.data(),
            n_images, n_threads, with_nn ? 1 : 0, nn_rows, nn_cols,
            kdd.mutable_data(), knd.mutable_data(), kdn.mutable_data(),
            knn.mutable_data(), &seconds);
    }
    if (with_nn) {
        return py::make_tuple(kdd, knd, kdn, knn, seconds);
    }
    return py::make_tuple(kdd, knd, kdn, py::none(), seconds);
}

// Same argument layout as the MATLAB MEX files P_mex_num_an(NN, FP, ...) and
// L_mex_sh_num_an(NN, EP, ...). Node IDs are one-based.
py::array_t<double> p_tri_num_an(FArray<double> NN, FArray<int> FP,
                                 int n_threads) {
    require(NN.ndim() == 2 && NN.shape(0) == 3,
            "NN must have shape (3, nNodes)");
    require(FP.ndim() == 2 && FP.shape(0) == 3,
            "FP must have shape (3, nFaces)");
    require_threads(n_threads);
    const int n_nodes = static_cast<int>(NN.shape(1));
    const int n_faces = static_cast<int>(FP.shape(1));
    py::array_t<double> P = fortran_matrix(n_faces, n_faces);
    {
        py::gil_scoped_release release;
        ie_p_tri_num_an(NN.data(), FP.data(), n_faces, n_nodes, n_threads,
                        P.mutable_data());
    }
    return P;
}

// Full RWGs and half-RWGs (EP(4, n) = 0): L_tri_num_an.
py::array_t<double> l_tri_num_an(FArray<double> NN, FArray<int> EP,
                                 int n_threads, double eps) {
    require(NN.ndim() == 2 && NN.shape(0) == 3,
            "NN must have shape (3, nNodes)");
    require(EP.ndim() == 2 && EP.shape(0) == 4,
            "EP must have shape (4, nEdges)");
    require_threads(n_threads);
    const int n_nodes = static_cast<int>(NN.shape(1));
    const int n_edges = static_cast<int>(EP.shape(1));
    py::array_t<double> L = fortran_matrix(n_edges, n_edges);
    {
        py::gil_scoped_release release;
        ie_l_tri_num_an(NN.data(), EP.data(), n_edges, n_nodes, n_threads,
                        eps, L.mutable_data());
    }
    return L;
}

}  // namespace

PYBIND11_MODULE(_fortran, m) {
    m.doc() = "Fortran/OpenMP kernels of co-lib-IEoperators (src/fortran)";
    m.def("project_rwg_modes", &project_rwg_modes, py::arg("triangle_x"),
          py::arg("triangle_y"), py::arg("opposite_xy"), py::arg("basis_signs"),
          py::arg("kx"), py::arg("ky"), py::arg("quad_u"), py::arg("quad_v"),
          py::arg("quad_weights"), py::arg("method_code"),
          py::arg("phase_threshold"), py::arg("parity"), py::arg("n_threads"),
          "Project the active RWGs onto cavity modes: (bx, by, counts), bx, "
          "by of shape (n_edges, n_modes), counts = [analytic, duffy] "
          "half-RWG moment evaluations. parity 0: bx = int f_x cos(kx x) "
          "sin(ky y), by = int f_y sin(kx x) cos(ky y); parity 1 (crossed): "
          "bx = int f_y cos(kx x) sin(ky y), by = int f_x sin(kx x) "
          "cos(ky y).");
    m.def("evaluate_static_ewald_real_block", &evaluate_static_ewald_real_block,
          py::arg("xy"), py::arg("first_target"), py::arg("n_targets"),
          py::arg("dim_x"), py::arg("dim_y"), py::arg("alpha"),
          py::arg("image_p"), py::arg("image_q"), py::arg("image_sx"),
          py::arg("image_sy"), py::arg("n_threads"),
          py::arg("with_nn") = false,
          "Screened real-space Ewald block: (Kdd, Knd, Kdn, Knn, seconds); "
          "Knn (every image with weight +1) only with with_nn, else None.");
    m.def("P_tri_num_an", &p_tri_num_an, py::arg("NN"), py::arg("FP"),
          py::arg("n_threads"),
          "Vacuum scalar-potential matrix between triangles (nFaces^2).");
    m.def("L_tri_num_an", &l_tri_num_an, py::arg("NN"), py::arg("EP"),
          py::arg("n_threads"), py::arg("eps"),
          "Vacuum vector-potential matrix between full RWGs and half-RWGs "
          "(EP[3] = 0) (nEdges^2).");
    m.def("omp_max_threads", []() { return omp_get_max_threads(); },
          "omp_get_max_threads() of the OpenMP runtime linked into the "
          "kernels (set by the last kernel call).");
}

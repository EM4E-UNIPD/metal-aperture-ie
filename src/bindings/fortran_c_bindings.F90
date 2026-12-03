! C ABI adapters around the Fortran/OpenMP kernels of co-lib-IEoperators
! (src/fortran). The adapters only pass scalars by value; the kernels
! receive the arrays unchanged.
module ie_c_bindings
  use iso_c_binding
  implicit none

  interface
    subroutine project_rwg_modes_openmp(triangle_x, triangle_y, opposite_xy, &
        basis_signs, n_edges, kx, ky, n_modes, quad_u, quad_v, &
        quad_weights, n_quad, method_code, phase_threshold, parity, &
        n_threads, bx, by, counts)
      import :: c_int, c_double, c_int64_t
      integer(c_int), intent(in) :: n_edges, n_modes, n_quad
      integer(c_int), intent(in) :: method_code, parity, n_threads
      real(c_double), intent(in) :: triangle_x(3, 2*n_edges)
      real(c_double), intent(in) :: triangle_y(3, 2*n_edges)
      real(c_double), intent(in) :: opposite_xy(2, 2*n_edges)
      real(c_double), intent(in) :: basis_signs(2*n_edges)
      real(c_double), intent(in) :: kx(n_modes), ky(n_modes)
      real(c_double), intent(in) :: quad_u(n_quad), quad_v(n_quad)
      real(c_double), intent(in) :: quad_weights(n_quad)
      real(c_double), intent(in) :: phase_threshold
      real(c_double), intent(out) :: bx(n_edges, n_modes), by(n_edges, n_modes)
      integer(c_int64_t), intent(out) :: counts(2)
    end subroutine project_rwg_modes_openmp

    subroutine evaluate_static_ewald_real_block_openmp(xy, n_points, &
        first_target, n_targets, dim_x, dim_y, alpha, image_p, image_q, &
        image_sx, image_sy, n_images, n_threads, want_nn, nn_rows, nn_cols, &
        kdd, knd, kdn, knn, elapsed_seconds)
      import :: c_int, c_double
      integer(c_int), intent(in) :: n_points, first_target, n_targets
      integer(c_int), intent(in) :: n_images, n_threads
      integer(c_int), intent(in) :: want_nn, nn_rows, nn_cols
      real(c_double), intent(in) :: xy(2, n_points), dim_x, dim_y, alpha
      real(c_double), intent(in) :: image_p(n_images), image_q(n_images)
      real(c_double), intent(in) :: image_sx(n_images), image_sy(n_images)
      real(c_double), intent(out) :: kdd(n_targets, n_points)
      real(c_double), intent(out) :: knd(n_targets, n_points)
      real(c_double), intent(out) :: kdn(n_targets, n_points)
      real(c_double), intent(out) :: knn(nn_rows, nn_cols)
      real(c_double), intent(out) :: elapsed_seconds
    end subroutine evaluate_static_ewald_real_block_openmp

    subroutine P_tri_num_an(NN, FP, nFaces, nNodes, n_thread, P)
      import :: c_int, c_double
      integer(c_int), intent(in) :: nFaces, nNodes, n_thread
      integer(c_int), intent(in) :: FP(3, nFaces)
      real(c_double), intent(in) :: NN(3, nNodes)
      real(c_double), intent(out) :: P(nFaces, nFaces)
    end subroutine P_tri_num_an

    subroutine L_tri_num_an(NN, EP, nEdges, nNodes, n_thread, eps, Matrix_L)
      import :: c_int, c_double
      integer(c_int), intent(in) :: nEdges, nNodes, n_thread
      integer(c_int), intent(in) :: EP(4, nEdges)
      real(c_double), intent(in) :: NN(3, nNodes), eps
      real(c_double), intent(out) :: Matrix_L(nEdges, nEdges)
    end subroutine L_tri_num_an
  end interface

contains

  subroutine ie_project_rwg_modes(triangle_x, triangle_y, opposite_xy, &
      basis_signs, n_edges, kx, ky, n_modes, quad_u, quad_v, quad_weights, &
      n_quad, method_code, phase_threshold, parity, n_threads, bx, by, &
      counts) bind(C, name="ie_project_rwg_modes")
    integer(c_int), value, intent(in) :: n_edges, n_modes, n_quad
    integer(c_int), value, intent(in) :: method_code, parity, n_threads
    real(c_double), value, intent(in) :: phase_threshold
    real(c_double), intent(in) :: triangle_x(3, 2*n_edges)
    real(c_double), intent(in) :: triangle_y(3, 2*n_edges)
    real(c_double), intent(in) :: opposite_xy(2, 2*n_edges)
    real(c_double), intent(in) :: basis_signs(2*n_edges)
    real(c_double), intent(in) :: kx(n_modes), ky(n_modes)
    real(c_double), intent(in) :: quad_u(n_quad), quad_v(n_quad)
    real(c_double), intent(in) :: quad_weights(n_quad)
    real(c_double), intent(out) :: bx(n_edges, n_modes), by(n_edges, n_modes)
    integer(c_int64_t), intent(out) :: counts(2)

    call project_rwg_modes_openmp(triangle_x, triangle_y, opposite_xy, &
        basis_signs, n_edges, kx, ky, n_modes, quad_u, quad_v, &
        quad_weights, n_quad, method_code, phase_threshold, parity, &
        n_threads, bx, by, counts)
  end subroutine ie_project_rwg_modes

  subroutine ie_evaluate_static_ewald_real_block(xy, n_points, first_target, &
      n_targets, dim_x, dim_y, alpha, image_p, image_q, image_sx, image_sy, &
      n_images, n_threads, want_nn, nn_rows, nn_cols, kdd, knd, kdn, knn, &
      elapsed_seconds) bind(C, name="ie_evaluate_static_ewald_real_block")
    integer(c_int), value, intent(in) :: n_points, first_target, n_targets
    integer(c_int), value, intent(in) :: n_images, n_threads
    integer(c_int), value, intent(in) :: want_nn, nn_rows, nn_cols
    real(c_double), value, intent(in) :: dim_x, dim_y, alpha
    real(c_double), intent(in) :: xy(2, n_points)
    real(c_double), intent(in) :: image_p(n_images), image_q(n_images)
    real(c_double), intent(in) :: image_sx(n_images), image_sy(n_images)
    real(c_double), intent(out) :: kdd(n_targets, n_points)
    real(c_double), intent(out) :: knd(n_targets, n_points)
    real(c_double), intent(out) :: kdn(n_targets, n_points)
    real(c_double), intent(out) :: knn(nn_rows, nn_cols)
    real(c_double), intent(out) :: elapsed_seconds

    call evaluate_static_ewald_real_block_openmp(xy, n_points, first_target, &
        n_targets, dim_x, dim_y, alpha, image_p, image_q, image_sx, image_sy, &
        n_images, n_threads, want_nn, nn_rows, nn_cols, kdd, knd, kdn, knn, &
        elapsed_seconds)
  end subroutine ie_evaluate_static_ewald_real_block

  subroutine ie_p_tri_num_an(NN, FP, nFaces, nNodes, n_thread, P) &
      bind(C, name="ie_p_tri_num_an")
    integer(c_int), value, intent(in) :: nFaces, nNodes, n_thread
    integer(c_int), intent(in) :: FP(3, nFaces)
    real(c_double), intent(in) :: NN(3, nNodes)
    real(c_double), intent(out) :: P(nFaces, nFaces)

    call P_tri_num_an(NN, FP, nFaces, nNodes, n_thread, P)
  end subroutine ie_p_tri_num_an

  subroutine ie_l_tri_num_an(NN, EP, nEdges, nNodes, n_thread, eps, &
      Matrix_L) bind(C, name="ie_l_tri_num_an")
    integer(c_int), value, intent(in) :: nEdges, nNodes, n_thread
    real(c_double), value, intent(in) :: eps
    integer(c_int), intent(in) :: EP(4, nEdges)
    real(c_double), intent(in) :: NN(3, nNodes)
    real(c_double), intent(out) :: Matrix_L(nEdges, nEdges)

    call L_tri_num_an(NN, EP, nEdges, nNodes, n_thread, eps, Matrix_L)
  end subroutine ie_l_tri_num_an

end module ie_c_bindings

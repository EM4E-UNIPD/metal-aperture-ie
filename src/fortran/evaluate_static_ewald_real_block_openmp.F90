! Adapted from co-lib-IEoperators
! src/Ztri_shielded_layered/mex/evaluate_static_ewald_real_block_openmp.F90
! (commit dbdb73f).
! knn: Neumann-Neumann kernel (every image with weight +1, the magnetic
! charges of the aperture solver), from the same screened values as kdd,
! knd, kdn. want_nn = 0 leaves knn unwritten (the caller passes a 1-by-1
! array: nn_rows = nn_cols = 1); otherwise nn_rows = n_targets and
! nn_cols = n_points.
subroutine evaluate_static_ewald_real_block_openmp(xy,n_points,first_target, &
        n_targets,dim_x,dim_y,alpha,image_p,image_q,image_sx,image_sy, &
        n_images,n_threads,want_nn,nn_rows,nn_cols,kdd,knd,kdn,knn, &
        elapsed_seconds)
    use omp_lib
    implicit none

    integer, intent(in) :: n_points, first_target, n_targets
    integer, intent(in) :: n_images, n_threads
    integer, intent(in) :: want_nn, nn_rows, nn_cols
    real(8), intent(in) :: xy(2,n_points), dim_x, dim_y, alpha
    real(8), intent(in) :: image_p(n_images), image_q(n_images)
    real(8), intent(in) :: image_sx(n_images), image_sy(n_images)
    real(8), intent(out) :: kdd(n_targets,n_points)
    real(8), intent(out) :: knd(n_targets,n_points)
    real(8), intent(out) :: kdn(n_targets,n_points)
    real(8), intent(out) :: knn(nn_rows,nn_cols)
    real(8), intent(out) :: elapsed_seconds

    integer :: local_target, source, target, image_index
    real(8) :: dx, dy, distance, screened, direct_complement
    real(8) :: dd_value, nd_value, dn_value, nn_value, start_time
    real(8), parameter :: pi = 3.1415926535897932384626433832795d0

    if (n_threads > 0) call omp_set_num_threads(n_threads)
    start_time = omp_get_wtime()
!$omp parallel do collapse(2) schedule(static) default(none) &
!$omp shared(xy,n_points,first_target,n_targets,dim_x,dim_y,alpha, &
!$omp image_p,image_q,image_sx,image_sy,n_images,want_nn,kdd,knd,kdn,knn) &
!$omp private(local_target,source,target,image_index,dx,dy,distance, &
!$omp screened,direct_complement,dd_value,nd_value,dn_value,nn_value)
    do source = 1,n_points
        do local_target = 1,n_targets
            target = first_target+local_target-1
            dx = xy(1,target)-xy(1,source)
            dy = xy(2,target)-xy(2,source)
            distance = sqrt(dx*dx+dy*dy)
            if (distance == 0.0d0) then
                direct_complement = 2.0d0*alpha/sqrt(pi)
            else
                direct_complement = erf(alpha*distance)/distance
            end if
            dd_value = -direct_complement
            nd_value = -direct_complement
            dn_value = -direct_complement
            nn_value = -direct_complement
            do image_index = 1,n_images
                dx = xy(1,target) &
                    -(2.0d0*image_p(image_index)*dim_x &
                    +image_sx(image_index)*xy(1,source))
                dy = xy(2,target) &
                    -(2.0d0*image_q(image_index)*dim_y &
                    +image_sy(image_index)*xy(2,source))
                distance = sqrt(dx*dx+dy*dy)
                screened = erfc(alpha*distance)/distance
                dd_value = dd_value &
                    +image_sx(image_index)*image_sy(image_index)*screened
                nd_value = nd_value+image_sy(image_index)*screened
                dn_value = dn_value+image_sx(image_index)*screened
                nn_value = nn_value+screened
            end do
            kdd(local_target,source) = dd_value
            knd(local_target,source) = nd_value
            kdn(local_target,source) = dn_value
            if (want_nn /= 0) knn(local_target,source) = nn_value
        end do
    end do
!$omp end parallel do
    elapsed_seconds = omp_get_wtime()-start_time
end subroutine evaluate_static_ewald_real_block_openmp

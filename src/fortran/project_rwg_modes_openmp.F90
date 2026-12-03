! Adapted from co-lib-IEoperators
! src/Ztri_shielded_layered/mex/project_rwg_modes_openmp.F90 (commit
! dbdb73f).
! The argument parity selects the combinations of the half-RWG moments
! written to bx, by. parity = 0 (metal): bx = int f_x cos(kx x) sin(ky y),
! by = int f_y sin(kx x) cos(ky y). parity = 1 (aperture, crossed
! parities): bx = int f_y cos(kx x) sin(ky y), by = int f_x sin(kx x)
! cos(ky y), from the same moments.
subroutine project_rwg_modes_openmp(triangle_x, triangle_y, opposite_xy, &
        basis_signs, n_edges, kx, ky, n_modes, quad_u, quad_v, &
        quad_weights, n_quad, method_code, phase_threshold, parity, &
        n_threads, bx, by, counts)
    use omp_lib
    implicit none

    integer, intent(in) :: n_edges, n_modes, n_quad
    integer, intent(in) :: method_code, parity, n_threads
    real(8), intent(in) :: triangle_x(3,2*n_edges)
    real(8), intent(in) :: triangle_y(3,2*n_edges)
    real(8), intent(in) :: opposite_xy(2,2*n_edges)
    real(8), intent(in) :: basis_signs(2*n_edges)
    real(8), intent(in) :: kx(n_modes), ky(n_modes)
    real(8), intent(in) :: quad_u(n_quad), quad_v(n_quad)
    real(8), intent(in) :: quad_weights(n_quad)
    real(8), intent(in) :: phase_threshold
    real(8), intent(out) :: bx(n_edges,n_modes), by(n_edges,n_modes)
    integer(8), intent(out) :: counts(2)

    integer :: mode_id, edge_id, half, support_id, method_used
    integer(8) :: analytic_count, duffy_count
    complex(8) :: hpx, hpy, hmx, hmy, moment_x, moment_y

    bx = 0.0d0
    by = 0.0d0
    analytic_count = 0_8
    duffy_count = 0_8
    if (n_threads > 0) call omp_set_num_threads(int(n_threads,kind=4))

!$omp parallel do collapse(2) schedule(static) default(none) &
!$omp shared(n_modes,n_edges,triangle_x,triangle_y,opposite_xy, &
!$omp basis_signs,kx,ky,quad_u,quad_v,quad_weights,n_quad,method_code, &
!$omp phase_threshold,parity,bx,by) &
!$omp private(mode_id,edge_id,half,support_id,method_used,hpx,hpy,hmx, &
!$omp hmy,moment_x,moment_y) reduction(+:analytic_count,duffy_count)
    do mode_id = 1,n_modes
        do edge_id = 1,n_edges
            hpx = cmplx(0.0d0,0.0d0,kind=8)
            hpy = cmplx(0.0d0,0.0d0,kind=8)
            hmx = cmplx(0.0d0,0.0d0,kind=8)
            hmy = cmplx(0.0d0,0.0d0,kind=8)
            do half = 1,2
                support_id = 2*(edge_id-1)+half
                call half_rwg_moment(triangle_x(:,support_id), &
                    triangle_y(:,support_id), opposite_xy(:,support_id), &
                    basis_signs(support_id), kx(mode_id), ky(mode_id), &
                    quad_u, quad_v, quad_weights, n_quad, method_code, &
                    phase_threshold, moment_x, moment_y, method_used)
                hpx = hpx+moment_x
                hpy = hpy+moment_y
                if (method_used == 1) then
                    analytic_count = analytic_count+1_8
                else
                    duffy_count = duffy_count+1_8
                end if

                call half_rwg_moment(triangle_x(:,support_id), &
                    triangle_y(:,support_id), opposite_xy(:,support_id), &
                    basis_signs(support_id), kx(mode_id), -ky(mode_id), &
                    quad_u, quad_v, quad_weights, n_quad, method_code, &
                    phase_threshold, moment_x, moment_y, method_used)
                hmx = hmx+moment_x
                hmy = hmy+moment_y
                if (method_used == 1) then
                    analytic_count = analytic_count+1_8
                else
                    duffy_count = duffy_count+1_8
                end if
            end do
            if (parity == 0) then
                bx(edge_id,mode_id) = 0.5d0*(aimag(hpx)-aimag(hmx))
                by(edge_id,mode_id) = 0.5d0*(aimag(hpy)+aimag(hmy))
            else
                ! crossed parities: cos(kx x) sin(ky y) on f_y and
                ! sin(kx x) cos(ky y) on f_x
                bx(edge_id,mode_id) = 0.5d0*(aimag(hpy)-aimag(hmy))
                by(edge_id,mode_id) = 0.5d0*(aimag(hpx)+aimag(hmx))
            end if
            if (ky(mode_id) == 0.0d0) bx(edge_id,mode_id) = 0.0d0
            if (kx(mode_id) == 0.0d0) by(edge_id,mode_id) = 0.0d0
        end do
    end do
!$omp end parallel do

    counts(1) = analytic_count
    counts(2) = duffy_count
end subroutine project_rwg_modes_openmp

subroutine half_rwg_moment(tx, ty, opposite, basis_sign, qx, qy, &
        quad_u, quad_v, quad_weights, n_quad, method_code, &
        phase_threshold, moment_x, moment_y, method_used)
    implicit none
    integer, intent(in) :: n_quad, method_code
    real(8), intent(in) :: tx(3), ty(3), opposite(2), basis_sign
    real(8), intent(in) :: qx, qy
    real(8), intent(in) :: quad_u(n_quad), quad_v(n_quad)
    real(8), intent(in) :: quad_weights(n_quad), phase_threshold
    complex(8), intent(out) :: moment_x, moment_y
    integer, intent(out) :: method_used
    real(8) :: phase(3), phase_span

    select case (method_code)
    case (0)
        phase = qx*tx+qy*ty
        phase_span = maxval(phase)-minval(phase)
        if (phase_span < phase_threshold) then
            method_used = 2
        else
            method_used = 1
        end if
    case (1)
        method_used = 1
    case (2)
        method_used = 2
    case default
        method_used = -1
    end select

    if (method_used == 1) then
        call half_rwg_analytic(tx,ty,opposite,basis_sign,qx,qy, &
            moment_x,moment_y)
    else
        call half_rwg_duffy(tx,ty,opposite,basis_sign,qx,qy,quad_u, &
            quad_v,quad_weights,n_quad,moment_x,moment_y)
    end if
end subroutine half_rwg_moment

subroutine half_rwg_duffy(tx, ty, opposite, basis_sign, qx, qy, &
        quad_u, quad_v, quad_weights, n_quad, moment_x, moment_y)
    implicit none
    integer, intent(in) :: n_quad
    real(8), intent(in) :: tx(3), ty(3), opposite(2), basis_sign
    real(8), intent(in) :: qx, qy
    real(8), intent(in) :: quad_u(n_quad), quad_v(n_quad)
    real(8), intent(in) :: quad_weights(n_quad)
    complex(8), intent(out) :: moment_x, moment_y
    integer :: point_id
    real(8) :: edge1x, edge1y, edge2x, edge2y
    real(8) :: twice_area, px, py, angle, physical_weight
    complex(8) :: phase_value

    edge1x = tx(2)-tx(1)
    edge1y = ty(2)-ty(1)
    edge2x = tx(3)-tx(1)
    edge2y = ty(3)-ty(1)
    twice_area = abs(edge1x*edge2y-edge1y*edge2x)
    moment_x = cmplx(0.0d0,0.0d0,kind=8)
    moment_y = cmplx(0.0d0,0.0d0,kind=8)
    do point_id = 1,n_quad
        px = tx(1)+quad_u(point_id)*edge1x &
            +(1.0d0-quad_u(point_id))*quad_v(point_id)*edge2x
        py = ty(1)+quad_u(point_id)*edge1y &
            +(1.0d0-quad_u(point_id))*quad_v(point_id)*edge2y
        angle = qx*px+qy*py
        phase_value = cmplx(cos(angle),sin(angle),kind=8)
        physical_weight = twice_area*quad_weights(point_id)
        moment_x = moment_x+basis_sign*(px-opposite(1))/twice_area &
            *physical_weight*phase_value
        moment_y = moment_y+basis_sign*(py-opposite(2))/twice_area &
            *physical_weight*phase_value
    end do
end subroutine half_rwg_duffy

subroutine half_rwg_analytic(tx, ty, opposite, basis_sign, qx, qy, &
        moment_x, moment_y)
    implicit none
    real(8), intent(in) :: tx(3), ty(3), opposite(2), basis_sign
    real(8), intent(in) :: qx, qy
    complex(8), intent(out) :: moment_x, moment_y
    real(8) :: edge1x, edge1y, edge2x, edge2y, origin_phase
    complex(8) :: a, b, f0, fu, fv, phase_value

    edge1x = tx(2)-tx(1)
    edge1y = ty(2)-ty(1)
    edge2x = tx(3)-tx(1)
    edge2y = ty(3)-ty(1)
    a = cmplx(0.0d0,qx*edge1x+qy*edge1y,kind=8)
    b = cmplx(0.0d0,qx*edge2x+qy*edge2y,kind=8)
    call simplex_exponential_moments(a,b,f0,fu,fv)
    origin_phase = qx*tx(1)+qy*ty(1)
    phase_value = cmplx(cos(origin_phase),sin(origin_phase),kind=8)
    moment_x = basis_sign*phase_value*((tx(1)-opposite(1))*f0 &
        +edge1x*fu+edge2x*fv)
    moment_y = basis_sign*phase_value*((ty(1)-opposite(2))*f0 &
        +edge1y*fu+edge2y*fv)
end subroutine half_rwg_analytic

subroutine simplex_exponential_moments(a_input,b_input,f0,fu,fv)
    implicit none
    complex(8), intent(in) :: a_input, b_input
    complex(8), intent(out) :: f0, fu, fv
    complex(8) :: a, b, temporary, phi_ab, derivative_ab
    complex(8) :: phi_a, derivative_a, exp_b, numerator
    complex(8) :: numerator_derivative_b
    logical :: swapped

    a = a_input
    b = b_input
    if (max(abs(a),abs(b)) < 0.5d0) then
        call simplex_moment_series(a,b,f0,fu,fv)
        return
    end if

    swapped = abs(b) < abs(a)
    if (swapped) then
        temporary = a
        a = b
        b = temporary
    end if
    call phi1_with_derivative(a-b,phi_ab,derivative_ab)
    call phi1_with_derivative(a,phi_a,derivative_a)
    exp_b = exp(b)
    numerator = exp_b*phi_ab-phi_a
    f0 = numerator/b
    fu = (exp_b*derivative_ab-derivative_a)/b
    numerator_derivative_b = exp_b*(phi_ab-derivative_ab)
    fv = (b*numerator_derivative_b-numerator)/(b*b)

    if (swapped) then
        temporary = fu
        fu = fv
        fv = temporary
    end if
end subroutine simplex_exponential_moments

subroutine simplex_moment_series(a,b,f0,fu,fv)
    implicit none
    complex(8), intent(in) :: a, b
    complex(8), intent(out) :: f0, fu, fv
    integer :: total_degree, power_a, power_b
    real(8) :: factorial_double
    complex(8) :: monomial

    f0 = cmplx(0.0d0,0.0d0,kind=8)
    fu = cmplx(0.0d0,0.0d0,kind=8)
    fv = cmplx(0.0d0,0.0d0,kind=8)
    do total_degree = 0,24
        do power_a = 0,total_degree
            power_b = total_degree-power_a
            monomial = a**power_a*b**power_b
            f0 = f0+monomial/factorial_double(total_degree+2)
            fu = fu+(power_a+1)*monomial/factorial_double(total_degree+3)
            fv = fv+(power_b+1)*monomial/factorial_double(total_degree+3)
        end do
    end do
end subroutine simplex_moment_series

subroutine phi1_with_derivative(z,value,derivative)
    implicit none
    complex(8), intent(in) :: z
    complex(8), intent(out) :: value, derivative
    integer :: power
    real(8) :: factorial_double, half_angle
    complex(8) :: expm1_z

    if (abs(z) < 1.0d-2) then
        value = cmplx(0.0d0,0.0d0,kind=8)
        derivative = cmplx(0.0d0,0.0d0,kind=8)
        do power = 0,20
            value = value+z**power/factorial_double(power+1)
            if (power > 0) then
                derivative = derivative+power*z**(power-1) &
                    /factorial_double(power+1)
            end if
        end do
    else
        half_angle = 0.5d0*aimag(z)
        expm1_z = cmplx(-2.0d0*sin(half_angle)**2, &
            sin(aimag(z)),kind=8)
        value = expm1_z/z
        derivative = (exp(z)*(z-1.0d0)+1.0d0)/(z*z)
    end if
end subroutine phi1_with_derivative

real(8) function factorial_double(n)
    implicit none
    integer, intent(in) :: n
    integer :: k
    factorial_double = 1.0d0
    do k = 2,n
        factorial_double = factorial_double*dble(k)
    end do
end function factorial_double

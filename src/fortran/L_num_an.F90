! Adapted from co-lib-IEoperators src/Ltri_sh_only_static/L_num_an.F90
! (commit dbdb73f).
! *** INDUCTANCE MATRIX ASSEMBLY WITH HALF-RWGs - SEMI-ANALYTICAL ***
! 7-point Gauss-Graglia outer rule and analytical inner integral, for full
! RWGs (two triangles, EP(4,n) > 0) and half-RWGs (one triangle,
! EP(4,n) = 0: the wall edges of a mesh in contact with the cavity walls,
! or single triangles). Three double loops, each parallel:
! * full-full: outer rule on the basis of lower index, the entry copied to
!   the symmetric position;
! * half-half: as full-full (outer rule on the half-RWG of lower index,
!   the entry copied to the symmetric position);
! * full-half: outer rule on the half-RWG, L(f,h) = L(h,f).
! Signs: +1 on the "pos" triangle (EP(1:3)), -1 on the "neg" one (EP(1,2,4)).
subroutine L_tri_num_an(NN,EP,nEdges,nNodes,n_thread,eps,Matrix_L)
implicit none
! *** INPUTS ***
! NN(3,nNodes)      - node coordinates (rows: x, y, z)
! EP(4,nEdges)      - edge nodes, free node of the pos triangle, free node
!                     of the neg triangle (0 for a half-RWG)
! *** OUTPUT ***
! Matrix_L(nEdges,nEdges) - self and mutual inductance [H]
integer, intent(in) :: nEdges, nNodes, n_thread
integer, intent(in) :: EP(4,nEdges)
real*8, intent(in) :: NN(3,nNodes), eps
real*8, intent(out) :: Matrix_L(nEdges,nEdges)
integer :: n,m,qq,a,b,k,nFull,nHalf,id_pos(3),id_neg(3)
integer, allocatable :: full(:), half(:)
real*8, allocatable :: PPh(:,:,:), whh(:,:), wnh(:,:,:)
real*8 :: area
real*8, dimension(3,3) :: NN_pos,NN_neg,NN_h
real*8, dimension(3,7) :: PPn_pos,PPn_neg,wn_pos,wn_neg
real*8, dimension(7) :: whgn_pos,whgn_neg
real*8 IS_pos_pos(3,7), IS_pos_neg(3,7), IS_neg_pos(3,7),IS_neg_neg(3,7)
real*8 int_pos_pos_1_r(3),int_pos_neg_1_r(3),int_neg_pos_1_r(3),int_neg_neg_1_r(3)
real*8 M_pos_pos, M_pos_neg, M_neg_pos, M_neg_neg
! ---------------
Matrix_L(:,:)=0.0d0
nFull=count(EP(4,:).ne.0)
nHalf=nEdges-nFull
allocate(full(nFull),half(nHalf))
a=0
b=0
do n=1,nEdges
    if (EP(4,n).ne.0) then
        a=a+1
        full(a)=n
    else
        b=b+1
        half(b)=n
    endif
enddo
call omp_set_num_threads(n_thread)
! *** full-full: outer rule on the basis of lower index, symmetric copy ***
!$OMP PARALLEL DO SCHEDULE(DYNAMIC,1) PRIVATE(a,b,n,m,qq,id_pos,NN_pos,PPn_pos,whgn_pos,area,wn_pos,&
!$OMP                                id_neg,NN_neg,PPn_neg,whgn_neg,wn_neg,&
!$OMP                                IS_pos_pos,IS_pos_neg,IS_neg_pos,IS_neg_neg,&
!$OMP                                int_pos_pos_1_r,int_pos_neg_1_r,int_neg_pos_1_r,int_neg_neg_1_r,&
!$OMP                                M_pos_pos,M_pos_neg,M_neg_pos,M_neg_neg)
do a=1,nFull
    n=full(a)
    ! positive triangle (k)
    id_pos=EP([1, 2, 3],n);
    NN_pos=NN(:,id_pos);
    call GaussGraglia7(NN_pos,PPn_pos,whgn_pos,area);
    call whitney2(NN_pos(:,3),PPn_pos,7,area,wn_pos);
    ! negative triangle (h)
    id_neg=EP([1, 2, 4],n);
    NN_neg=NN(:,id_neg);
    call GaussGraglia7(NN_neg,PPn_neg,whgn_neg,area);
    call whitney2(NN_neg(:,3),PPn_neg,7,area,wn_neg);
    do b=a,nFull
        m=full(b)
        ! positive triangle (k)
        id_pos=EP([1, 2, 3],m);
        NN_pos=NN(:,id_pos);
        ! negative triangle (h)
        id_neg=EP([1, 2, 4],m);
        NN_neg=NN(:,id_neg);
        ! Compute semi-analytical integral
        IS_pos_pos(1:3,1:7)=0.0d0
        IS_pos_neg(1:3,1:7)=0.0d0
        IS_neg_pos(1:3,1:7)=0.0d0
        IS_neg_neg(1:3,1:7)=0.0d0
        !
        int_pos_pos_1_r(1:3)=0.0d0
        int_pos_neg_1_r(1:3)=0.0d0
        int_neg_pos_1_r(1:3)=0.0d0
        int_neg_neg_1_r(1:3)=0.0d0
        do qq=1,7
            ! integrals of 1/R RWG singularity
            call integral_1_R_tri_RWG(NN_pos,PPn_pos(1:3,qq),eps,int_pos_pos_1_r)
            call integral_1_R_tri_RWG(NN_pos,PPn_neg(1:3,qq),eps,int_pos_neg_1_r)
            call integral_1_R_tri_RWG(NN_neg,PPn_pos(1:3,qq),eps,int_neg_pos_1_r)
            call integral_1_R_tri_RWG(NN_neg,PPn_neg(1:3,qq),eps,int_neg_neg_1_r)
            !
            IS_pos_pos(1:3,qq)=IS_pos_pos(1:3,qq)+int_pos_pos_1_r
            IS_pos_neg(1:3,qq)=IS_pos_neg(1:3,qq)+int_pos_neg_1_r
            IS_neg_pos(1:3,qq)=IS_neg_pos(1:3,qq)+int_neg_pos_1_r
            IS_neg_neg(1:3,qq)=IS_neg_neg(1:3,qq)+int_neg_neg_1_r
        enddo
        ! Outer integral
        M_pos_pos=0.0d0
        M_pos_neg=0.0d0
        M_neg_pos=0.0d0
        M_neg_neg=0.0d0
        do qq=1,7
            M_pos_pos=M_pos_pos+whgn_pos(qq)*dot_product(wn_pos(1:3,qq),IS_pos_pos(1:3,qq))
            M_pos_neg=M_pos_neg+whgn_neg(qq)*dot_product(wn_neg(1:3,qq),IS_pos_neg(1:3,qq))
            M_neg_pos=M_neg_pos+whgn_pos(qq)*dot_product(wn_pos(1:3,qq),IS_neg_pos(1:3,qq))
            M_neg_neg=M_neg_neg+whgn_neg(qq)*dot_product(wn_neg(1:3,qq),IS_neg_neg(1:3,qq))
        enddo
        ! global term
        Matrix_L(n,m)=Matrix_L(n,m)+(M_pos_pos-M_pos_neg-M_neg_pos+M_neg_neg)
        Matrix_L(m,n)=Matrix_L(n,m)
    enddo
enddo
!$OMP END PARALLEL DO
if (nHalf.gt.0) then
    ! *** outer rule on every half-RWG (points, weights, Whitney basis) ***
    allocate(PPh(3,7,nHalf),whh(7,nHalf),wnh(3,7,nHalf))
    do k=1,nHalf
        NN_h=NN(:,EP([1, 2, 3],half(k)));
        call GaussGraglia7(NN_h,PPh(:,:,k),whh(:,k),area);
        call whitney2(NN_h(:,3),PPh(:,:,k),7,area,wnh(:,:,k));
    enddo
    ! *** half-half: outer rule on the half of lower index, symmetric copy ***
!$OMP PARALLEL DO SCHEDULE(DYNAMIC,1) PRIVATE(a,b,n,m,qq,NN_h,IS_pos_pos,int_pos_pos_1_r,M_pos_pos)
    do a=1,nHalf
        n=half(a)
        do b=a,nHalf
            m=half(b)
            NN_h=NN(:,EP([1, 2, 3],m));
            IS_pos_pos(1:3,1:7)=0.0d0
            int_pos_pos_1_r(1:3)=0.0d0
            do qq=1,7
                call integral_1_R_tri_RWG(NN_h,PPh(1:3,qq,a),eps,int_pos_pos_1_r)
                IS_pos_pos(1:3,qq)=IS_pos_pos(1:3,qq)+int_pos_pos_1_r
            enddo
            M_pos_pos=0.0d0
            do qq=1,7
                M_pos_pos=M_pos_pos+whh(qq,a)*dot_product(wnh(1:3,qq,a),IS_pos_pos(1:3,qq))
            enddo
            Matrix_L(n,m)=Matrix_L(n,m)+M_pos_pos
            Matrix_L(m,n)=Matrix_L(n,m)
        enddo
    enddo
!$OMP END PARALLEL DO
    ! *** full-half: outer rule on the half, parallel over the full RWGs ***
!$OMP PARALLEL DO SCHEDULE(DYNAMIC,1) PRIVATE(a,b,n,m,qq,NN_pos,NN_neg,&
!$OMP                                IS_pos_pos,IS_pos_neg,int_pos_pos_1_r,int_pos_neg_1_r,&
!$OMP                                M_pos_pos,M_pos_neg)
    do b=1,nFull
        m=full(b)
        NN_pos=NN(:,EP([1, 2, 3],m));
        NN_neg=NN(:,EP([1, 2, 4],m));
        do a=1,nHalf
            n=half(a)
            IS_pos_pos(1:3,1:7)=0.0d0
            IS_pos_neg(1:3,1:7)=0.0d0
            int_pos_pos_1_r(1:3)=0.0d0
            int_pos_neg_1_r(1:3)=0.0d0
            do qq=1,7
                call integral_1_R_tri_RWG(NN_pos,PPh(1:3,qq,a),eps,int_pos_pos_1_r)
                call integral_1_R_tri_RWG(NN_neg,PPh(1:3,qq,a),eps,int_pos_neg_1_r)
                IS_pos_pos(1:3,qq)=IS_pos_pos(1:3,qq)+int_pos_pos_1_r
                IS_pos_neg(1:3,qq)=IS_pos_neg(1:3,qq)+int_pos_neg_1_r
            enddo
            M_pos_pos=0.0d0
            M_pos_neg=0.0d0
            do qq=1,7
                M_pos_pos=M_pos_pos+whh(qq,a)*dot_product(wnh(1:3,qq,a),IS_pos_pos(1:3,qq))
                M_pos_neg=M_pos_neg+whh(qq,a)*dot_product(wnh(1:3,qq,a),IS_pos_neg(1:3,qq))
            enddo
            Matrix_L(n,m)=Matrix_L(n,m)+(M_pos_pos-M_pos_neg)
            Matrix_L(m,n)=Matrix_L(n,m)
        enddo
    enddo
!$OMP END PARALLEL DO
    deallocate(PPh,whh,wnh)
endif
deallocate(full,half)
Matrix_L(1:nEdges,1:nEdges)=Matrix_L(1:nEdges,1:nEdges)*1.0d-7
return
end subroutine L_tri_num_an

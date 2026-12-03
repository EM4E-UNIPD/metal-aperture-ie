subroutine P_tri_num_an(NN,FP,nFaces,nNodes,n_thread,P)
implicit none
integer :: nFaces,nNodes,n_thread, FP(3,nFaces)
real*8 :: epsilon0,NN(3,nNodes),P(nFaces,nFaces)
integer :: k,h,jj,idN_k(3),idN_h(3)
real*8, dimension(3,3) :: NNk,NNh 
real*8 :: PPg(3,7),whg(7),area_k,area_h,Wf(7),integral,pi
pi=4.d0*datan(1.d0)
epsilon0=8.85418781762d-12
call omp_set_num_threads(n_thread)
P(:,:)=0.0d0
!$OMP PARALLEL SHARED(nFaces,FP,NN,epsilon0,P)
!$OMP DO SCHEDULE(DYNAMIC,1) PRIVATE(k,h,idN_k,idN_h,NNk,NNh,PPg,whg,area_k,area_h,integral,Wf)
do k=1,nFaces
    idN_k=FP(:,k); !nodes' indices (k-th triangle)
    NNk=NN(:,idN_k);
    !Gauss points and weights
    call GaussGraglia7(NNk,PPg,whg,area_k)
    do h=k,nFaces
        idN_h=FP(:,h); !nodes' indices (h-th ttiangle)
        NNh=NN(:,idN_h);
        call intG_Fabbri(NNh,PPg,7,Wf,area_h);
        integral=0.0d0;
        do jj=1,7
            integral=integral+whg(jj)*Wf(jj);
        end do
        P(k,h)=1/(4*pi*epsilon0*area_k*area_h)*integral;
        P(h,k)=P(k,h)
    end do
end do
!$OMP END DO NOWAIT 
!$OMP END PARALLEL
return
end subroutine P_tri_num_an


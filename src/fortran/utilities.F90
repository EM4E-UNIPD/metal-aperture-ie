! Adapted from co-lib-IEoperators src/utilities.F90 (commit dbdb73f).
! *********** integral of R^-1 singularity with RWG **************
! REF: [1] "Calculation of CFIE Impedance Matrix Elements
!           With RWG and n x RWG Functions" (M. Taskinen)
! Compute K2^n integral with and n=-1 in REF [1]
subroutine integral_1_R_tri_RWG(Ptri,r_trg,eps,K2qm1)
implicit none
! -- input --
real*8 Ptri(3,3),r_trg(3), eps
! -- output --
real*8 K2qm1(3)
! -- user --
integer ii,locedg(3,3)
real*8 h 
real*8 v1(3), v2(3), bari(3),n_tri(3),n_norm(3),rho_vec(3)
real*8 wn(3), p1(3),p2(3),edg(3),m_norm(3),s_norm(3),m_vec(3)
real*8 sp,sm,Rp,Rm,mIL1(3), ISm1, area,val1, R02, cpe(3)
! local indexing
locedg(1,1)=1
locedg(1,2)=2
locedg(2,1)=2
locedg(2,2)=3
locedg(3,1)=3
locedg(3,2)=1
! Evaluate h=w0 factor
bari(1)=(Ptri(1,1)+Ptri(1,2)+Ptri(1,3))/(3.0d0)
bari(2)=(Ptri(2,1)+Ptri(2,2)+Ptri(2,3))/(3.0d0)
bari(3)=(Ptri(3,1)+Ptri(3,2)+Ptri(3,3))/(3.0d0)
!
v1=Ptri(1:3,2)-Ptri(1:3,1)
v2=-Ptri(1:3,1)+Ptri(1:3,3)
call my_cross(v1,v2,n_tri)
n_norm=n_tri/norm2(n_tri)
h=dot_product(n_tri,r_trg-bari)
! Evaluate rho vector 
rho_vec=r_trg-h*n_norm
! Area and RWG basis
call fun_area_tri(Ptri,area)
!call whitney2(Ptri(1:3,3),rho_vec,1,area,wn)
wn= r_trg-(dot_product(r_trg-Ptri(:,1),n_norm)*n_norm)-Ptri(:,3)
wn=wn/(2*area)
call integral_1_R_tri(Ptri,r_trg,eps,ISm1,area) ! compute integral of 1/R on quadri
!
mIL1(1:3)=0.0
do ii=1,3
    p2=Ptri(1:3,locedg(ii,2))
    p1=Ptri(1:3,locedg(ii,1))
    edg=p2-p1
    s_norm=edg/norm2(edg)
    ! normal to edge and t constant
    call my_cross(s_norm,n_norm,m_vec)
    m_norm=m_vec/norm2(m_vec)
    ! evaluate constants s+ e s-
    sp=dot_product(p2-r_trg,s_norm)
    sm=dot_product(p1-r_trg,s_norm)
    ! evaluate constants R+ e R-
    Rp=norm2(r_trg-p2)
    Rm=norm2(r_trg-p1)
    ! evaluate integrals IL(q=1)
    ! squared distance of r_trg from the edge line, computed directly
    call my_cross(p1-r_trg,s_norm,cpe)
    R02=dot_product(cpe,cpe)
    call fun_eval_IL1(sp,sm,Rp,Rm,R02,val1)
    ! 
    mIL1(1:3)=mIL1(1:3)+m_norm*val1
	
enddo
K2qm1=1/(2.0d0*area)*mIL1+wn*ISm1
end subroutine integral_1_R_tri_RWG
!********** int_1_R_tri_Fabbri ****************
! evaluate IS(-1) integral
! integral 1_R Fabbri on triangular patch
subroutine integral_1_R_tri(PPh,PP0,eps,Wf,area)
implicit none
!integer :: np
real*8 :: PPh(3,3)
real*8 :: wf1,wf2,wf3
real*8,dimension(3) :: r1,r2,r3,e1,e2,e3,u1,u2,u3,nf,r0,r10,r20,r30,un,cp,cp1,cp2,cp3
real*8 :: l1,l2,l3,d10,d20,d30,we1,we2,we3,num,den,omega
real*8 Wf, area, PP0(3), eps
!integer :: k
r1=PPh(:,1)
r2=PPh(:,2)
r3=PPh(:,3)   
e1=r3-r2
e2=r1-r3
e3=r2-r1 
l1=norm2(e1)
l2=norm2(e2)
l3=norm2(e3)
!unit vector along edges
u1=e1/l1
u2=e2/l2
u3=e3/l3
!unit vector normal to face
call my_cross(e1,e2,un)
area=norm2(un)*0.5
nf=un/norm2(un)
!k=1
r0=PP0
r10=r1-r0
r20=r2-r0
r30=r3-r0
call norm_eps(r10,eps,d10)
call norm_eps(r20,eps,d20)
call norm_eps(r30,eps,d30)
if (eps.eq.0.0d0) then
    ! stable edge logarithms (exact distances only)
    call fun_edge_log(r20,r30,d20,d30,l1,we1)
    call fun_edge_log(r30,r10,d30,d10,l2,we2)
    call fun_edge_log(r10,r20,d10,d20,l3,we3)
else
    we1=log((d30+d20+l1)/(d30+d20-l1))
    we2=log((d10+d30+l2)/(d10+d30-l2))
    we3=log((d20+d10+l3)/(d20+d10-l3))
endif
call my_cross(r20,r30,cp)
num=dot_product(r10,cp)
den=d10*d20*d30+d30*dot_product(r10,r20)+d20*dot_product(r10,r30)+d10*dot_product(r20,r30);
omega=2*atan2(num,den)
call my_cross(nf,r20,cp1)
wf1=dot_product(cp1,u1)*we1
call my_cross(nf,r30,cp2)
wf2=dot_product(cp2,u2)*we2
call my_cross(nf,r10,cp3)
wf3=dot_product(cp3,u3)*we3
Wf=wf1+wf2+wf3-dot_product(r10,nf)*omega
return
end subroutine integral_1_R_tri
! ******************* INTEGRAL IL(q=1) *******************
! for q=1 over one triangle boundary
! R02: squared distance of the target from the edge line (computed by the
! caller). The logarithmic term vanishes with R02 and is skipped for
! R02 = 0 only.
subroutine fun_eval_IL1(sp,sm,Rp,Rm,R02,val)
implicit none
real*8 sp,sm,Rp,Rm,R02,val,temp
val=0.5d0*(sp*Rp-sm*Rm)
if (R02.gt.0.0d0) then
    call fun_eval_ILm1(sp,sm,Rp,Rm,R02,temp)
    val=val+0.5d0*R02*temp
endif
end subroutine fun_eval_IL1
! ******************* INTEGRAL IL(q=-1) *******************
! for q=-1 over one triangle boundary, R02 > 0
! R+s is evaluated as R02/(R-s) when s < 0 (no cancellation).
subroutine fun_eval_ILm1(sp,sm,Rp,Rm,R02,val)
implicit none
real*8 sp,sm,Rp,Rm,R02,val,fp,fm
if (sp.ge.0.0d0) then
    fp=Rp+sp
else
    fp=R02/(Rp-sp)
endif
if (sm.ge.0.0d0) then
    fm=Rm+sm
else
    fm=R02/(Rm-sm)
endif
val=log(fp/fm)
end subroutine fun_eval_ILm1
! ******************* EDGE LOGARITHM (stable) *******************
! we = log((da+db+l)/(da+db-l)) for an edge of length l, with a, b the
! vectors from the target to its end points and da = |a|, db = |b|.
! da+db-l = 2(da db + a.b)/(da+db+l), and da db + a.b =
! |a x b|^2/(da db - a.b) when a.b <= 0: no cancellation. we = 0 for a
! target on the line of the edge (|a x b| = 0), where the factor that
! multiplies the edge term vanishes.
subroutine fun_edge_log(a,b,da,db,l,we)
implicit none
real*8 a(3),b(3),da,db,l,we,ab,c2,plus,minus,cp(3)
ab=dot_product(a,b)
call my_cross(a,b,cp)
c2=dot_product(cp,cp)
if (c2.gt.0.0d0) then
    plus=da+db+l
    if (ab.gt.0.0d0) then
        minus=2.0d0*(da*db+ab)/plus
    else
        minus=2.0d0*c2/((da*db-ab)*plus)
    endif
    we=log(plus/minus)
else
    we=0.0d0
endif
end subroutine fun_edge_log
!************ Whitney ************
subroutine whitney2(NN,PP,np,area,w)
implicit none
integer k,np
real*8 area
real*8 NN(3), PP(3,np), w(3,np)
do k=1,np
    w(:,k)=(PP(:,k)-NN)/(2*area);
end do
return
end subroutine whitney2
! ******************* TRIANGLE AREA *******************
subroutine fun_area_tri(NN,area)
implicit none
real*8 NN(3,3), r1(3), r2(3), r3(3), e1(3), e2(3), v1(3)
real*8 area
r1=NN(1:3,1)
r2=NN(1:3,2)
r3=NN(1:3,3)
e1=r3-r2
e2=r1-r3
call my_cross(e1,e2,v1)
area=norm2(v1)*0.5d0
end subroutine fun_area_tri
!************ GaussGraglia7 **********
subroutine GaussGraglia7(NN,PP,w,area)
implicit none
real*8 :: NN(3,3), PP(3,7), w(7), area
real*8, dimension(3) :: r1,r2,r3,e1,e2,un
real*8 :: v1,v2,v3,v4,v5,wa,wb,wc
real*8, dimension(7) :: eta,csi,N1,N2,N3
r1=NN(:,1);
r2=NN(:,2);
r3=NN(:,3);
e1=r3-r2;
e2=r1-r3;
call my_cross(e1,e2,un)
area=norm2(un)*0.5;
!points    
v1=1.0d0/3.0d0;
v2=(6.0d0-sqrt(15.0d0))/21.0d0;
v3=(9.0d0+2.0d0*sqrt(15.0d0))/21.0d0;
v4=(6.0d0+sqrt(15.0d0))/21.0d0;
v5=(9.0d0-2.0d0*sqrt(15.0d0))/21.0d0;
eta=[v1,v2,v2,v3,v4,v4,v5];
csi=[v1,v2,v3,v2,v4,v5,v4];
!weights
wa=9.0d0/40.0d0*area;
wb=(155.0d0-sqrt(15.0d0))/1200.0d0*area;
wc=(155.0d0+sqrt(15.0d0))/1200.0d0*area;
w=[wa,wb,wb,wb,wc,wc,wc];
N1=1-eta-csi;
N2=eta;
N3=csi;
PP(1,:)=r1(1)*N1+r2(1)*N2+r3(1)*N3;
PP(2,:)=r1(2)*N1+r2(2)*N2+r3(2)*N3;
PP(3,:)=r1(3)*N1+r2(3)*N2+r3(3)*N3;
return
end subroutine GaussGraglia7
! ******************* CROSSS ******************* 
subroutine my_cross(A,B,C)
implicit none
real*8, dimension(3) :: A,B,C
C(1)=A(2)*B(3)-A(3)*B(2)
C(2)=A(3)*B(1)-A(1)*B(3)
C(3)=A(1)*B(2)-A(2)*B(1)
return
end subroutine my_cross
! ******************* NORM MOD ******************* 
subroutine norm_eps(a,eps,c) 
implicit none
real(kind=8), dimension(3), intent(in) :: a
real(kind=8)    :: c 
real(kind=8)    :: eps 
c=sqrt(a(1)*a(1)+a(2)*a(2)+a(3)*a(3)+eps**2)
end subroutine norm_eps
! ******************* intG_Fabbri ******************* 
subroutine intG_Fabbri(PPh,PP0,np,Wf,area)
implicit none
integer :: np
real*8 :: PPh(3,3),PP0(3,np),Wf(np),area
real*8 :: wf1,wf2,wf3
real*8,dimension(3) :: r1,r2,r3,e1,e2,e3,u1,u2,u3,nf,r0,r10,r20,r30,un,cp,cp1,cp2,cp3
real*8 :: l1,l2,l3,d10,d20,d30,we1,we2,we3,num,den,omega
integer :: k

r1=PPh(:,1);
r2=PPh(:,2);
r3=PPh(:,3);

e1=r3-r2;
e2=r1-r3;
e3=r2-r1;

l1=norm2(e1);
l2=norm2(e2);
l3=norm2(e3);

!unit vector along edges
u1=e1/l1;
u2=e2/l2;
u3=e3/l3;
!unit vector normal to face
call my_cross(e1,e2,un)
area=norm2(un)*0.5;
nf=un/norm2(un);

do k=1,np
  
    r0=PP0(:,k);
    
    r10=r1-r0;
    r20=r2-r0;
    r30=r3-r0;
    
    d10=norm2(r10);
    d20=norm2(r20);
    d30=norm2(r30);
    
    call fun_edge_log(r20,r30,d20,d30,l1,we1)
    call fun_edge_log(r30,r10,d30,d10,l2,we2)
    call fun_edge_log(r10,r20,d10,d20,l3,we3)
    
	call my_cross(r20,r30,cp)
    num=dot_product(r10,cp);
    den=d10*d20*d30+d30*dot_product(r10,r20)+d20*dot_product(r10,r30)+d10*dot_product(r20,r30);
    omega=2*atan2(num,den);
    
	call my_cross(nf,r20,cp1)
	wf1=dot_product(cp1,u1)*we1
    
    call my_cross(nf,r30,cp2)
    wf2=dot_product(cp2,u2)*we2
    
    call my_cross(nf,r10,cp3)
    wf3=dot_product(cp3,u3)*we3
    
    Wf(k)=wf1+wf2+wf3-dot_product(r10,nf)*omega
    
end do

return
end subroutine intG_Fabbri
! ******************* RETARDED POST-PROCESSING AUXILIARY *******************
! Seven-point triangle quadrature of (r0-r)/R^2 used by retarded
! post-processing correction terms.
subroutine post_tri_gauss_verr_on_r(PPh,PP0,eps,res_int)
implicit none
real*8, dimension(3,3) :: PPh
real*8, dimension(3) :: PP0, res_int, vec
real*8 :: eps, area, dist
real*8, dimension(3,7) :: G_point
real*8, dimension(7) :: G_weight
integer ii

call GaussGraglia7(PPh,G_point,G_weight,area)

res_int=[0.0d0,0.0d0,0.0d0]
do ii=1,7
    vec=PP0-G_point(1:3,ii)
    call norm_eps(vec,eps,dist)
    res_int=res_int+G_weight(ii)*vec/(dist**2)
end do
end subroutine post_tri_gauss_verr_on_r
! ******************* POST AB FABBRI TRIANGLE INTEGRAL *******************
! Static Fabbri integral over one triangular source patch for the real and
! imaginary current components used by AB_Fabbri_par.
subroutine post_ab_tri_fabbri(PPh,JJr,JJi,PP0,eps,res_ar,res_ai,res_br,res_bi)
implicit none
real*8, dimension(3,3) :: PPh
real*8, dimension(3) :: JJr, JJi, PP0
real*8, dimension(3) :: r0
real*8, dimension(3) :: r1,r2,r3,e1,e2,e3,s1,s2,s3,r10,r20,r30
real*8, dimension(3) :: vf,nf,cp_num,cp_a1,cp_a2,cp_a3,cp_b1,cp_b2,cp_b3,cp_r,cp_i
real*8 :: l1,l2,l3,d10,d20,d30,we1,we2,we3,num,den,omega,eps
real*8 :: fun_a
real*8, dimension(3) :: fun_b
real*8, dimension(3) :: res_ar, res_ai, res_br, res_bi

! Triangle vertices and directed local edges.
r1=PPh(:,1)
r2=PPh(:,2)
r3=PPh(:,3)
e1=r3-r2
e2=r1-r3
e3=r2-r1

! Edge lengths and edge unit vectors.
l1=norm2(e1)
l2=norm2(e2)
l3=norm2(e3)
s1=e1/l1
s2=e2/l2
s3=e3/l3

! Unit normal vector.
call my_cross(e3,e1,vf)
nf=vf/norm2(vf)

! Distances from target point to each vertex, with eps regularization.
r0=PP0
r10=r1-r0
r20=r2-r0
r30=r3-r0
call norm_eps(r10,eps,d10)
call norm_eps(r20,eps,d20)
call norm_eps(r30,eps,d30)

we1=log((d30+d20+l1)/(d30+d20-l1))
we2=log((d10+d30+l2)/(d10+d30-l2))
we3=log((d10+d20+l3)/(d10+d20-l3))

call my_cross(r20,r30,cp_num)
num=dot_product(r10,cp_num)
den=d10*d20*d30+d30*dot_product(r10,r20)+d20*dot_product(r10,r30)+d10*dot_product(r20,r30)
omega=2*atan2(num,den)

call my_cross(nf,r20,cp_a1)
call my_cross(nf,r30,cp_a2)
call my_cross(nf,r10,cp_a3)
call my_cross(nf,s1,cp_b1)
call my_cross(nf,s2,cp_b2)
call my_cross(nf,s3,cp_b3)

fun_a=dot_product(cp_a1,s1)*we1+dot_product(cp_a2,s2)*we2+dot_product(cp_a3,s3)*we3-dot_product(nf,r10)*omega
fun_b=cp_b1*we1+cp_b2*we2+cp_b3*we3+nf*omega

res_ar=1.0d-7*JJr*fun_a
res_ai=1.0d-7*JJi*fun_a

call my_cross(JJr,fun_b,cp_r)
call my_cross(JJi,fun_b,cp_i)
res_br=-1.0d-7*cp_r
res_bi=-1.0d-7*cp_i
end subroutine post_ab_tri_fabbri
! ******************* POST E FABBRI TRIANGLE INTEGRAL *******************
! Static Fabbri gradient integral over one triangular source patch for real
! and imaginary surface charge densities used by fun_E_compute_tri.
subroutine post_e_tri_fabbri(PPh,rhor,rhoi,PP0,eps,res_er,res_ei)
implicit none
real*8, dimension(3,3) :: PPh
real*8 :: rhor, rhoi, pi, epsilon0
real*8, dimension(3) :: PP0, res_er, res_ei
real*8, dimension(3) :: r1,r2,r3,e1,e2,e3,s1,s2,s3,r10,r20,r30
real*8, dimension(3) :: vf,nf,cp_num,cp_b1,cp_b2,cp_b3
real*8 :: l1,l2,l3,d10,d20,d30,we1,we2,we3,num,den,omega,eps
real*8, dimension(3) :: grad_wf

pi=4.0d0*datan(1.0d0)
epsilon0=8.85418781762d-12

! Triangle vertices and directed local edges.
r1=PPh(:,1)
r2=PPh(:,2)
r3=PPh(:,3)
e1=r3-r2
e2=r1-r3
e3=r2-r1

! Edge lengths and edge unit vectors.
l1=norm2(e1)
l2=norm2(e2)
l3=norm2(e3)
s1=e1/l1
s2=e2/l2
s3=e3/l3

! Unit normal vector.
call my_cross(e3,e1,vf)
nf=vf/norm2(vf)

! Distances from target point to each vertex, with eps regularization.
r10=r1-PP0
r20=r2-PP0
r30=r3-PP0
call norm_eps(r10,eps,d10)
call norm_eps(r20,eps,d20)
call norm_eps(r30,eps,d30)

we1=log((d30+d20+l1)/(d30+d20-l1))
we2=log((d10+d30+l2)/(d10+d30-l2))
we3=log((d10+d20+l3)/(d10+d20-l3))

call my_cross(r20,r30,cp_num)
num=dot_product(r10,cp_num)
den=d10*d20*d30+d30*dot_product(r10,r20)+d20*dot_product(r10,r30)+d10*dot_product(r20,r30)
omega=2*atan2(num,den)

call my_cross(nf,s1,cp_b1)
call my_cross(nf,s2,cp_b2)
call my_cross(nf,s3,cp_b3)
grad_wf=cp_b1*we1+cp_b2*we2+cp_b3*we3+nf*omega

res_er=-rhor/(4.0d0*pi*epsilon0)*grad_wf
res_ei=-rhoi/(4.0d0*pi*epsilon0)*grad_wf
end subroutine post_e_tri_fabbri
! ******************************************************
subroutine htinsedge ( ind, ab, htedgpowersiz,edg, edght, edglinks )
  implicit none
  integer*8 ab(2)
  integer*8 ind,htedgpowersiz
  integer*8 k
  integer*8 leni
  integer*8 edg(2,*),edght(*),edglinks(*)
  integer*8 fhash
  external fhash
  leni=2
  k=fhash(ab, leni, htedgpowersiz, htedgpowersiz)
  edg(1:2,ind)=ab(1:2)
  edglinks(ind) = edght(k)
  edght(k) = ind
end
! ******************************************************
function htsrcedge ( ab, htedgpowersiz,edg, edght, edglinks )
  implicit none
  integer*8 ab(2),htedgpowersiz
  integer*8 htsrcedge
  integer*8 ind
  integer*8 k
  integer*8 leni
  integer*8 edg(2,*),edght(*),edglinks(*)
  integer*8 fhash
  external fhash
  leni=2
  k=fhash(ab, leni, htedgpowersiz, htedgpowersiz)
  ind = edght(k)
  do
    if ( ind == 0 ) then
      exit
    end if
    if ( edg(1,ind) == ab(1) .and. edg(2,ind) == ab(2) )then
            exit
    endif
    ind = edglinks(ind)
  end do
  htsrcedge = ind
end
! ******************************************************
integer*8 function fhash(arr,siz,seed,cut)
implicit none
integer*8 arr(*),siz,seed,cut
integer*8 i,shft
!FNV hash
fhash = 1966136261
do i=1,siz
   fhash=ieor(fhash*16777619,arr(i))
enddo
shft=ishft(1,cut)-1
fhash=iand(fhash,shft)+1
!write(6,*) 'fhash:',arr(1:siz),fhash,cut
end function
! ******************************************************
double precision function log2(n)
implicit none
integer*8 n
log2=log(dble(n))/log(dble(2))
end function

// Lengths in angstrom. A site record has q, dipole xyz and Buckingham Qxx,yy,zz,xy,xz,yz.
__device__ void Qtimes(const double *s, const double *r, double *v) {
    v[0]=s[4]*r[0]+s[7]*r[1]+s[8]*r[2];
    v[1]=s[7]*r[0]+s[5]*r[1]+s[9]*r[2];
    v[2]=s[8]*r[0]+s[9]*r[1]+s[6]*r[2];
}
__device__ double dot3(const double *a,const double *b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
// Sources and targets use explicit molecular-image IDs; omit intramolecular permanent fields.
extern "C" __global__ void moments(const double* xt,const double* target,const int* mt,
                          const double* xs,const double* source,const int* ms,
                          int ns,int energy,double* out) {
    int i=blockIdx.x, lane=threadIdx.x;
    const double* t=target+10*i;
    double v[4]={0,0,0,0};
    for(int j=lane;j<ns;j+=blockDim.x){
        if(mt[i]==ms[j])continue;
        const double* s=source+10*j;
        double u[3], Qs[3];
        for(int k=0;k<3;k++) u[k]=xt[3*i+k]-xs[3*j+k];
        double ir=rsqrt(dot3(u,u)), ir2=ir*ir, ir3=ir2*ir, ir4=ir2*ir2;
        for(int k=0;k<3;k++) u[k]*=ir;
        Qtimes(s,u,Qs);
        double sn=dot3(s+1,u), qs=dot3(Qs,u);
        double field[3];
        for(int k=0;k<3;k++){
            field[k]=s[0]*ir2*u[k]+(3*sn*u[k]-s[1+k])*ir3+(5*qs*u[k]-2*Qs[k])*ir4;
            v[k]+=field[k];
        }
        if(energy){
            double Qt[3]; Qtimes(t,u,Qt);
            double qt=dot3(Qt,u), tr=t[4]*s[4]+t[5]*s[5]+t[6]*s[6]
                              +2*(t[7]*s[7]+t[8]*s[8]+t[9]*s[9]);
            v[3]+=t[0]*(s[0]*ir+sn*ir2+qs*ir3)-dot3(t+1,field)
                + s[0]*qt*ir3 + (-2*dot3(s+1,Qt)+5*sn*qt)*ir4
                + (2*tr-20*dot3(Qt,Qs)+35*qt*qs)*ir4*ir/3;
        }
    }
    __shared__ double buf[4][128];
    for(int k=0;k<4;k++)buf[k][lane]=v[k];
    __syncthreads();
    for(int stride=64;stride>0;stride/=2){
        if(lane<stride)for(int k=0;k<4;k++)buf[k][lane]+=buf[k][lane+stride];
        __syncthreads();
    }
    if(lane==0)for(int k=0;k<4;k++)out[4*i+k]=buf[k][0];
}
// Symmetric alpha-preconditioned variational mutual induced-dipole matrix.
extern "C" __global__ void matrix(const double* x,const double* al,int n,float* out) {
    int i=blockIdx.y, j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=n)return;
    double u[3], l3=0, l5=0;
    if(i!=j){
        for(int k=0;k<3;k++)u[k]=x[3*i+k]-x[3*j+k];
        double ir=rsqrt(dot3(u,u)),ir3=ir*ir*ir, aa=sqrt(al[i]*al[j]);
        double t=0.39/(aa*ir3);
        double e=t<45?exp(-t):0;
        l3=aa*(1-e)*ir3; l5=3*aa*(1-(1+t)*e)*ir3;
        for(int k=0;k<3;k++)u[k]*=ir;
    } else {
        u[0]=u[1]=u[2]=0; l3=1;
    }
    for(int a=0;a<3;a++)for(int b=0;b<3;b++)
        out[(long long)(3*i+a)*(3*n)+3*j+b]=(a==b?l3:0)-l5*u[a]*u[b];
}

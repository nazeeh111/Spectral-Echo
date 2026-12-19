// Optional accelerated state propagation for the three-term benchmark only.
#include <complex.h>
#include <math.h>

void propagate(int n, int pai, double scale, double delta, int *codes,
               double *angles, double *b, double *c, double *draw,
               double *out, double *sign, int *counts) {
    double sn[3], cs[3];
    for(int j=0;j<3;++j) {
        double a = scale*(pai ? delta/2 : angles[j]);
        sn[j]=sin(a); cs[j]=cos(a);
    }
    double ns=sin(scale*acos(-1.)/2), nc=cos(scale*acos(-1.)/2);
    for(int i=0;i<n;++i) {
        double complex v[4]={1,0,0,0};
        for(int s=0;s<(i%48)*4;++s) {
            for(int j=0;j<3;++j) {
                double u = pai ? *draw++ : 0.;
                if(pai && u>=b[j]+c[j]) continue;
                int neg = pai && u<c[j];
                if(neg) sign[i]*=-1;
                int p=codes[j];
                if(p==3 || p==-3) counts[i]+=2;
                double co=neg?nc:cs[j];
                double complex si=-I*(neg?ns:sn[j]);
                if(p<0) {
                    v[0]*=co+si;
                    v[1]*=co+(((-p)&1)?-si:si);
                    v[2]*=co+(((-p)&2)?-si:si);
                    v[3]*=co+(p==-3?si:-si);
                } else {
                    for(int x=0;x<4;++x) {
                        int y=x^p;
                        if(y>x) {
                            double complex tmp=v[x];
                            v[x]=co*tmp+si*v[y];
                            v[y]=co*v[y]+si*tmp;
                        }
                    }
                }
            }
        }
        for(int j=0;j<4;++j) out[4*i+j]=creal(v[j]*conj(v[j]));
    }
}

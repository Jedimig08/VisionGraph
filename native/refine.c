#include <math.h>
#include <stdlib.h>
#include <string.h>
// refine(gray,w,h,corners[8],cfg...,out_corners[8],out_rms[1],out_edge_rms[4]) -> 1 success 0 fail
static int cmp_double(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y);}
static double median_of(double*v,int n){qsort(v,n,sizeof(double),cmp_double);return n%2?v[n/2]:0.5*(v[n/2-1]+v[n/2]);}
int refine(const float*gray,int w,int h,const double*corners,
 int samples,double radius,double step,double min_grad,int min_inliers,
 double max_fit,double max_shift,double margin,double min_edge,
 double*out,double*out_rms,double*out_edge_rms){
 int reach=(int)ceil(radius/step); if(reach<1)reach=1;
 int nscan=2*reach+1;
 double *offsets=malloc(nscan*sizeof(double));
 for(int i=0;i<nscan;i++) offsets[i]=-radius+ (2*radius)*i/(nscan-1);
 double spacing=offsets[1]-offsets[0];
 float *intens=malloc(nscan*sizeof(float));
 float *mag=malloc(nscan*sizeof(float));
 double line_pt[4][2], line_dir[4][2], line_rms[4];
 for(int e=0;e<4;e++){
   double sx=corners[e*2], sy=corners[e*2+1];
   double ex=corners[((e+1)%4)*2]-sx, ey=corners[((e+1)%4)*2+1]-sy;
   double len=hypot(ex,ey);
   if(len<min_edge){free(offsets);free(intens);free(mag);return 0;}
   double tx=ex/len, ty=ey/len, nx=-ty, ny=tx;
   double *pts=malloc(samples*2*sizeof(double)); int npts=0;
   for(int s=0;s<samples;s++){
     double frac=margin+(1-2*margin)*(samples==1?0:(double)s/(samples-1));
     double bx=sx+frac*ex, by=sy+frac*ey;
     int valid=1;
     for(int k=0;k<nscan;k++){
       double x=(float)(bx+offsets[k]*nx), y=(float)(by+offsets[k]*ny);
       if(x<0||y<0||x>w-1||y>h-1){valid=0;}
       double cx=x<0?0:(x>w-1?w-1:x), cy=y<0?0:(y>h-1?h-1:y);
       int x0=(int)floor(cx), y0=(int)floor(cy);
       int x1=x0+1<w?x0+1:x0, y1=y0+1<h?y0+1:y0;
       double fx=cx-x0, fy=cy-y0;
       float ffx=(float)fx, ffy=(float)fy;
       float v00=gray[y0*w+x0],v10=gray[y0*w+x1],v01=gray[y1*w+x0],v11=gray[y1*w+x1];
       intens[k]=(v00*(1-ffx)+v10*ffx)*(1-ffy)+(v01*(1-ffx)+v11*ffx)*ffy;
     }
     if(!valid) continue;
     for(int k=0;k<nscan;k++){
       if(k==0) mag[k]=fabs((intens[1]-intens[0])/spacing);
       else if(k==nscan-1) mag[k]=fabs((intens[k]-intens[k-1])/spacing);
       else mag[k]=fabs((intens[k+1]-intens[k-1])/(2*spacing));
     }
     int peak=-1;
     for(int k=1;k<nscan-1;k++){
       if(mag[k]>=mag[k-1]&&mag[k]>=mag[k+1]&&mag[k]>=min_grad){peak=k;break;}
     }
     if(peak<0) continue;
     double left=mag[peak-1],centre=mag[peak],right=mag[peak+1];
     double denom=left-2*centre+right;
     double delta=0;
     if(fabs(denom)>1e-9){delta=0.5*(left-right)/denom; if(delta>0.5)delta=0.5; if(delta<-0.5)delta=-0.5;}
     double off=offsets[peak]+delta*spacing;
     pts[npts*2]=bx+off*nx; pts[npts*2+1]=by+off*ny; npts++;
   }
   if(npts<min_inliers){free(pts);free(offsets);free(intens);free(mag);return 0;}
   // fit with outlier rejection, plain floats
   double cx=0,cy=0,dirx=0,diry=0; double *res=malloc(npts*sizeof(double));
   int *sel=malloc(npts*sizeof(int)); for(int i=0;i<npts;i++)sel[i]=i; int nsel=npts;
   for(int pass=0;pass<2;pass++){
     cx=cy=0; for(int i=0;i<nsel;i++){cx+=pts[sel[i]*2];cy+=pts[sel[i]*2+1];} cx/=nsel;cy/=nsel;
     double sxx=0,sxy=0,syy=0;
     for(int i=0;i<nsel;i++){double dx=pts[sel[i]*2]-cx,dy=pts[sel[i]*2+1]-cy;sxx+=dx*dx;sxy+=dx*dy;syy+=dy*dy;}
     if(pass==0 && sxx+syy<1e-18){free(pts);free(res);free(sel);free(offsets);free(intens);free(mag);return 0;}
     double theta=0.5*atan2(2*sxy,sxx-syy); dirx=cos(theta);diry=sin(theta);
     for(int i=0;i<nsel;i++){double dx=pts[sel[i]*2]-cx,dy=pts[sel[i]*2+1]-cy;res[i]=fabs(dy*dirx-dx*diry);}
     if(pass==1) break;
     double *tmp=malloc(nsel*sizeof(double)); memcpy(tmp,res,nsel*sizeof(double));
     double med=median_of(tmp,nsel);
     for(int i=0;i<nsel;i++)tmp[i]=fabs(res[i]-med);
     double mad=median_of(tmp,nsel); free(tmp);
     double cutoff=med+3*1.4826*mad; if(cutoff<0.5)cutoff=0.5; if(cutoff>max_fit)cutoff=max_fit;
     int *ns=malloc(npts*sizeof(int)); int nn=0;
     for(int i=0;i<nsel;i++) if(res[i]<=cutoff) ns[nn++]=sel[i];
     if(nn<min_inliers){free(pts);free(res);free(sel);free(ns);free(offsets);free(intens);free(mag);return 0;}
     if(nn==nsel){free(ns);break;}
     free(sel);sel=ns;nsel=nn;
   }
   double ss=0; for(int i=0;i<nsel;i++)ss+=res[i]*res[i];
   double rms=sqrt(ss/nsel);
   free(pts);free(res);free(sel);
   if(rms>max_fit){free(offsets);free(intens);free(mag);return 0;}
   line_pt[e][0]=cx;line_pt[e][1]=cy;line_dir[e][0]=dirx;line_dir[e][1]=diry;line_rms[e]=rms;
 }
 free(offsets);free(intens);free(mag);
 double refined[8];
 for(int i=0;i<4;i++){
   int a=(i+3)%4,b=i;
   double denom=line_dir[a][0]*line_dir[b][1]-line_dir[a][1]*line_dir[b][0];
   if(fabs(denom)<1e-6)return 0;
   double ox=line_pt[b][0]-line_pt[a][0], oy=line_pt[b][1]-line_pt[a][1];
   double dist=(ox*line_dir[b][1]-oy*line_dir[b][0])/denom;
   refined[i*2]=line_pt[a][0]+dist*line_dir[a][0];
   refined[i*2+1]=line_pt[a][1]+dist*line_dir[a][1];
   if(!isfinite(refined[i*2])||!isfinite(refined[i*2+1]))return 0;
 }
 // convex
 int pos=0,neg=0;
 for(int i=0;i<4;i++){
   int p=(i+3)%4,n=(i+1)%4;
   double ax=refined[i*2]-refined[p*2],ay=refined[i*2+1]-refined[p*2+1];
   double bx=refined[n*2]-refined[i*2],by=refined[n*2+1]-refined[i*2+1];
   double cross=ax*by-ay*bx;
   if(cross>1e-9)pos++; else if(cross<-1e-9)neg++;
 }
 if(!(pos==4||neg==4))return 0;
 double maxs=0;
 for(int i=0;i<4;i++){double d=hypot(refined[i*2]-corners[i*2],refined[i*2+1]-corners[i*2+1]);if(d>maxs)maxs=d;}
 if(maxs>max_shift)return 0;
 memcpy(out,refined,8*sizeof(double));
 double ss=0;for(int i=0;i<4;i++){ss+=line_rms[i]*line_rms[i];out_edge_rms[i]=line_rms[i];}
 *out_rms=sqrt(ss/4);
 return 1;
}

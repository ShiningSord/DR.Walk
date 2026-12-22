// Continuous 2-D Walkin' Robin. The geometry, the ray, the volume point, flat
// quadrature sample and roulette decision are shared by all scores on a path.
#include <cstdio>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>
using namespace std;
namespace {
constexpr double PI=3.1415926535897932384626433832795;
constexpr int N=512, GRID=192;
constexpr double DA=2*PI/N, CAP=.625, FCAP=.008;
struct V {
    double x,y;
    V operator+(V b)const{return{x+b.x,y+b.y};}
    V operator-(V b)const{return{x-b.x,y-b.y};}
    V operator*(double s)const{return{x*s,y*s};}
    double dot(V b)const{return x*b.x+y*b.y;}
    double sq()const{return dot(*this);}
};
V unit(double a){return {cos(a),sin(a)};}
struct RNG {
    // Random123 Philox4x32-10. The counter identifies block, path, query, stream.
    uint32_t a=0,b,c,d,k0,k1,buf[4];int i=4;
    RNG(uint64_t seed,uint32_t stream,uint32_t query,uint32_t path):
        b(path),c(query),d(stream),k0(seed),k1(seed>>32){}
    inline void refill(){
        uint32_t w=a++,x=b,y=c,z=d,lo=k0,hi=k1;
        for(int r=0;r<10;r++){
            uint64_t A=0xD2511F53ull*w,B=0xCD9E8D57ull*y;
            w=uint32_t(B>>32)^x^lo;x=uint32_t(B);
            y=uint32_t(A>>32)^z^hi;z=uint32_t(A);
            lo+=0x9E3779B9u; hi+=0xBB67AE85u;
        }
        buf[0]=w;buf[1]=x;buf[2]=y;buf[3]=z;i=0;
    }
    inline double u(){if(i==4)refill();return (buf[i++]+.5)*0x1p-32;}
};
// I0(2r)=sum t^j/(j!)^2, K0(2r)=-(log r+gamma)I0(2r)+sum H_j t^j/(j!)^2.
// Radial derivatives D and E give I1 and K1 with the log singularity canceled.
// With R<=.625 the neglected terms of these series are below double precision.
struct Series{double I,H,D,E;};
template<int J> inline Series series(double t){
    double i=1,h=0,d=0,e=0,a=1,m=0;
    #pragma clang loop unroll(full)
    for(int j=1;j<=J;j++){
        a*=t/(j*j); m+=1./j;i+=a;h+=a*m;d+=2*j*a;e+=2*j*a*m;
    }
    return {i,h,d,e};
}
inline Series evals(double t){return t<.0001?series<4>(t):(t<.04?series<7>(t):series<11>(t));}
struct Kernel{double g,q,ratio;}; // g = 2*pi G, q = -2*pi r G'
struct Ball {
    double R,T,A,survive;
    Ball(double r):R(r),T(r*r){
        auto f=evals(T);survive=1/f.I;A=f.H*survive;
    }
    inline Kernel at(double u)const{
        double s=u*u*T,z=-log(u);auto v=evals(s);
        // Q=I-D_H+D_I(A-z). For nearly equal radii, integrate Q in log radius
        // using Gauss quadrature instead of subtracting almost identical K0 terms.
        double q=v.I-v.E+v.D*(A-z);
        double g=v.I*(z-A)+v.H;
        if(z<.002){
            double mean=0;
            constexpr double a=.5*0.774596669241483377;
            for(double c:{.5-a,.5,.5+a}){
                auto h=evals(T*exp(-2*z*c));
                mean+=(c==.5?4./9:5./18)*(h.I-h.E+h.D*(A-z*c));
            }
            return {z*mean,q,mean};
        }
        return {g,q,g/z};
    }
    inline double mass()const{
        // Exact logarithmic moments of each analytic series term on the diameter.
        double a=1,h=0,total=1-A;
        for(int j=1;j<=4;j++){
            a*=T/(j*j);h+=1./j;double v=1./(2*j+1);
            total+=a*v*(v+h-A);
        }
        return R/PI*total;
    }
};
struct Segment {
    V a,t,n;double len,mu;bool outer;
    double distance2(V x)const{
        V b=x-a;double v=clamp(b.dot(t),0.,len);
        return (b-t*v).sq();
    }
    double plane(V x)const{return (a-x).dot(n);}
    double limit2(double p,double d2)const{
        if(p<=0)return d2;
        double z=2*p/(1.01*mu);
        return d2<=z?2.71828182845904523536*z:d2*exp(z/d2);
    }
    double exact(V x)const{return limit2(plane(x),distance2(x));}
};
struct Node{double x0,x1,y0,y1;int a,b,left,right;};
struct Bound{double lo;int i;};
struct Geometry{
    Segment seg[2*N];
    vector<Node> nodes;
    vector<Bound> lists[GRID*GRID];
    double clearance[2*N];
    static V vertex(int j,bool outer){
        double a=(j-.5)*DA;
        return unit(a)*(outer?1.:.44*(1+.16*cos(4*a-.5)+.11*sin(3*a+.3)));
    }
    Geometry(){
        for(int j=0;j<2*N;j++){
            bool out=j>=N;
            V a=vertex(j%N,out),b=vertex((j+1)%N,out),v=b-a;
            double len=sqrt(v.sq());V t=v*(1/len),n={t.y,-t.x};
            seg[j]={a,t,n*(out?1.:-1.),len,out?2.:1.5,out};
        }
        nodes.reserve(2048);build(0,2*N);
        // Verify the diameter rule for the entire segment: non-neighbors are
        // separated by the precomputed minimum segment-to-segment distance.
        for(int i=0;i<2*N;i++){
            double l=FCAP*FCAP;
            for(int j=0;j<2*N;j++){
                if(i==j)continue;
                if(i/N==j/N && (abs(i-j)==1||abs(i-j)==N-1))continue;
                auto &a=seg[i],&b=seg[j];
                l=min({l,a.distance2(b.a),a.distance2(b.a+b.t*b.len),
                       b.distance2(a.a),b.distance2(a.a+a.t*a.len)});
            }
            clearance[i]=sqrt(l);
        }
        // Certified accelerator. For every cell enclose both p and d of each
        // segment. R_limit is nondecreasing in each, also across p=0.
        for(int k=0;k<GRID*GRID;k++){
            V x={(k%GRID+.5)*2/GRID-1,(k/GRID+.5)*2/GRID-1};
            double delta=sqrt(2.)/GRID+1e-13;
            if(x.sq()>1.025||x.sq()<.065)continue;
            double hi=CAP*CAP;
            Bound candidate[2*N];int count=0;
            for(int j=0;j<2*N;j++){
                auto &e=seg[j];
                double p=e.plane(x),d2=e.distance2(x);
                if(d2>(sqrt(hi)+delta)*(sqrt(hi)+delta))continue;
                double d=sqrt(d2),l=max(0.,d-delta),b=d+delta;
                double err=(abs(e.n.x)+abs(e.n.y))/GRID+1e-13;
                double lo=e.limit2(p-err,l*l);
                if(lo<=hi){
                    candidate[count++]={lo,j};
                    hi=min(hi,e.limit2(p+err,b*b));
                }
            }
            auto &v=lists[k];
            for(int j=0;j<count;j++)if(candidate[j].lo<=hi+1e-13)v.push_back(candidate[j]);
            sort(v.begin(),v.end(),[](Bound a,Bound b){return a.lo<b.lo;});
        }
    }
    int build(int a,int b){
        int k=nodes.size();nodes.push_back({});Node& n=nodes[k];
        n={2,-2,2,-2,a,b,-1,-1};
        for(int i=a;i<b;i++)for(V v:{seg[i].a,seg[i].a+seg[i].t*seg[i].len}){
            n.x0=min(v.x,n.x0);n.x1=max(v.x,n.x1);n.y0=min(v.y,n.y0);n.y1=max(v.y,n.y1);
        }
        if(b-a>4){n.left=build(a,(a+b)/2);n.right=build((a+b)/2,b);}
        return k;
    }
    double radius(V x)const{
        int a=clamp(int((x.x+1)*(GRID*.5)),0,GRID-1),b=clamp(int((x.y+1)*(GRID*.5)),0,GRID-1);
        double r2=CAP*CAP;
        for(auto &p:lists[b*GRID+a]){
            if(p.lo>=r2)break;
            r2=min(r2,seg[p.i].exact(x));
        }
        return sqrt(r2)*(1.-2e-13);
    }
    int hit(V x,V w,double &r)const{
        double ix=1/w.x,iy=1/w.y;
        int stack[32],n=1,hit=-1;stack[0]=0;
        while(n){
            auto &b=nodes[stack[--n]];
            double l=(b.x0-x.x)*ix,h=(b.x1-x.x)*ix;
            double u=(b.y0-x.y)*iy,v=(b.y1-x.y)*iy;
            if(max({min(l,h),min(u,v),0.})>min({max(l,h),max(u,v),r}))continue;
            if(b.left>=0){stack[n++]=b.left;stack[n++]=b.right;continue;}
            for(int i=b.a;i<b.b;i++){
                auto &e=seg[i];double c=w.dot(e.n);
                if(c<=0)continue;
                double z=e.plane(x)/c;
                if(z<=0||z>=r)continue;
                double s=(x+w*z-e.a).dot(e.t);
                if(s>=-2e-15&&s<=e.len+2e-15){hit=i;r=z;}
            }
        }
        return hit;
    }
    V start(V x,int &side)const{
        if(side<0)return x;
        int base=side*N,idx=base;
        double best=1e10;
        for(int i=base;i<base+N;i++){
            double d=seg[i].distance2(x);
            if(d<best){idx=i;best=d;}
        }
        side=idx;auto &e=seg[idx];
        // Project on the prescribed radial line, so all tangent stencils have
        // identical angles on the analytic domain and its polygonal approximation.
        return x*(e.a.dot(e.n)/x.dot(e.n));
    }
};
const Geometry& geometry(){static const Geometry g;return g;}
struct Spline{
    const double *c;
    struct Basis{
        double b[4],d[4],dd[4];int i;
        Basis(double x){
            x=(x+1.2)*40;i=int(x);double t=x-i,s=1-t;--i;
            b[0]=s*s*s/6;b[1]=(4-6*t*t+3*t*t*t)/6;b[2]=(4-6*s*s+3*s*s*s)/6;b[3]=t*t*t/6;
            d[0]=-20*s*s;d[1]=20*t*(3*t-4);d[2]=20*s*(4-3*s);d[3]=20*t*t;
            dd[0]=1600*s;dd[1]=1600*(3*t-2);dd[2]=1600*(1-3*t);dd[3]=1600*t;
        }
    };
    // mode 0 v, 1 n.grad v, 2 -laplacian v + 4 v, 3 Robin
    template<int mode> inline double eval(V p,V n={0,0},double h=0)const{
        Basis x(p.x),y(p.y);double v=0;
        for(int j=0;j<4;j++){
            const double *a=c+97*(y.i+j)+x.i;
            double f=0,d=0,l=0;
            for(int i=0;i<4;i++){
                f+=x.b[i]*a[i];d+=x.d[i]*a[i];l+=x.dd[i]*a[i];
            }
            if constexpr(mode==0)v+=y.b[j]*f;
            if constexpr(mode==1||mode==3)v+=(y.b[j]*n.x)*d+(y.d[j]*n.y+h*y.b[j])*f;
            if constexpr(mode==2)v+=(4*y.b[j]-y.dd[j])*f-y.b[j]*l;
        }
        return v;
    }
};
struct Diagnostics{
    long long steps=0,walls=0,flats=0,bad=0,negative=0,over=0,near=0;double rho_min=1,rho_max=0;
    void merge(const Diagnostics& a){
        steps+=a.steps;walls+=a.walls;flats+=a.flats;bad+=a.bad;negative+=a.negative;over+=a.over;near+=a.near;
        rho_min=min(rho_min,a.rho_min);rho_max=max(rho_max,a.rho_max);
    }
};
struct Scores{double y=0,ycv=0,p=0;};
inline double interp(const double *a,double f,int n){
    int j=int(f);double t=f-j;
    return a[j%n]*(1-t)+a[(j+1)%n]*t;
}
struct Problem {
    const Geometry& g;Spline sp;const double *load;int ns;bool adj;
    inline void wall(Scores& s,V p,bool outer,double k)const{
        if(!outer)return;
        if(adj){
            double a=atan2(p.y,p.x);if(a<0)a+=2*PI;
            double t=ns/(2*PI)*a;
            s.y+=k*interp(load,t,ns);s.ycv+=k*interp(load+ns,t,ns);
        }else{
            double a=k*4*(p.x*p.x-p.y*p.y)/p.sq();s.y+=a;s.ycv+=a;
        }
    }
    Scores path(V x,int side,RNG& rnd,Diagnostics &diag,double rr)const{
        double throughput=1;
        Scores s;
        for(int step=0;step<50000;step++){
            ++diag.steps;
            double R,den=1,alpha=.5;int limb=-1;
            V w;
            if(side<0){
                R=g.radius(x);
                if(R<2e-13){
                    // A tangent disk exit may round exactly onto the polygon.
                    // Reclassify the same point as a trace, never take a small hop.
                    double d2=4.1e-26;
                    for(int k=0;k<2*N;k++){
                        double z=g.seg[k].distance2(x);
                        if(z<d2){side=k;d2=z;}
                    }
                }
            }
            if(side>=0){
                ++diag.flats;
                auto &e=g.seg[side];double a=(x-e.a).dot(e.t);
                R=min({g.clearance[side],a,e.len-a})*(1-2e-13);
                if(R<2e-13){
                    // At a vertex to machine precision use the exact sector angle
                    // and both incident radial faces, with no transport offset.
                    ++diag.near;
                    int base=(side/N)*N,next=base+(side%N+(a>e.len*.5?1:0))%N;
                    int prev=base+(next-base+N-1)%N;
                    const auto &p=g.seg[prev],&q=g.seg[next];
                    x=q.a;R=.25*min(p.len,q.len);
                    V v=p.t*(-1),z=q.t;
                    if(q.outer)swap(v,z);
                    double angle=atan2(v.x*z.y-v.y*z.x,v.dot(z));
                    if(angle<0)angle+=2*PI;
                    alpha=angle/(2*PI);
                    V rot=unit(angle*rnd.u());
                    w={v.x*rot.x-v.y*rot.y,v.y*rot.x+v.x*rot.y};
                    limb=rnd.u()<.5?prev:next;side=next;
                }else{
                    V v=unit(PI*rnd.u());w=e.t*v.x-e.n*v.y;
                }
            }else{
                w=unit(2*PI*rnd.u());
            }
            if(!(R>0)){fprintf(stderr,"radius %.17g %.17g side %d step %d q %u i %u\n",x.x,x.y,side,step,rnd.c,rnd.b);++diag.bad;return s;}
            Ball ball(R);
            double t=R;int hit=-1;
            if(side>=0){
                auto &e=g.seg[limb>=0?limb:side];double mass=e.mu*ball.mass()/alpha;den=1+mass;
                double u=rnd.u()*rnd.u();
                double sign=limb>=0?(limb==side?1.:-1.):(rnd.u()>.5?1.:-1.);
                V z=x+e.t*(sign*u*R);
                double coeff=throughput/den*R/(PI*alpha)*ball.at(u).ratio;
                wall(s,z,e.outer,coeff);
                s.p+=coeff*sp.eval<1>(z,e.n)+throughput*mass/den*sp.eval<0>(x);
            }else hit=g.hit(x,w,t);
            double u=sqrt(rnd.u()*rnd.u());
            if(u*R<t){
                V p=x+w*(u*R);double k=throughput/den*.25*R*R*ball.at(u).ratio;
                if(!adj){double f=k*(2+1.5*cos(PI*p.x)*sin(PI*p.y));s.y+=f;s.ycv+=f;}
                s.p+=k*sp.eval<2>(p);
            }
            double weight=ball.survive/den;
            V z=x+w*t;
            if(hit>=0){
                ++diag.walls;
                auto &e=g.seg[hit];auto b=ball.at(t/R);
                double k=b.g*t/w.dot(e.n);
                wall(s,z,e.outer,throughput*k);
                s.p+=throughput*k*sp.eval<3>(z,e.n,e.mu);
                weight=b.q-e.mu*k;
                if(weight<0)++diag.negative;
                if(weight>b.q+1e-14||weight>1+1e-14)++diag.over;
                diag.rho_min=min(diag.rho_min,weight);diag.rho_max=max(diag.rho_max,weight);
            }
            throughput*=weight;
            if(throughput<rr){
                if(rnd.u()*rr>=throughput)return s;
                throughput=rr;
            }
            x=z;side=hit;
        }
        fprintf(stderr,"limit %.17g %.17g side %d R=%.17g q %u i %u\n",x.x,x.y,side,g.radius(x),rnd.c,rnd.b);++diag.bad;return s;
    }
};
}
extern "C" void walk(int nq,int count,int nth,uint64_t seed,int stream,const double *xy,const double *coeff,
                     int ns,const double* loads,double rr,double *out,double *stats){
    const auto &g=geometry();Problem p{g,{coeff},loads,ns,stream==1};
    vector<Diagnostics> ds(nth);vector<thread> threads;atomic<int> cursor{0};
    // Independent halves. Centering the control and folding are done by the caller.
    for(int j=0;j<nth;j++)threads.emplace_back([&,j](){
        Diagnostics d;
        while(true){
            int q=cursor.fetch_add(1);if(q>=nq)break;
            int side=int(xy[q*3+2]);V x=g.start({xy[3*q],xy[3*q+1]},side);
            double *o=out+q*16;o[14]=x.x;o[15]=x.y;
            double v=p.sp.eval<0>(x);
            for(int i=0;i<count;i++){
                RNG rng(seed,stream,q,i);
                auto f=p.path(x,side,rng,d,rr);
                double *b=o+7*(i>=count/2),c=f.p-v;
                b[0]+=f.y;b[1]+=f.ycv;b[2]+=c;b[3]+=f.y*f.y;b[4]+=f.ycv*f.ycv;b[5]+=c*c;b[6]+=c*f.ycv;
            }
        }
        ds[j]=d;
    });
    for(auto& v:threads)v.join();
    Diagnostics d;for(auto& v:ds)d.merge(v);
    int i=0;for(auto v:{d.steps,d.walls,d.flats,d.bad,d.negative,d.over,d.near})stats[i++]=double(v);
    stats[7]=d.rho_min;stats[8]=d.rho_max;
}
extern "C" void test_ball(int n,const double* r,const double* u,double *out){
    for(int i=0;i<n;i++){
        Ball b(r[i]);Kernel k=b.at(u[i]);
        out[i*5]=k.g;out[i*5+1]=k.q;out[i*5+2]=k.ratio;out[i*5+3]=b.survive;out[i*5+4]=b.mass();
    }
}
extern "C" void test_geometry(int n,const double *xy,double *out){
    const auto &g=geometry();
    for(int i=0;i<n;i++){
        V p{xy[2*i],xy[2*i+1]};double r=CAP*CAP;
        for(auto& e:g.seg)r=min(r,e.exact(p));
        out[2*i]=g.radius(p);out[2*i+1]=sqrt(r);
    }
}

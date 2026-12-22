// Shared C++17 / Metal walk. The integer Philox arithmetic is identical
// across backends. The reference implementation runs on one CPU thread.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define DCONST constant
#define DDEVICE device
#define DTHREAD thread
using V2 = float2;
using Row4 = float4;
#else
#pragma clang fp contract(off)
#include <cmath>
using std::fabs;
using std::floor;
using std::isfinite;
using std::log;
using std::sin;
using std::sqrt;
#define DCONST const
#define DDEVICE
#define DTHREAD
struct V2 {
    float x, y;
    V2 operator+(V2 v) const { return {x+v.x, y+v.y}; }
    V2 operator*(float w) const { return {x*w, y*w}; }
};
struct Row4 {
    float x, y, z, w;
    float operator[](int k) const { return k == 0 ? x : k == 1 ? y : k == 2 ? z : w; }
};
static inline DUInt mulhi(DUInt a, DUInt b) { return DUInt((uint64_t(a)*b) >> 32); }
#endif

static DCONST float inv_2pi = .15915494309189533577f;
static inline float minf(float a, float b) { return a < b ? a : b; }
static inline float maxf(float a, float b) { return a > b ? a : b; }
static inline float clampf(float v, float a, float b) { return maxf(a, minf(v, b)); }

struct Words { DUInt a, b, c, d; };
static inline Words philox(DarcyPhilox p) {
    for (int round = 0; round < 10; ++round) {
        const DUInt lo0 = 0xD2511F53u*p.a, lo1 = 0xCD9E8D57u*p.c;
        const DUInt a = mulhi(0xCD9E8D57u, p.c) ^ p.b ^ p.k0;
        const DUInt c = mulhi(0xD2511F53u, p.a) ^ p.d ^ p.k1;
        p.a = a; p.b = lo1; p.c = c; p.d = lo0;
        p.k0 += 0x9E3779B9u; p.k1 += 0xBB67AE85u;
    }
    return {p.a, p.b, p.c, p.d};
}

struct Rng {
    DUInt walk, query, stream, lo, hi;
    DUInt block = 0, lane = 4;
    Words word{};

    DUInt next_word() {
        if (lane == 4) {
            word = philox({block++, walk, query, stream, lo, hi});
            lane = 0;
        }
        switch (lane++) {
            case 0: return word.a;
            case 1: return word.b;
            case 2: return word.c;
            default: return word.d;
        }
    }

    static float uniform(DUInt value) {
        return (float(value >> 9)+.5f)*0x1p-23f;
    }

    float next() { return uniform(next_word()); }
};

struct Draw {
    DUInt walk, query, stream, lo, hi;
    DUInt block = 0;

    Words packet() { return philox({block++, walk, query, stream, lo, hi}); }
    float next() { return Rng::uniform(packet().a); }
};

static inline float line_radius(DUInt a, DUInt b) { return Rng::uniform(a)*Rng::uniform(b); }

static inline V2 arc(float quarters) {
#ifdef __METAL_VERSION__
    float cosine;
    const float sine = sincos(quarters*(.5f*M_PI_F),cosine);
    return {cosine,sine};
#else
    // Evaluate on [-pi/4, pi/4] and rotate by a quadrant.
    const int q = int(quarters) & 3;
    const float t = (quarters-floor(quarters)-.5f)*1.5707963267948966f;
    const float t2 = t*t;
    const float s = t*(1+t2*(-.16666666666666667f+t2*(.00833333333333333f+
                    t2*(-.0001984126984126984f+t2*.0000027557319223985893f))));
    const float c = 1+t2*(-.5f+t2*(.04166666666666667f+t2*(-.001388888888888889f+
                    t2*(.0000248015873015873f-t2*.0000002755731922398589f))));
    const float a = .7071067811865475f*(c-s), b = .7071067811865475f*(c+s);
    switch (q) {
        case 0: return {a,b};
        case 1: return {-b,a};
        case 2: return {-a,-b};
        default: return {b,-a};
    }
#endif
}

static inline bool finite(float value) {
#ifdef __METAL_VERSION__
    // Check the IEEE exponent even when fast math assumes finite operands.
    return (as_type<DUInt>(value) & 0x7f800000u) != 0x7f800000u;
#else
    return isfinite(value);
#endif
}

static inline V2 wall_normal(int wall) {
    switch (wall) {
        case 0: return {-1.,0.};
        case 1: return {1.,0.};
        case 2: return {0.,-1.};
        default: return {0.,1.};
    }
}
static inline float wall_dist(V2 x, int wall) {
    switch (wall) {
        case 0: return x.x;
        case 1: return 1-x.x;
        case 2: return x.y;
        default: return 1-x.y;
    }
}
static inline V2 projected(V2 x, int wall) {
    switch (wall) {
        case 0: return {0.,x.y};
        case 1: return {1.,x.y};
        case 2: return {x.x,0.};
        default: return {x.x,1.};
    }
}
static inline float inner(V2 a, V2 b) { return a.x*b.x+a.y*b.y; }

struct Basis { Row4 w, d, dd; };
static inline Row4 cubic_w(float t) {
    const float s = 1-t, t2 = t*t, s2 = s*s;
    return {s2*s*(1.f/6), (4+t2*(3*t-6))*(1.f/6),
            (4+s2*(3*s-6))*(1.f/6), t2*t*(1.f/6)};
}

static inline Basis cubic_wd(float t) {
    const float s = 1-t, t2 = t*t, s2 = s*s;
    return {cubic_w(t), {-.5f*s2, 1.5f*t2-2*t, 2*s-1.5f*s2, .5f*t2}, {}};
}

static inline Row4 cubic_dd(float t) {
    const float s = 1-t;
    return {s, 3*t-2, 3*s-2, t};
}

static inline Basis cubic_wdd(float t) {
    return {cubic_w(t), {}, cubic_dd(t)};
}

template <bool DERIVATIVE, bool LAPLACIAN>
static inline Basis cubic_basis(float t) {
    if (DERIVATIVE) {
        Basis basis = cubic_wd(t);
        if (LAPLACIAN) basis.dd = cubic_dd(t);
        return basis;
    }
    if (LAPLACIAN) return cubic_wdd(t);
    return {cubic_w(t), {}, {}};
}

static inline Row4 load4(DDEVICE const float *c) {
#ifdef __METAL_VERSION__
    return Row4(*reinterpret_cast<DDEVICE const packed_float4 *>(c));
#else
    return {c[0], c[1], c[2], c[3]};
#endif
}

static inline Row4 shifted(Row4 r, float ref) {
    return {r.x-ref,r.y-ref,r.z-ref,r.w-ref};
}

static inline float sum4(Row4 a, Row4 b) {
    return (a.x*b.x+a.y*b.y)+(a.z*b.z+a.w*b.w);
}

struct Patch {
    DDEVICE const float *ptr;
    int stride;
    float dx, dy, tx, ty;

    Patch(DCONST DarcyProblem &p, DDEVICE const float *coeff, int id, V2 z, bool grid = false) {
        const int nx = p.sx, ny = p.sy;
        float x, y;
        if (grid) {
            dx = float(nx); dy = float(ny);
            x = clampf(z.x*dx,0,dx); y = clampf(z.y*dy,0,dy);
            id = 0;
        } else {
            const int ix = id % int(p.mx), iy = id / int(p.mx);
            dx = float(nx)/(p.x[ix+1]-p.x[ix]);
            dy = float(ny)/(p.y[iy+1]-p.y[iy]);
            x = clampf((z.x-p.x[ix])*dx,0,float(nx));
            y = clampf((z.y-p.y[iy])*dy,0,float(ny));
        }
        const int i = x < nx ? int(x) : nx-1, j = y < ny ? int(y) : ny-1;
        tx = x-i; ty = y-j;
        stride = nx+3;
        ptr = coeff+(id*(ny+3)+j)*stride+i;
    }

    template <bool VALUE, bool DX, bool DY, bool LAP>
    DarcySplineValue evaluate() const {
        const Basis bx = cubic_basis<DX,LAP>(tx), by = cubic_basis<DY,LAP>(ty);
        const Row4 first = load4(ptr);
        const float reference = first.x;
        const Row4 rows[4] = {shifted(first, reference), shifted(load4(ptr+stride), reference),
                              shifted(load4(ptr+2*stride), reference), shifted(load4(ptr+3*stride), reference)};
        const Row4 vx = {sum4(rows[0], bx.w), sum4(rows[1], bx.w), sum4(rows[2], bx.w), sum4(rows[3], bx.w)};
        DarcySplineValue out{};
        if (VALUE) out.value = reference+sum4(vx, by.w);
        if (DX) {
            const Row4 vdx = {sum4(rows[0], bx.d), sum4(rows[1], bx.d),
                              sum4(rows[2], bx.d), sum4(rows[3], bx.d)};
            out.dx = dx*sum4(vdx, by.w);
        }
        if (DY) out.dy = dy*sum4(vx, by.d);
        if (LAP) {
            const Row4 vdd = {sum4(rows[0], bx.dd), sum4(rows[1], bx.dd),
                              sum4(rows[2], bx.dd), sum4(rows[3], bx.dd)};
            out.laplacian = dx*dx*sum4(vdd, by.w)+dy*dy*sum4(vx, by.dd);
        }
        return out;
    }
};

static inline float spline_value_only(DCONST DarcyProblem &p, DDEVICE const float *c, int id, V2 z) {
    return Patch(p,c,id,z).evaluate<true,false,false,false>().value;
}
static inline float spline_laplacian_only(DCONST DarcyProblem &p, DDEVICE const float *c, int id, V2 z) {
    return Patch(p,c,id,z).evaluate<false,false,false,true>().laplacian;
}
static inline float spline_face_flux(DCONST DarcyProblem &p, DDEVICE const float *c, int id, V2 z, int wall) {
    const int nx = p.sx, ny = p.sy;
    const int stride = 2*(nx+ny+6);
    const int first = int(p.mx*p.my)*(nx+3)*(ny+3)+id*stride;
    const bool vertical = wall < 2;
    const int knots = vertical ? ny : nx;
    DCONST float *lines = vertical ? p.y : p.x;
    const int block = vertical ? id/int(p.mx) : id%int(p.mx);
    const float along = vertical ? z.y : z.x;
    const float t = clampf((along-lines[block])*float(knots)/(lines[block+1]-lines[block]),0,float(knots));
    const int i = t < knots ? int(t) : knots-1;
    const int offset = vertical ? wall*(ny+3) : 2*(ny+3)+(wall-2)*(nx+3);
    return sum4(load4(c+first+offset+i),cubic_w(t-i));
}

struct AxisStep {
    int low, high;
    float radius;
    int wall;  // -1 unless this is an incident Neumann wall
};

static inline AxisStep axis_step(DTHREAD float &value, DCONST float *lines, int n, int current,
                                 DUInt dirichlet, int axis, float eps, float eps_interface, bool all_d) {
    const float lo = lines[current], hi = lines[current+1];
    const float dl = value-lo, dh = hi-value;
    if (current > 0 && dl <= eps_interface) {
        value = lo;
        return {current-1,current,minf(lo-lines[current-1],hi-lo),-1};
    }
    if (current < n-1 && dh <= eps_interface) {
        value = hi;
        return {current,current+1,minf(hi-lo,lines[current+2]-hi),-1};
    }
    if (all_d) return {current,current,minf(dl,dh),-1};
    const bool left_d = (dirichlet & (1u << axis)) != 0;
    const bool right_d = (dirichlet & (1u << (axis+1))) != 0;
    if (current == 0 && !left_d && dl <= eps) {
        value = lo;
        return {-1,current,hi-lo,axis};
    }
    if (current == n-1 && !right_d && dh <= eps) {
        value = hi;
        return {current,-1,hi-lo,axis+1};
    }
    const float d0 = current > 0 || left_d ? dl : 2.f;
    const float d1 = current < n-1 || right_d ? dh : 2.f;
    return {current,current,minf(d0,d1),-1};
}

static inline V2 keep_block(DCONST DarcyProblem &p, int id, V2 z) {
    const int ix = id % int(p.mx), iy = id / int(p.mx);
    return {clampf(z.x,p.x[ix],p.x[ix+1]),clampf(z.y,p.y[iy],p.y[iy+1])};
}

static inline int material_axis(DCONST float *lines, int n, float z) {
    int i = 0;
    while (i+1 < n && z >= lines[i+1]) ++i;
    return i;
}

struct Walker {
    DCONST DarcyProblem &p;
    DDEVICE const float *coeff;
    DDEVICE const float *geometry;
    DUInt features;
    float base = 0.f, surr = 0.f;

    bool control() const { return (features & DarcyControl) != 0; }
    bool constant_source() const { return (features & DarcyConstantSource) != 0; }
    bool zero_walls() const { return (features & DarcyZeroWalls) != 0; }
    bool all_d() const { return (features & DarcyAllD) != 0; }
    bool grid() const { return (features & DarcyGrid) != 0; }
    bool is_dirichlet(int i) const { return (p.dirichlet_mask & (1u << i)) != 0; }
    float material(int id) const { return grid() ? geometry[id] : p.a[id]; }

    int grid_cell(float t) const { return int(clampf(t*float(p.mx),0,float(p.mx)-.5f)); }

    V2 keep(int id, V2 z) const {
        if (grid()) return {clampf(z.x,0,1),clampf(z.y,0,1)};
        return keep_block(p,id,z);
    }

    float spline_value(V2 z, int id) const {
        return Patch(p,coeff,id,z,grid()).evaluate<true,false,false,false>().value;
    }

    float spline_gradient(V2 z, int wall) const {
        const Patch patch(p,coeff,0,z,true);
        const float normal = wall < 2 ? patch.evaluate<false,true,false,false>().dx
                                     : patch.evaluate<false,false,true,false>().dy;
        return wall & 1 ? normal : -normal;
    }

    float force(V2 z, int id) const {
        if (constant_source()) return p.beta*p.forcing[0][0];
        if (grid()) {
            DCONST float *f = p.forcing[0];
            const float a = f[1] != 0 ? f[1]*sin(f[2]*z.x)*sin(f[3]*z.y) : 0;
            const float b = f[4] != 0 ? f[4]*sin(f[5]*z.x)*sin(f[6]*z.y) : 0;
            return p.beta*(f[0]+a+b);
        }
        DCONST float *f = p.forcing[id];
        const float x = z.x-p.x[id % int(p.mx)], y = z.y-p.y[id / int(p.mx)];
        const float a = f[0]+x*(f[1]+x*f[2]);
        const float b = f[3]+x*(f[4]+x*f[5]);
        const float c = f[6]+x*(f[7]+x*f[8]);
        const float trig = f[9] != 0 ? f[9]*sin(f[10]*z.x)*sin(f[11]*z.y) : 0;
        return p.beta*(a+y*(b+y*c)+trig);
    }

    DDEVICE const float *grid_wall_at(int wall, int cell) const {
        return geometry+DarcyGridLayout(p.mx).walls+6*(wall*int(p.mx)+cell);
    }

    float boundary_value(V2 z, int id, int wall) const {
        if (zero_walls()) return 0;
        const bool vertical = wall < 2;
        const float t = vertical ? z.y : z.x;
        if (grid()) {
            const int k = grid_cell(t);
            DDEVICE const float *g = grid_wall_at(wall,k);
            const float h = t-float(k)/float(p.mx);
            const float trig = g[3] != 0 ? g[3]*sin(g[4]*t+g[5]) : 0;
            return g[0]+h*(g[1]+h*g[2])+trig;
        }
        DCONST float *g = p.wall[id][wall];
        const float h = t-(vertical ? p.y[id / int(p.mx)] : p.x[id % int(p.mx)]);
        const float trig = g[3] != 0 ? g[3]*sin(g[4]*t+g[5]) : 0;
        return g[0]+h*(g[1]+h*g[2])+trig;
    }

    void volume(V2 y, int id, float weight) {
        base += weight*force(y,id);
        if (control()) surr -= weight*(material(id)*spline_laplacian_only(p,coeff,id,y));
    }

    void grid_volume(V2 y, int id, float weight, float scale, bool add_base) {
        if (add_base) base += weight*force(y,id);
        if (control() && scale > 0) {
            const float lap = Patch(p,coeff,0,y,true).evaluate<false,false,false,true>().laplacian;
            surr -= (scale*weight)*(material(id)*lap);
        }
    }

    static float roulette(float r, float full_radius, float minimum, DUInt movement, DTHREAD Draw &draw) {
        if (r >= full_radius) return 1.f;
        const float probability = maxf(minimum,r/full_radius);
        // The exit direction uses the upper 23 bits. The independent low
        // nine bits select a uniform bin. Refine just the threshold bin so
        // acceptance remains q even when 512*q is not an integer.
        const float remaining = 512.f*probability-float(movement & 511u);
        if (remaining <= 0.f) return 0.f;
        return remaining >= 1.f || draw.next() < remaining ? 1.f/probability : 0.f;
    }

    void neumann(V2 z, int id, int wall, float weight) {
        base += weight*boundary_value(z,id,wall);
        if (control()) surr += weight*(grid() ? material(id)*spline_gradient(z,wall) :
                                      spline_face_flux(p,coeff,id,z,wall));
    }

    static V2 inward(V2 v, int wall) {
        if (wall == 0) v.x = fabs(v.x);
        if (wall == 1) v.x = -fabs(v.x);
        if (wall == 2) v.y = fabs(v.y);
        if (wall == 3) v.y = -fabs(v.y);
        return v;
    }

    void flat(DTHREAD V2 &x, int id, int xwall, int ywall, float r,
              DTHREAD Rng &move, DTHREAD Draw &draw) {
        const float a = material(id);
        const DUInt movement = move.next_word();
        if (grid()) {
            const float weight = r*r/(4*a);
            if (constant_source()) base += weight*force(x,id);
            const float scale = control() ? roulette(r,.08f,.002f,movement,draw) : 0.f;
            if (scale > 0 || !constant_source()) {
                const Words sample = draw.packet();
                const V2 v = inward(inward(arc(4*Rng::uniform(sample.a)),xwall),ywall);
                grid_volume(x+v*(r*sqrt(line_radius(sample.b,sample.c))),id,weight,scale,!constant_source());
            }
        } else if (control() || !constant_source()) {
            const float scale = control() ? roulette(r,.08f,.002f,movement,draw) : 1.f;
            if (scale > 0) {
                const Words sample = draw.packet();
                const V2 v = inward(inward(arc(4*Rng::uniform(sample.a)),xwall),ywall);
                volume(x+v*(r*sqrt(line_radius(sample.b,sample.c))),id,scale*r*r/(4*a));
            }
        } else {
            base += r*r/(4*a)*force(x,id);
        }
        if (control() || !zero_walls()) {
            const float weight = r*(4*inv_2pi)/a;
            if (xwall >= 0) {
                const Words sample = draw.packet();
                const float sign = ywall >= 0 ? (ywall == 2 ? 1.f : -1.f)
                                             : (sample.a & 1u ? -1.f : 1.f);
                neumann({x.x,x.y+sign*r*line_radius(sample.b,sample.c)},id,xwall,weight);
            }
            if (ywall >= 0) {
                const Words sample = draw.packet();
                const float sign = xwall >= 0 ? (xwall == 0 ? 1.f : -1.f)
                                             : (sample.a & 1u ? -1.f : 1.f);
                neumann({x.x+sign*r*line_radius(sample.b,sample.c),x.y},id,ywall,weight);
            }
        }
        x = keep(id,x+inward(inward(arc(4*Rng::uniform(movement)),xwall),ywall)*r);
    }

    void interior(DTHREAD V2 &x, int id, float r, DTHREAD Rng &move, DTHREAD Draw &draw) {
        const float a = material(id);
        const bool clipped = !all_d() && minf(minf(x.x,1-x.x),minf(x.y,1-x.y)) < r;
        const DUInt movement = move.next_word();
        if (grid()) {
            const float weight = r*r/(4*a);
            const bool add_base = !constant_source() || clipped;
            if (!add_base) base += weight*force(x,id);
            const float scale = control() ? roulette(r,.08f,.002f,movement,draw) : 0.f;
            if (scale > 0 || add_base) {
                const Words sample = draw.packet();
                const V2 y = x+arc(4*Rng::uniform(sample.a))*(r*sqrt(line_radius(sample.b,sample.c)));
                if (!clipped || (y.x >= 0 && y.x <= 1 && y.y >= 0 && y.y <= 1))
                    grid_volume(y,id,weight,scale,add_base);
            }
        } else if (control() || !constant_source() || clipped) {
            const float scale = control() ? roulette(r,.08f,.002f,movement,draw) : 1.f;
            if (scale > 0) {
                const Words sample = draw.packet();
                const V2 v = arc(4*Rng::uniform(sample.a));
                const V2 y = x+v*(r*sqrt(line_radius(sample.b,sample.c)));
                if (!clipped || (y.x >= 0 && y.x <= 1 && y.y >= 0 && y.y <= 1))
                    volume(y,id,scale*r*r/(4*a));
            }
        } else {
            base += r*r/(4*a)*force(x,id);
        }

        const V2 v = arc(4*Rng::uniform(movement));
        float distance = r;
        int hit = -1;
        if (clipped) {
            for (int wall = 0; wall < 4; ++wall) {
                const float d = wall_dist(x,wall);
                if (is_dirichlet(wall) || d >= r) continue;
                if (control() || !zero_walls()) {
                    const float half_width = sqrt((r-d)*(r+d));
                    const float c = wall < 2 ? x.y : x.x;
                    const float lo = maxf(0,c-half_width), hi = minf(1,c+half_width);
                    const float t = lo+(hi-lo)*draw.next(), delta = t-c;
                    const float ratio = minf(1,sqrt(d*d+delta*delta)/r);
                    const V2 z = projected(wall < 2 ? V2{x.x,t} : V2{t,x.y},wall);
                    neumann(z,id,wall,(hi-lo)*(-inv_2pi*log(ratio))/a);
                }
                const float towards = inner(v,wall_normal(wall));
                if (towards > 0 && d < distance*towards) {
                    distance = d/towards;
                    hit = wall;
                }
            }
        }
        x = x+v*distance;
        if (hit >= 0) x = projected(x,hit);
        x = keep(id,x);
    }

    static int ray_wall(int q, int before) {
        const bool positive_normal = q == 0 || q == 3;
        return ((q & 1) ? 0 : 2)+int((before >= 0) == positive_normal);
    }

    bool active_ray(int q, int before, int after) const {
        if (before == after) return false;
        if (grid() && before >= 0 && after >= 0)
            return control() && material(before) != material(after);
        if (control()) return true;
        if (zero_walls() || (before >= 0 && after >= 0)) return false;
        const int id = before >= 0 ? before : after;
        const int wall = ray_wall(q,before);
        if (grid()) {
            DDEVICE const float *g = grid_wall_at(wall,wall < 2 ? id/int(p.mx) : id%int(p.mx));
            return g[0] != 0 || g[1] != 0 || g[2] != 0 || g[3] != 0;
        }
        DCONST float *g = p.wall[id][wall];
        return g[0] != 0 || g[1] != 0 || g[2] != 0 || g[3] != 0;
    }

    void material_ray(V2 center, float length, int q, int before, int after, float weight) {
        const V2 offsets[4] = {{length,0},{0,length},{-length,0},{0,-length}};
        const V2 z = center+offsets[q];
        const int wall = ray_wall(q,before);
        if (before >= 0 && after >= 0) {
            // An interior face stores the sum of its two outward fluxes.
            const float flux = grid() ? (material(before)-material(after))*spline_gradient(z,wall)
                                      : spline_face_flux(p,coeff,before,z,wall);
            surr += weight*flux;
        } else {
            neumann(z,before >= 0 ? before : after,wall,weight);
        }
    }

    void straight_interface(DTHREAD V2 &x, DTHREAD int &id, AxisStep sx, AxisStep sy,
                            float r, DTHREAD Rng &move, DTHREAD Draw &draw) {
        const bool vertical = sx.low != sx.high;
        const int first = sy.high*int(p.mx)+sx.low;
        const int second = vertical ? first+1 : first-int(p.mx);
        const float a_first = material(first), sum = a_first+material(second);
        const float start = vertical ? 1.f : 0.f;
        const bool exit_first = move.next()*sum < a_first;
        const DUInt movement = move.next_word();

        const float weight = r*r/(2*sum);
        const float volume_scale = grid() ? (control() ? roulette(r,.08f,.002f,movement,draw) : 0.f) : 1.f;
        DUInt sign_bits = 0;
        if (grid() && constant_source()) base += weight*force(x,first);
        if (!grid() || volume_scale > 0 || !constant_source()) {
            const Words sample = draw.packet();
            sign_bits = sample.d;
            const float angle = 4*Rng::uniform(sample.a);
            const V2 y = x+arc(start+angle)*(r*sqrt(line_radius(sample.b,sample.c)));
            const int block = angle < 2.f ? first : second;
            if (grid()) grid_volume(y,block,weight,volume_scale,!constant_source());
            else volume(y,block,weight);
        }

        const float scale = control() ? roulette(r,.025f,.03f,movement,draw) : 0.f;
        if (scale > 0) {
            const Words ray = draw.packet();
            const float sign = (grid() ? ray.c : sign_bits) & 1u ? -1.f : 1.f;
            const float offset = sign*r*line_radius(ray.a,ray.b);
            const V2 point = vertical ? V2{x.x,x.y+offset} : V2{x.x+offset,x.y};
            const float weight = (scale*r)*(4*inv_2pi)/sum;
            const int wall = vertical ? 1 : 2;
            surr += weight*(grid() ? (a_first-material(second))*spline_gradient(point,wall)
                                   : spline_face_flux(p,coeff,first,point,wall));
        }
        id = exit_first ? first : second;
        x = keep(id,x+arc(start+(exit_first ? 0.f : 2.f)+2*Rng::uniform(movement))*r);
    }

    void interface(DTHREAD V2 &x, DTHREAD int &id, AxisStep sx, AxisStep sy,
                   float r, DTHREAD Rng &move, DTHREAD Draw &draw) {
        if ((grid() || (control() && (features & DarcyContinuous))) && sx.wall < 0 && sy.wall < 0 &&
            ((sx.low != sx.high) != (sy.low != sy.high))) {
            straight_interface(x,id,sx,sy,r,move,draw);
            return;
        }
        const int mw = p.mx;
        // Quadrant sequence is CCW starting on +x. Negative block indices
        // identify the omitted quadrants outside an incident Neumann wall.
        const int blocks[4] = {
            sx.high < 0 || sy.high < 0 ? -1 : sy.high*mw+sx.high,
            sx.low < 0 || sy.high < 0 ? -1 : sy.high*mw+sx.low,
            sx.low < 0 || sy.low < 0 ? -1 : sy.low*mw+sx.low,
            sx.high < 0 || sy.low < 0 ? -1 : sy.low*mw+sx.high
        };
        float z = 0;
        for (int i = 0; i < 4; ++i)
            if (blocks[i] >= 0) z += .25f*material(blocks[i]);
        const float r2_over4z = r*r/(4*z);
        float cumulative = 0, averaged_trace = 0;
        float first = 0, quarters = 0;
        int chosen = id;
        const float selection = move.next()*z;
        const DUInt movement = move.next_word();
        for (int q = 0; q < 4; ++q) {
            const int k = blocks[q];
            if (k < 0 || k == blocks[(q+3)&3]) continue;
            const float span = k == blocks[(q+1)&3] ? 2.f : 1.f;
            const float alpha = span*.25f;
            if (cumulative <= selection) {
                chosen = k; first = float(q); quarters = span;
            }
            const float mass = alpha*material(k);
            cumulative += mass;
            if (control() && !(features & DarcyContinuous))
                averaged_trace += mass/z*spline_value_only(p,coeff,k,x);
            if ((!control() || grid()) && constant_source())
                base += alpha*r2_over4z*force(x,k);
        }
        const float volume_scale = grid() ? (control() ? roulette(r,.08f,.002f,movement,draw) : 0.f) : 1.f;
        if ((!grid() && control()) || !constant_source() || (grid() && volume_scale > 0)) {
            // A uniform angle on the active quadrants selects each sector
            // with probability alpha/alpha_total, independently of the exit.
            const int wall = sx.wall >= 0 ? sx.wall : sy.wall;
            const int start = wall == 0 ? 3 : wall == 1 ? 1 : wall == 3 ? 2 : 0;
            const float span = wall < 0 ? 4.f : 2.f;
            const Words sample = draw.packet();
            const float angle = span*Rng::uniform(sample.a);
            const int block = blocks[(start+int(angle))&3];
            const V2 y = x+arc(float(start)+angle)*(r*sqrt(line_radius(sample.b,sample.c)));
            const float weight = (.25f*span)*r2_over4z;
            if (grid()) grid_volume(y,block,weight,volume_scale,!constant_source());
            else volume(y,block,weight);
        }
        if (!grid() && control() && !(features & DarcyContinuous))
            surr += spline_value_only(p,coeff,id,x)-averaged_trace;
        if (control() || !zero_walls()) {
            const bool wall_incident = sx.wall >= 0 || sy.wall >= 0;
            // Wall flux has unit sampling weight. Only material jump rays
            // are thinned in grid mode.
            const float scale = control() && (!grid() || !wall_incident)
                ? roulette(r,.025f,.03f,movement,draw) : 1.f;
            if (scale > 0) {
                int active[4], count = 0;
                for (int q = 0; q < 4; ++q)
                    if (active_ray(q,blocks[(q+3)&3],blocks[q])) active[count++] = q;
                if (count > 0) {
                    const Words sample = draw.packet();
                    const int q = active[count == 1 ? 0 : int(float(count)*Rng::uniform(sample.a))];
                    const int before = blocks[(q+3)&3], after = blocks[q];
                    const float ray_scale = grid() && wall_incident && before >= 0 && after >= 0
                        ? roulette(r,.025f,.03f,movement,draw) : scale;
                    if (ray_scale > 0)
                        material_ray(x,r*line_radius(sample.b,sample.c),q,before,after,
                                     (ray_scale*float(count))*r*inv_2pi/z);
                }
            }
        }
        id = chosen;
        x = keep(id,x+arc(first+quarters*Rng::uniform(movement))*r);
    }

    static AxisStep quadrants(int cell, int line, int n, int wall) {
        if (wall >= 0) return wall & 1 ? AxisStep{n-1,-1,0,wall} : AxisStep{-1,0,0,wall};
        return line > 0 ? AxisStep{line-1,line,0,-1} : AxisStep{cell,cell,0,-1};
    }

    DUInt box_width(int id, int offset) const {
#ifdef __METAL_VERSION__
        return as_type<DUInt>(geometry[offset+id]);
#else
        DUInt value;
        std::memcpy(&value,geometry+offset+id,sizeof(value));
        return value;
#endif
    }

    float grid_clearance(V2 x, int ix, int iy, int id, float h, int k,
                         DTHREAD V2 &closest, DTHREAD bool &found) const {
        const int n = int(p.mx);
        if (k) {
            const int left = ix-k, right = ix+k+1, bottom = iy-k, top = iy+k+1;
            const float dl = left || is_dirichlet(0) ? x.x-left*h : 2.f;
            const float dr = right < n || is_dirichlet(1) ? right*h-x.x : 2.f;
            const float db = bottom || is_dirichlet(2) ? x.y-bottom*h : 2.f;
            const float dt = top < n || is_dirichlet(3) ? top*h-x.y : 2.f;
            return minf(minf(dl,dr),minf(db,dt));
        }
        const float a = material(id);
        float best = h*h;
        const float xl = ix*h, xr = (ix+1)*h, yl = iy*h, yr = (iy+1)*h;
        for (int j = -1; j <= 1; ++j) {
            if (iy+j < 0 || iy+j >= n) continue;
            const float y = j < 0 ? yl : j > 0 ? yr : x.y;
            const float dy = y-x.y;
            for (int i = -1; i <= 1; ++i) {
                if (ix+i < 0 || ix+i >= n || (i == 0 && j == 0) || material(id+j*n+i) == a) continue;
                const float bx = i < 0 ? xl : i > 0 ? xr : x.x;
                const float dx = bx-x.x, squared = dx*dx+dy*dy;
                if (squared < best) {
                    best = squared;
                    closest = {bx,y};
                    found = true;
                }
            }
        }
        return sqrt(best);
    }

    float flat_clearance(V2 x, int wall, int cell, float h, int offset) const {
        const float t = (wall < 2 ? x.y : x.x)*float(p.mx)-cell;
        DDEVICE const float *info = geometry+offset+1+3*(wall*int(p.mx)+cell);
        float squared = info[0];
        const int count = int(info[2]);
        if (count > 0) {
            DDEVICE const float *line = geometry+int(info[1]);
            int lo = 0, hi = count;
            while (hi-lo > 1) {
                const int mid = (hi+lo)/2;
                if (t >= line[3*mid]) lo = mid;
                else hi = mid;
            }
            const float along = t+line[3*lo+1];
            squared = minf(squared,along*along+line[3*lo+2]);
        }
        return sqrt(squared)*h;
    }

    DarcyWalk grid_run(DTHREAD DarcyGridState &state, DTHREAD Rng &move, DTHREAD Draw &draw, DUInt step_limit) {
        V2 x = {state.x,state.y};
        const int n = int(p.mx);
        const float h = 1.f/float(n);
        const DarcyGridLayout layout(n);
        const float initial = state.steps ? state.initial : control() ? spline_value(x,0) : 0.f;
        base = state.base;
        surr = state.surr;
        const float eps_i = p.eps_interface;
        for (DUInt step = state.steps+1; step <= step_limit; ++step) {
            bool moved = false;
            // A nearest-cell projection and an edge-endpoint projection can
            // each resolve once, with no walk budget spent on classification.
            for (int resolve = 0; resolve < 3; ++resolve) {
                float d = 2.f, outer = 2.f;
                int stop = 0, xwall = -1, ywall = -1;
                for (int wall = 0; wall < 4; ++wall) {
                    const float v = wall_dist(x,wall);
                    if (all_d() || is_dirichlet(wall)) {
                        if (v < d) { d = v; stop = wall; }
                        outer = minf(outer,v);
                    } else if (v <= p.eps) {
                        if (wall < 2) xwall = wall;
                        else ywall = wall;
                    } else {
                        outer = minf(outer,v);
                    }
                }
                if (d <= p.eps) {
                    x = projected(x,stop);
                    base += boundary_value(x,0,stop);
                    if (control()) surr += spline_value(x,0);
                    return {base,surr-initial,step,(finite(base) && finite(surr)) ? 0u : 2u};
                }
                if (xwall >= 0) x = projected(x,xwall);
                if (ywall >= 0) x = projected(x,ywall);
                const int ix = grid_cell(x.x), iy = grid_cell(x.y);
                int id = iy*n+ix;
                const int rx = int(x.x*float(n)+.5f), ry = int(x.y*float(n)+.5f);
                const int vx = rx > 0 && rx < n && fabs(x.x-rx*h) <= eps_i ? rx : -1;
                const int vy = ry > 0 && ry < n && fabs(x.y-ry*h) <= eps_i ? ry : -1;
                const bool jump_x = vx > 0 && material(iy*n+vx-1) != material(iy*n+vx);
                const bool jump_y = vy > 0 && material((vy-1)*n+ix) != material(vy*n+ix);
                bool corner = false;
                if (vx > 0 && vy > 0) {
                    const int lo = (vy-1)*n+vx-1, hi = vy*n+vx;
                    const float a = material(lo);
                    corner = material(lo+1) != a || material(hi-1) != a || material(hi) != a;
                }
                const bool junction = (xwall >= 0 && jump_y) || (ywall >= 0 && jump_x);
                if (corner || junction) {
                    const int gx = xwall >= 0 ? (xwall & 1)*n : vx;
                    const int gy = ywall >= 0 ? (ywall & 1)*n : vy;
                    x = {gx*h,gy*h};
                    const float r = .99f*minf(geometry[layout.vertices+gy*(n+1)+gx],outer);
                    if (!(r > 0)) break;
                    interface(x,id,quadrants(ix,vx,n,xwall),quadrants(iy,vy,n,ywall),r,move,draw);
                } else if (jump_x || jump_y) {
                    const int index = jump_x ? layout.vertical+4*(iy*(n-1)+vx-1)
                                             : layout.horizontal+4*((vy-1)*n+ix);
                    const Row4 edge = load4(geometry+index);
                    const float along = jump_x ? x.y : x.x;
                    const float lo = along-edge.x, hi = edge.y-along;
                    // A noncollinear segment that meets a terminal pixel
                    // gives zero segment clearance, but is still at least
                    // the distance to that endpoint from the current point.
                    const float clearance = edge.z == 0.f ? h : edge.z;
                    const float r = minf(minf(lo,hi),minf(clearance,outer));
                    if (jump_x) x.x = vx*h;
                    else x.y = vy*h;
                    if (r <= 2.f*eps_i) {
                        const float end = lo <= hi ? edge.x : edge.y;
                        if (jump_x) x.y = end;
                        else x.x = end;
                        continue;
                    }
                    straight_interface(x,id,quadrants(ix,vx,n,-1),quadrants(iy,vy,n,-1),.99f*r,move,draw);
                } else if (xwall >= 0 || ywall >= 0) {
                    const int wall = xwall >= 0 ? xwall : ywall;
                    const float clear = flat_clearance(x,wall,wall < 2 ? iy : ix,h,layout.clearance);
                    const float r = minf(outer,clear);
                    if (!(r > 0)) break;
                    flat(x,id,xwall,ywall,r,move,draw);
                } else {
                    V2 closest = x;
                    bool found = false;
                    const int k = int(box_width(id,layout.boxes));
                    const float clear = grid_clearance(x,ix,iy,id,h,k,closest,found);
                    if (found && clear <= eps_i) {
                        x = closest;
                        continue;
                    }
                    const float r = minf(d,clear);
                    if (!(r > 0)) break;
                    interior(x,id,r,move,draw);
                }
                moved = true;
                break;
            }
            if (!moved) return {base,surr-initial,step,2u};
        }
        state = {x.x,x.y,base,surr,initial,step_limit,move.block,move.lane,draw.block};
        return {base,surr-initial,step_limit,1u};
    }

    DarcyWalk run(V2 x, DTHREAD Rng &move, DTHREAD Draw &draw, DUInt step_limit) {
        if (grid()) {
            DarcyGridState state{x.x,x.y,0,0,0,0,0,4,0};
            return grid_run(state,move,draw,step_limit);
        }
        int ix = material_axis(p.x,p.mx,x.x), iy = material_axis(p.y,p.my,x.y);
        int id = iy*int(p.mx)+ix;
        const float initial = control() ? spline_value_only(p,coeff,id,x) : 0;
        for (DUInt step = 1; step <= step_limit; ++step) {
            float d = 2.f;
            int stop = 0;
            for (int wall = 0; wall < 4; ++wall) {
                const float v = wall_dist(x,wall);
                if ((all_d() || is_dirichlet(wall)) && v < d) { d = v; stop = wall; }
            }
            if (d <= p.eps) {
                x = projected(x,stop);
                base += boundary_value(x,id,stop);
                if (control()) surr += spline_value_only(p,coeff,id,x);
                return {base,surr-initial,step,(finite(base) && finite(surr)) ? 0u : 2u};
            }
            float xx = x.x, yy = x.y;
            const AxisStep ax = axis_step(xx,p.x,p.mx,ix,p.dirichlet_mask,0,p.eps,p.eps_interface,all_d());
            const AxisStep ay = axis_step(yy,p.y,p.my,iy,p.dirichlet_mask,2,p.eps,p.eps_interface,all_d());
            x = {xx,yy};
            float r = minf(ax.radius,ay.radius);
            if (!(r > 0)) return {base,surr-initial,step,2};
            const bool interface_x = ax.low >= 0 && ax.high >= 0 && ax.low != ax.high;
            const bool interface_y = ay.low >= 0 && ay.high >= 0 && ay.low != ay.high;
            if (interface_x || interface_y) {
                // Include all nonincident outer walls, also Neumann ones.
                if (!all_d()) {
                    r = minf(r,ax.wall < 0 ? minf(x.x,1-x.x) : 1.f);
                    r = minf(r,ay.wall < 0 ? minf(x.y,1-x.y) : 1.f);
                }
                interface(x,id,ax,ay,.99f*r,move,draw);
                ix = id % int(p.mx); iy = id / int(p.mx);
            } else if (ax.wall >= 0 || ay.wall >= 0) {
                if (ax.wall < 0) r = minf(r,minf(x.x,1-x.x));
                if (ay.wall < 0) r = minf(r,minf(x.y,1-x.y));
                flat(x,id,ax.wall,ay.wall,r,move,draw);
            } else {
                interior(x,id,r,move,draw);
            }
        }
        return {base,surr-initial,step_limit,1};
    }
};

static inline DarcyWalk indexed_walk(DCONST DarcyProblem &p, DDEVICE const DarcyPoint *points,
                                     DDEVICE const float *c, DDEVICE const float *geometry, DCONST DarcyBatch &b,
                                     DUInt query, DUInt walk, DUInt features, DUInt step_limit) {
    Rng move{walk,query,b.stream,b.seed_lo,b.seed_hi};
    Draw draw{walk,query,b.stream | 0x80000000u,b.seed_lo,b.seed_hi};
    const DarcyPoint point = points[query];
    Walker walker{p,c,geometry,features};
    return walker.run({point.x,point.y},move,draw,step_limit);
}

static inline DarcyWalk one_walk(DCONST DarcyProblem &p, DDEVICE const DarcyPoint *points,
                                 DDEVICE const float *c, DDEVICE const float *geometry, DCONST DarcyBatch &b,
                                 DUInt t, DUInt features) {
    const DUInt query = t/b.walks, walk = t-query*b.walks+b.first_walk;
    return indexed_walk(p,points,c,geometry,b,query,walk,features,p.max_steps);
}

static inline DarcyWalk resume_grid_walk(DCONST DarcyProblem &p, DDEVICE const float *c,
                                         DDEVICE const float *geometry, DCONST DarcyBatch &b,
                                         DUInt query, DUInt walk, DUInt features, DUInt limit,
                                         DTHREAD DarcyGridState &state) {
    Rng move{walk,query,b.stream,b.seed_lo,b.seed_hi,state.move_block,state.move_lane};
    if (move.lane < 4)
        move.word = philox({move.block-1,walk,query,b.stream,b.seed_lo,b.seed_hi});
    Draw draw{walk,query,b.stream | 0x80000000u,b.seed_lo,b.seed_hi,state.draw_block};
    Walker walker{p,c,geometry,features};
    return walker.grid_run(state,move,draw,limit);
}

#ifdef __METAL_VERSION__
constant uint darcy_features [[function_constant(0)]];

kernel void darcy_walk_kernel(constant DarcyProblem &problem [[buffer(0)]],
                              device const DarcyPoint *points [[buffer(1)]],
                              device const float *coeff [[buffer(2)]],
                              constant DarcyBatch &batch [[buffer(3)]],
                              device DarcyWalk *out [[buffer(4)]],
                              device const float *geometry [[buffer(7)]], uint tid [[thread_position_in_grid]]) {
    if (tid < batch.queries*batch.walks)
        out[tid] = one_walk(problem,points,coeff,geometry,batch,tid,darcy_features);
}

kernel void darcy_philox_kernel(device const DarcyPhilox *input [[buffer(0)]],
                                device Words *output [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    output[tid] = philox(input[tid]);
}

kernel void darcy_retry_kernel(constant DarcyProblem &p [[buffer(0)]],
                               device const DarcyPoint *points [[buffer(1)]],
                               device const float *coeff [[buffer(2)]],
                               constant DarcyBatch &batch [[buffer(3)]],
                               device DarcyWalk *out [[buffer(4)]],
                               device const DarcyRetry *retry [[buffer(5)]],
                               constant uint &limit [[buffer(6)]],
                               device const float *geometry [[buffer(7)]], uint tid [[thread_position_in_grid]]) {
    const DarcyRetry request = retry[tid];
    out[tid] = indexed_walk(p,points,coeff,geometry,batch,request.query,request.walk,darcy_features,limit);
}

kernel void darcy_grid_start(constant DarcyProblem &p [[buffer(0)]],
                            device const DarcyPoint *points [[buffer(1)]],
                            device const float *coeff [[buffer(2)]],
                            constant DarcyBatch &batch [[buffer(3)]],
                            device DarcyWalk *out [[buffer(4)]],
                            constant uint &limit [[buffer(6)]],
                            device const float *geometry [[buffer(7)]],
                            device DarcyGridState *states [[buffer(8)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= batch.queries*batch.walks) return;
    const uint query = tid/batch.walks, walk = tid-query*batch.walks+batch.first_walk;
    const DarcyPoint point = points[query];
    DarcyGridState state{point.x,point.y,0,0,0,0,0,4,0};
    const DarcyWalk result = resume_grid_walk(p,coeff,geometry,batch,query,walk,darcy_features,limit,state);
    out[tid] = result;
    if (result.status == 1u) states[tid] = state;
}

kernel void darcy_grid_resume(constant DarcyProblem &p [[buffer(0)]],
                             device const float *coeff [[buffer(2)]],
                             constant DarcyBatch &batch [[buffer(3)]],
                             device DarcyWalk *out [[buffer(4)]],
                             device const DarcyRetry *retry [[buffer(5)]],
                             constant uint &limit [[buffer(6)]],
                             device const float *geometry [[buffer(7)]],
                             device DarcyGridState *states [[buffer(8)]], uint tid [[thread_position_in_grid]]) {
    const DarcyRetry request = retry[tid];
    const uint index = request.query*batch.walks+request.walk-batch.first_walk;
    DarcyGridState state = states[index];
    const DarcyWalk result = resume_grid_walk(p,coeff,geometry,batch,request.query,request.walk,
                                              darcy_features,limit,state);
    out[tid] = result;
    if (result.status == 1u) states[index] = state;
}

kernel void darcy_spline_kernel(constant DarcyProblem &p [[buffer(0)]],
                                device const float *coeff [[buffer(1)]],
                                device const DarcySplineQuery *queries [[buffer(2)]],
                                device DarcySplineValue *output [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    const DarcySplineQuery q = queries[tid];
    output[tid] = Patch(p,coeff,int(q.iy*p.mx+q.ix),{q.x,q.y},(p.features & DarcyGrid) != 0)
        .evaluate<true,true,true,true>();
}
#endif

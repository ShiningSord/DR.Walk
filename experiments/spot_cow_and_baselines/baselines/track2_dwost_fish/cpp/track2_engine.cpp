// Track 2: Equal-Engine Multi-Threaded 2D WoSt / DWoSt (Yu '25) / DR.Walk Eq. (14) Solver
//
// Strictly shared 2D geometry, star-shaped radius, ray-segment intersection, Philox 4x32 RNG,
// and std::thread pool across ALL THREE methods:
//   1. DWoSt (Yu et al., SIGGRAPH 2025, Sec. 3.4 Eq. 7, Sec. 4.1-4.4 Alg. 1 & Eq. 16, App. D.3, Sec. 6.4)
//   2. DR.Walk w/o prior (Eq. 14 tangential weak form, pure WoSt, zero d_{nn} u, zero reflectance shrink)
//   3. DR.Walk + FVM prior (Eq. 14 + coarse 2D FVM C^2 cubic B-spline + exact cross-fitted beta CV, zero bias)
//
// Compile: clang++ -O3 -std=c++17 -shared -fPIC -pthread -Wall -Wextra -Werror track2_engine.cpp -o libtrack2_fish.dylib

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr double PI = 3.14159265358979323846;
constexpr double TWO_PI = 2.0 * PI;
constexpr double INV_TWO_PI = 1.0 / TWO_PI;

// ---------------------------------------------------------------------------
// 1. Stateless Philox 4x32-10 RNG
// ---------------------------------------------------------------------------

struct PhiloxRNG {
    uint32_t c0, c1, c2, c3;
    uint32_t k0, k1;
    uint32_t buf[4];
    int idx;

    PhiloxRNG(uint32_t walk_id, uint32_t query_id, uint32_t seed_lo, uint32_t seed_hi, uint32_t stream)
        : c0(walk_id), c1(query_id), c2(stream), c3(0), k0(seed_lo), k1(seed_hi), idx(4) {}

    static inline void philox_round(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d,
                                    uint32_t key0, uint32_t key1) {
        constexpr uint32_t M0 = 0xD2511F53u;
        constexpr uint32_t M1 = 0xCD9E8D57u;
        uint64_t p0 = uint64_t(M0) * uint64_t(a);
        uint64_t p1 = uint64_t(M1) * uint64_t(c);
        uint32_t hi0 = uint32_t(p0 >> 32), lo0 = uint32_t(p0);
        uint32_t hi1 = uint32_t(p1 >> 32), lo1 = uint32_t(p1);
        uint32_t na = hi1 ^ b ^ key0;
        uint32_t nb = lo1;
        uint32_t nc = hi0 ^ d ^ key1;
        uint32_t nd = lo0;
        a = na; b = nb; c = nc; d = nd;
    }

    inline void refill() {
        uint32_t a = c0, b = c1, c = c2, d = c3++;
        uint32_t rk0 = k0, rk1 = k1;
        constexpr uint32_t W0 = 0x9E3779B9u;
        constexpr uint32_t W1 = 0xBB67AE85u;
        for (int r = 0; r < 10; ++r) {
            philox_round(a, b, c, d, rk0, rk1);
            rk0 += W0;
            rk1 += W1;
        }
        buf[0] = a; buf[1] = b; buf[2] = c; buf[3] = d;
        idx = 0;
    }

    inline uint32_t next_u32() {
        if (idx >= 4) refill();
        return buf[idx++];
    }

    inline double uniform() {
        return (double(next_u32()) + 0.5) * (1.0 / 4294967296.0);
    }
};

// ---------------------------------------------------------------------------
// 2. Basic 2D Vector & Geometry Structures
// ---------------------------------------------------------------------------

struct Vec2 {
    double x, y;
    inline Vec2 operator+(const Vec2 &o) const { return {x + o.x, y + o.y}; }
    inline Vec2 operator-(const Vec2 &o) const { return {x - o.x, y - o.y}; }
    inline Vec2 operator*(double s) const { return {x * s, y * s}; }
    inline Vec2 operator-() const { return {-x, -y}; }
};

inline double dot(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
inline double cross(Vec2 a, Vec2 b) { return a.x * b.y - a.y * b.x; }
inline double norm2(Vec2 a) { return a.x * a.x + a.y * a.y; }
inline double norm(Vec2 a) { return std::sqrt(norm2(a)); }

struct Contour2D {
    int M;
    std::vector<Vec2> a, b, edge, mid, t, n_obj, n_omega;
    std::vector<double> len, inv_len2, cum_s;
    std::vector<bool> convex_vtx;
    double perimeter;
    Vec2 bound_ctr;
    double bound_rad;

    void init(const double *pts_xy, int n_seg) {
        M = n_seg;
        a.resize(M); b.resize(M); edge.resize(M); mid.resize(M);
        t.resize(M); n_obj.resize(M); n_omega.resize(M);
        len.resize(M); inv_len2.resize(M); cum_s.resize(M + 1);
        convex_vtx.resize(M);

        cum_s[0] = 0.0;
        double cx = 0.0, cy = 0.0;
        for (int i = 0; i < M; ++i) {
            int j = (i + 1) % M;
            a[i] = {pts_xy[2 * i], pts_xy[2 * i + 1]};
            b[i] = {pts_xy[2 * j], pts_xy[2 * j + 1]};
            cx += a[i].x; cy += a[i].y;
            edge[i] = b[i] - a[i];
            mid[i] = (a[i] + b[i]) * 0.5;
            double l2 = norm2(edge[i]);
            double l = std::sqrt(l2);
            len[i] = l;
            inv_len2[i] = 1.0 / std::max(l2, 1e-30);
            t[i] = edge[i] * (1.0 / std::max(l, 1e-15));
            n_obj[i] = {t[i].y, -t[i].x};
            n_omega[i] = {-t[i].y, t[i].x};
            cum_s[i + 1] = cum_s[i] + l;
        }
        bound_ctr = {cx / double(M), cy / double(M)};
        double br2 = 0.0;
        for (int i = 0; i < M; ++i) {
            double d2 = norm2(a[i] - bound_ctr);
            if (d2 > br2) br2 = d2;
        }
        bound_rad = std::sqrt(br2) + 1e-7;
        perimeter = cum_s[M];
        for (int i = 0; i < M; ++i) {
            int prev = (i + M - 1) % M;
            convex_vtx[i] = (cross(t[prev], t[i]) > 1e-14);
        }
    }

    inline void eval_arclen(double s, Vec2 &out_pt, int &out_seg) const {
        double sw = std::fmod(s, perimeter);
        if (sw < 0.0) sw += perimeter;
        auto it = std::upper_bound(cum_s.begin(), cum_s.end(), sw);
        int seg = int(it - cum_s.begin()) - 1;
        if (seg < 0) seg = 0;
        if (seg >= M) seg = M - 1;
        double frac = (sw - cum_s[seg]) / std::max(len[seg], 1e-15);
        frac = std::min(std::max(frac, 1e-5), 1.0 - 1e-5);
        out_pt = a[seg] + edge[seg] * frac;
        out_seg = seg;
    }

    inline bool contains(Vec2 p) const {
        bool inside = false;
        for (int i = 0; i < M; ++i) {
            double ay = a[i].y, by = b[i].y;
            if ((ay > p.y) != (by > p.y)) {
                double x_int = a[i].x + (p.y - ay) * (b[i].x - a[i].x) / (by - ay);
                if (p.x < x_int) inside = !inside;
            }
        }
        return inside;
    }

    inline double closest_dist(Vec2 x, int ignore_seg) const {
        double best2 = 1e30;
        for (int i = 0; i < M; ++i) {
            if (i == ignore_seg) continue;
            double u = std::min(std::max(dot(x - a[i], edge[i]) * inv_len2[i], 0.0), 1.0);
            Vec2 q = a[i] + edge[i] * u;
            double d2 = norm2(x - q);
            if (d2 < best2) best2 = d2;
        }
        return std::sqrt(best2);
    }

    inline double star_radius(Vec2 x, int on_seg, double r_cap) const {
        double r_dir = std::max(0.0, 1.0 - norm(x));
        double r = std::min(r_cap, r_dir);
        if (on_seg < 0 && norm(x - bound_ctr) - bound_rad >= r) return r;
        double r2 = r * r;
        int next_v = (on_seg >= 0) ? ((on_seg + 1) % M) : -1;

        for (int i = 0; i < M; ++i) {
            Vec2 dx = x - a[i];
            double d2 = norm2(dx);
            if (d2 >= r2) continue;
            if (on_seg >= 0 && (i == on_seg || i == next_v)) {
                if (convex_vtx[i]) {
                    r2 = d2;
                    r = std::sqrt(r2);
                }
                continue;
            }
            int prev = (i + M - 1) % M;
            double s1 = dot(dx, n_obj[prev]);
            double s2 = dot(dx, n_obj[i]);
            if (s1 * s2 <= 0.0) {
                r2 = d2;
                r = std::sqrt(r2);
            }
        }
        return r;
    }

    inline double dwost_radius(Vec2 x, Vec2 v, int on_seg, double r_cap, double rho_max, double min_r_ref) const {
        double r_star = star_radius(x, on_seg, r_cap);
        if (on_seg < 0 && norm(x - bound_ctr) - bound_rad >= r_star) return r_star;
        double r_ref = r_star;
        for (int i = 0; i < M; ++i) {
            if (i == on_seg) continue;
            double h = dot(x - a[i], n_obj[i]);
            if (h < -1e-12 || h >= r_ref) continue;
            double vn = dot(v, n_omega[i]);
            if (std::fabs(vn) <= 1e-12) continue;
            double s_a = dot(a[i] - x, t[i]);
            double s_b = dot(b[i] - x, t[i]);
            double s_min = std::min(s_a, s_b);
            double s_max = std::max(s_a, s_b);
            if (h <= 1e-12) {
                // Grazing coplanar segment: entire segment has unbounded reflectance -> exclude whole segment!
                double sc = std::min(std::max(0.0, s_min), s_max);
                double cand = std::hypot(std::max(h, 0.0), sc);
                if (cand < r_ref) r_ref = cand;
                continue;
            }
            double vt = dot(v, t[i]);
            double avn = std::fabs(vn);
            double avt = std::min(1.0, std::fabs(vt));
            // Cancellation-free safe interval [sL, sR] where |vt - (vn/h)*s| <= rho_max (for rho_max >= 1):
            // Uses (1 - |vt|) = vn^2 / (1 + |vt|) so sL < 0 < sR strictly without 1-ULP sign flip!
            double d_near = h * ((rho_max - 1.0) + (vn * vn) / (1.0 + avt)) / avn;
            double d_far  = h * (rho_max + avt) / avn;
            double sL, sR;
            if (vn * vt >= 0.0) {
                sL = -d_near;
                sR =  d_far;
            } else {
                sL = -d_far;
                sR =  d_near;
            }
            if (s_min < sL) {
                double hi = std::min(s_max, sL);
                double sc = std::min(std::max(0.0, s_min), hi);
                double cand = std::hypot(h, sc);
                if (cand < r_ref) r_ref = cand;
            }
            if (s_max > sR) {
                double lo = std::max(s_min, sR);
                double sc = std::min(std::max(0.0, lo), s_max);
                double cand = std::hypot(h, sc);
                if (cand < r_ref) r_ref = cand;
            }
        }
        return std::min(r_star, std::max(r_ref, min_r_ref));
    }

    inline int ray_hit(Vec2 x, Vec2 d, double r_max, int ignore_seg, double &out_t, Vec2 &out_pt) const {
        if (ignore_seg < 0 && norm(x - bound_ctr) - bound_rad >= r_max) return -1;
        double best_t = r_max;
        int best_seg = -1;
        for (int i = 0; i < M; ++i) {
            if (i == ignore_seg) continue;
            if (dot(d, n_omega[i]) <= 0.0) continue; // front-facing obstacle hits only (prevents wall tunneling)
            Vec2 e = edge[i];
            double denom = cross(d, e);
            if (std::fabs(denom) < 1e-15) continue;
            Vec2 q = a[i] - x;
            double inv_d = 1.0 / denom;
            double thit = cross(q, e) * inv_d;
            if (thit < 0.0 || thit >= best_t) continue;
            double u = cross(q, d) * inv_d;
            if (u >= -1e-9 && u <= 1.0 + 1e-9) {
                best_t = thit;
                best_seg = i;
            }
        }
        if (best_seg >= 0) {
            out_t = best_t;
            double u = std::min(std::max(dot(x + d * best_t - a[best_seg], edge[best_seg]) * inv_len2[best_seg], 1e-12), 1.0 - 1e-12);
            out_pt = a[best_seg] + edge[best_seg] * u;
        }
        return best_seg;
    }

    inline bool visible(Vec2 x, Vec2 y, int ignore_seg, int target_seg = -1) const {
        Vec2 diff = y - x;
        double dist = norm(diff);
        if (dist <= 1e-14) return true;
        Vec2 d = diff * (1.0 / dist);
        double max_t = dist * (1.0 - 1e-7);
        for (int i = 0; i < M; ++i) {
            if (i == ignore_seg || i == target_seg) continue;
            Vec2 e = edge[i];
            double denom = cross(d, e);
            if (std::fabs(denom) < 1e-15) continue;
            Vec2 q = a[i] - x;
            double inv_d = 1.0 / denom;
            double thit = cross(q, e) * inv_d;
            if (thit <= 1e-10 || thit >= max_t) continue;
            double u = cross(q, d) * inv_d;
            if (u >= -1e-7 && u <= 1.0 + 1e-7) return false;
        }
        return true;
    }

    inline double find_tangent_disk_radius(Vec2 s, Vec2 m, int ignore_seg) const {
        double s2 = norm2(s);
        double sm = dot(s, m);
        double r_hi;
        if (s2 >= 1.0 - 1e-10) {
            r_hi = 0.99;
        } else {
            double denom = 2.0 * (1.0 + sm);
            r_hi = (denom > 1e-12) ? ((1.0 - s2) / denom) : 0.99;
            r_hi = std::min(r_hi, 0.99);
        }
        if (r_hi <= 1e-7) return 0.0;
        double hit_t = 0.0;
        Vec2 hit_pt{};
        if (ray_hit(s, m, 2.0 * r_hi, ignore_seg, hit_t, hit_pt) >= 0) {
            r_hi = std::min(r_hi, 0.5 * hit_t);
        }
        double lo = 0.0, hi = r_hi;
        for (int it = 0; it < 22; ++it) {
            double mid_r = 0.5 * (lo + hi);
            Vec2 c = s + m * mid_r;
            if (contains(c)) {
                hi = mid_r;
                continue;
            }
            double dc = closest_dist(c, ignore_seg);
            if (dc >= mid_r * 0.9999) {
                lo = mid_r;
            } else {
                hi = mid_r;
            }
        }
        return 0.995 * lo;
    }
};

// ---------------------------------------------------------------------------
// 3. Exact 2D Disk Green's Function Analytic Segment Integral
// ---------------------------------------------------------------------------

inline double log_h2_s2_antideriv(double s, double h) {
    if (h <= 1e-14) {
        double as = std::fabs(s);
        if (as <= 1e-30) return 0.0;
        return 2.0 * s * (std::log(as) - 1.0);
    }
    return s * std::log(h * h + s * s) - 2.0 * s + 2.0 * h * std::atan(s / h);
}

inline bool integrate_green_segment(Vec2 x, double R, Vec2 p0, Vec2 u_dir, double seg_len,
                                    double &out_val, Vec2 &out_mid) {
    Vec2 q = p0 - x;
    double b = dot(q, u_dir);
    double c = norm2(q) - R * R;
    double disc = b * b - c;
    if (disc <= 0.0) return false;
    double sq = std::sqrt(disc);
    double t0 = std::max(0.0, -b - sq);
    double t1 = std::min(seg_len, -b + sq);
    if (t1 <= t0 + 1e-14) return false;

    double L = t1 - t0;
    Vec2 c0 = p0 + u_dir * t0;
    Vec2 c1 = p0 + u_dir * t1;
    out_mid = (c0 + c1) * 0.5;

    double s0 = b + t0;
    double s1 = b + t1;
    double h = std::fabs(cross(q, u_dir));
    double int_log;
    if (h <= 1e-14 && s0 < 0.0 && s1 > 0.0) {
        int_log = log_h2_s2_antideriv(s1, 0.0) - log_h2_s2_antideriv(s0, 0.0);
    } else {
        int_log = log_h2_s2_antideriv(s1, h) - log_h2_s2_antideriv(s0, h);
    }
    out_val = INV_TWO_PI * (L * std::log(R) - 0.5 * int_log);
    return (out_val > 0.0);
}

// ---------------------------------------------------------------------------
// 4. Exact 2D C^2 Cubic B-Spline & Free-Space Evaluators
// ---------------------------------------------------------------------------

struct Spline2DView {
    const double *coeffs;
    double x_min, y_min, inv_h;
    int N;

    inline bool valid() const { return coeffs != nullptr && N >= 4; }

    inline void eval(Vec2 p, double &val, Vec2 &grad, double &lap) const {
        double ux = (p.x - x_min) * inv_h;
        double uy = (p.y - y_min) * inv_h;
        int ix = int(std::floor(ux));
        int iy = int(std::floor(uy));
        if (ix < 1) ix = 1;
        if (ix > N - 3) ix = N - 3;
        if (iy < 1) iy = 1;
        if (iy > N - 3) iy = N - 3;
        double tx = ux - ix;
        double ty = uy - iy;

        double bx[4], dx[4], ddx[4], by[4], dy[4], ddy[4];
        auto basis = [](double t, double b[4], double d[4], double dd[4]) {
            double om = 1.0 - t;
            double t2 = t * t, t3 = t2 * t;
            b[0] = (om * om * om) * (1.0 / 6.0);
            b[1] = (3.0 * t3 - 6.0 * t2 + 4.0) * (1.0 / 6.0);
            b[2] = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * (1.0 / 6.0);
            b[3] = t3 * (1.0 / 6.0);
            d[0] = -0.5 * om * om;
            d[1] = 1.5 * t2 - 2.0 * t;
            d[2] = -1.5 * t2 + t + 0.5;
            d[3] = 0.5 * t2;
            dd[0] = om;
            dd[1] = 3.0 * t - 2.0;
            dd[2] = -3.0 * t + 1.0;
            dd[3] = t;
        };
        basis(tx, bx, dx, ddx);
        basis(ty, by, dy, ddy);

        double v = 0.0, gx = 0.0, gy = 0.0, lxx = 0.0, lyy = 0.0;
        for (int a = 0; a < 4; ++a) {
            const double *row = coeffs + (iy + a - 1) * N + (ix - 1);
            double rv = row[0] * bx[0] + row[1] * bx[1] + row[2] * bx[2] + row[3] * bx[3];
            double rgx = row[0] * dx[0] + row[1] * dx[1] + row[2] * dx[2] + row[3] * dx[3];
            double rxx = row[0] * ddx[0] + row[1] * ddx[1] + row[2] * ddx[2] + row[3] * ddx[3];
            v += by[a] * rv;
            gx += by[a] * rgx;
            gy += dy[a] * rv;
            lxx += by[a] * rxx;
            lyy += ddy[a] * rv;
        }
        val = v;
        grad = {gx * inv_h, gy * inv_h};
        lap = (lxx + lyy) * (inv_h * inv_h);
    }
};

inline void eval_free_space(Vec2 p, const Vec2 *probes, const double *weights, int n_probes,
                            double &val, Vec2 &grad) {
    double v = 0.0, gx = 0.0, gy = 0.0;
    for (int j = 0; j < n_probes; ++j) {
        double dx = p.x - probes[j].x;
        double dy = p.y - probes[j].y;
        double r2 = std::max(dx * dx + dy * dy, 1e-24);
        double w = weights[j];
        v += w * (-0.5 * INV_TWO_PI) * std::log(r2);
        double inv_r2 = (-INV_TWO_PI * w) / r2;
        gx += dx * inv_r2;
        gy += dy * inv_r2;
    }
    val = v;
    grad = {gx, gy};
}

// Coarse harmonic MFS prior view: tilde_w(p) = const + sum_k c_k * (1/2) ln|p - pole_k|^2 (Delta == 0 identically!)
struct Harmonic2DView {
    const double *poles_xy; // [2 * n_poles]
    const double *coeffs;   // [n_poles + 1]
    int n_poles;

    inline bool valid() const { return poles_xy != nullptr && coeffs != nullptr && n_poles > 0; }

    inline double eval_val(Vec2 p) const {
        double v = coeffs[n_poles];
        for (int k = 0; k < n_poles; ++k) {
            double dx = p.x - poles_xy[2 * k];
            double dy = p.y - poles_xy[2 * k + 1];
            double r2 = std::max(dx * dx + dy * dy, 1e-24);
            v += 0.5 * coeffs[k] * std::log(r2);
        }
        return v;
    }

    inline Vec2 eval_grad(Vec2 p) const {
        double gx = 0.0, gy = 0.0;
        for (int k = 0; k < n_poles; ++k) {
            double dx = p.x - poles_xy[2 * k];
            double dy = p.y - poles_xy[2 * k + 1];
            double inv_r2 = coeffs[k] / std::max(dx * dx + dy * dy, 1e-24);
            gx += dx * inv_r2;
            gy += dy * inv_r2;
        }
        return {gx, gy};
    }
};

// ---------------------------------------------------------------------------
// 5. Cross-Fitted Control Variate Accumulator (Strictly Zero Bias!)
// ---------------------------------------------------------------------------

struct SplitCVStats {
    double sy = 0.0, sc = 0.0, syy = 0.0, scc = 0.0, syc = 0.0;
    int n = 0;
    inline void add(double y, double c) {
        sy += y; sc += c; syy += y * y; scc += c * c; syc += y * c; ++n;
    }
    inline void merge(const SplitCVStats &o) {
        sy += o.sy; sc += o.sc; syy += o.syy; scc += o.scc; syc += o.syc; n += o.n;
    }
};

// Cross-fit beta_A from split A -> apply to split B, and beta_B from split B -> apply to split A!
// mu_c is the EXACT analytical expectation E[C] (e.g., tilde_u(x) or d_s tilde_u(x)).
inline double cross_fit_estimate(const SplitCVStats &A, const SplitCVStats &B, double mu_c,
                                 double beta_max, double *out_var_est = nullptr) {
    auto fit_beta = [beta_max](const SplitCVStats &S) -> double {
        if (S.n < 4) return 0.0;
        double inv_n = 1.0 / double(S.n);
        double my = S.sy * inv_n;
        double mc = S.sc * inv_n;
        double var_c = S.scc * inv_n - mc * mc;
        if (var_c <= 1e-24) return 0.0;
        double cov_yc = S.syc * inv_n - my * mc;
        return std::min(std::max(cov_yc / var_c, 0.0), beta_max);
    };
    double beta_for_B = fit_beta(A);
    double beta_for_A = fit_beta(B);
    double est_A = (A.n > 0) ? (A.sy / double(A.n) - beta_for_A * (A.sc / double(A.n) - mu_c)) : mu_c;
    double est_B = (B.n > 0) ? (B.sy / double(B.n) - beta_for_B * (B.sc / double(B.n) - mu_c)) : mu_c;
    double n_tot = double(A.n + B.n);
    double est = (A.n * est_A + B.n * est_B) / std::max(n_tot, 1.0);
    if (out_var_est != nullptr) {
        auto var_of = [](const SplitCVStats &S, double beta) -> double {
            if (S.n < 2) return 0.0;
            double inv_n = 1.0 / double(S.n);
            double my = S.sy * inv_n, mc = S.sc * inv_n;
            double vy = std::max(0.0, S.syy * inv_n - my * my);
            double vc = std::max(0.0, S.scc * inv_n - mc * mc);
            double cov = S.syc * inv_n - my * mc;
            return std::max(0.0, vy + beta * beta * vc - 2.0 * beta * cov);
        };
        double vA = var_of(A, beta_for_A);
        double vB = var_of(B, beta_for_B);
        *out_var_est = (A.n * vA + B.n * vB) / std::max(n_tot, 1.0);
    }
    return est;
}

// ---------------------------------------------------------------------------
// 6. Core 2D WoSt Primal & Adjoint Walks (Paired Y and Control Variate C!)
// ---------------------------------------------------------------------------

constexpr double EPS_DIR = 1e-4;
constexpr int MAX_STEPS = 16384;

struct YCResult {
    double y; // Raw WoSt estimator (E[y] = true u or true lambda)
    double c; // Exact WoSt control variate on SAME walk (E[c] = tilde_u or tilde_lambda_reg)
};

// Primal walk returning BOTH raw Y (E[Y] = u(start)) and exact CV C (E[C] = tilde_u(start)) on same path!
YCResult walk_primal_yc_2d(const Contour2D &con, Vec2 dir_vec, const Spline2DView &sp,
                           Vec2 start, int start_seg, PhiloxRNG &rng) {
    Vec2 x = start;
    int on_seg = start_seg;
    double y_acc = 0.0;
    double c_acc = 0.0;
    const bool has_sp = sp.valid();

    for (int step = 0; step < MAX_STEPS; ++step) {
        double r_norm = norm(x);
        if (on_seg < 0 && (1.0 - r_norm) <= EPS_DIR) {
            Vec2 s = (r_norm > 1e-12) ? (x * (1.0 / r_norm)) : Vec2{1.0, 0.0};
            y_acc += dot(dir_vec, s);
            if (has_sp) {
                double sv; Vec2 sg; double slap;
                sp.eval(s, sv, sg, slap);
                c_acc += sv;
            }
            return {y_acc, c_acc};
        }

        double R = con.star_radius(x, on_seg, 2.0);
        if (R < 1e-8) {
            if (on_seg >= 0) {
                x = con.mid[on_seg];
                R = con.star_radius(x, on_seg, 2.0);
            }
            if (R < 1e-8) R = 1e-6;
        }

        Vec2 d;
        if (on_seg >= 0) {
            double psi = PI * rng.uniform();
            d = con.t[on_seg] * std::cos(psi) + con.n_obj[on_seg] * std::sin(psi);
        } else {
            double th = TWO_PI * rng.uniform();
            d = {std::cos(th), std::sin(th)};
        }

        double u1 = has_sp ? rng.uniform() : 0.0;
        double u2 = has_sp ? rng.uniform() : 0.0;

        double hit_t = R;
        Vec2 hit_pt{};
        int hit_seg = con.ray_hit(x, d, R, on_seg, hit_t, hit_pt);
        double travel = (hit_seg >= 0) ? hit_t : R;

        if (has_sp) {
            double inv_alpha = (on_seg >= 0) ? 2.0 : 1.0;

            // Exact BIE for tilde_u: alpha * tilde_u = int P^B tilde_u + int G^B (d_{n_Omega} tilde_u) + int G^B (-Delta tilde_u)
            double rv = R * std::sqrt(u1 * u2);
            if (rv < travel) {
                Vec2 y_pt = x + d * rv;
                double sv; Vec2 sg; double slap;
                sp.eval(y_pt, sv, sg, slap);
                c_acc += -0.25 * R * R * slap;
            }

            for (int j = 0; j < con.M; ++j) {
                if (j != on_seg && dot(x - con.a[j], con.n_obj[j]) <= 1e-12) continue;
                double g_int = 0.0;
                Vec2 cmid{};
                if (!integrate_green_segment(x, R, con.a[j], con.t[j], con.len[j], g_int, cmid))
                    continue;
                if (j != on_seg && !con.visible(x, cmid, on_seg, j)) continue;
                double sv; Vec2 sg; double slap;
                sp.eval(cmid, sv, sg, slap);
                c_acc += inv_alpha * g_int * dot(sg, con.n_omega[j]);
            }
        }

        if (hit_seg >= 0) {
            x = hit_pt;
            on_seg = hit_seg;
        } else {
            x = x + d * R;
            on_seg = -1;
            double rn = norm(x);
            if (rn > 1.0 - 1e-9) x = x * ((1.0 - 1e-9) / rn);
        }
    }
    return {y_acc, c_acc};
}

// Raw adjoint walk (E[y] = lambda(start))
double walk_adjoint_raw_2d(const Contour2D &con, const Vec2 *probes, const double *e_weights, int n_probes,
                           Vec2 start, int start_seg, PhiloxRNG &rng) {
    Vec2 x = start;
    int on_seg = start_seg;
    double accum = 0.0;

    for (int step = 0; step < MAX_STEPS; ++step) {
        double r_norm = norm(x);
        if (on_seg < 0 && (1.0 - r_norm) <= EPS_DIR) {
            return accum;
        }

        double R = con.star_radius(x, on_seg, 2.0);
        if (R < 1e-8) {
            if (on_seg >= 0) {
                x = con.mid[on_seg];
                R = con.star_radius(x, on_seg, 2.0);
            }
            if (R < 1e-8) R = 1e-6;
        }

        double inv_alpha = (on_seg >= 0) ? 2.0 : 1.0;
        double R2 = R * R;
        for (int j = 0; j < n_probes; ++j) {
            Vec2 diff = probes[j] - x;
            double d2 = norm2(diff);
            if (d2 >= R2) continue;
            if (on_seg >= 0 && dot(diff, con.n_obj[on_seg]) <= 0.0) continue;
            if (!con.visible(x, probes[j], on_seg, -1)) continue;
            double dist = std::max(std::sqrt(d2), 1e-12);
            accum += inv_alpha * e_weights[j] * (INV_TWO_PI * std::log(R / dist));
        }

        Vec2 d;
        if (on_seg >= 0) {
            double psi = PI * rng.uniform();
            d = con.t[on_seg] * std::cos(psi) + con.n_obj[on_seg] * std::sin(psi);
        } else {
            double th = TWO_PI * rng.uniform();
            d = {std::cos(th), std::sin(th)};
        }

        double hit_t = R;
        Vec2 hit_pt{};
        int hit_seg = con.ray_hit(x, d, R, on_seg, hit_t, hit_pt);
        if (hit_seg >= 0) {
            x = hit_pt;
            on_seg = hit_seg;
        } else {
            x = x + d * R;
            on_seg = -1;
            double rn = norm(x);
            if (rn > 1.0 - 1e-9) x = x * ((1.0 - 1e-9) / rn);
        }
    }
    return accum;
}

// Regularized adjoint paired (Y, C) walk for lambda_reg = lambda - lambda_free!
// E[Y] = lambda_reg(start), E[C] = tilde_lambda_reg(start), on the EXACT SAME walk path!
// Notice lambda_reg is completely smooth (ZERO delta singularities!):
//   -Delta lambda_reg = 0 in Omega, lambda_reg = -lambda_free on dB_1, d_{n_Omega} lambda_reg = -d_{n_Omega} lambda_free on dD.
YCResult walk_adjoint_reg_yc_2d(const Contour2D &con, const Vec2 *probes, const double *e_weights, int n_probes,
                                const Spline2DView &sp_reg, Vec2 start, int start_seg, PhiloxRNG &rng) {
    Vec2 x = start;
    int on_seg = start_seg;
    double y_acc = 0.0;
    double c_acc = 0.0;
    const bool has_sp = sp_reg.valid();

    for (int step = 0; step < MAX_STEPS; ++step) {
        double r_norm = norm(x);
        if (on_seg < 0 && (1.0 - r_norm) <= EPS_DIR) {
            Vec2 s = (r_norm > 1e-12) ? (x * (1.0 / r_norm)) : Vec2{1.0, 0.0};
            double lf_v; Vec2 lf_g;
            eval_free_space(s, probes, e_weights, n_probes, lf_v, lf_g);
            y_acc += -lf_v;
            if (has_sp) {
                double sv; Vec2 sg; double slap;
                sp_reg.eval(s, sv, sg, slap);
                c_acc += sv;
            }
            return {y_acc, c_acc};
        }

        double R = con.star_radius(x, on_seg, 2.0);
        if (R < 1e-8) {
            if (on_seg >= 0) {
                x = con.mid[on_seg];
                R = con.star_radius(x, on_seg, 2.0);
            }
            if (R < 1e-8) R = 1e-6;
        }

        Vec2 d;
        if (on_seg >= 0) {
            double psi = PI * rng.uniform();
            d = con.t[on_seg] * std::cos(psi) + con.n_obj[on_seg] * std::sin(psi);
        } else {
            double th = TWO_PI * rng.uniform();
            d = {std::cos(th), std::sin(th)};
        }

        double u1 = has_sp ? rng.uniform() : 0.0;
        double u2 = has_sp ? rng.uniform() : 0.0;

        double hit_t = R;
        Vec2 hit_pt{};
        int hit_seg = con.ray_hit(x, d, R, on_seg, hit_t, hit_pt);
        double travel = (hit_seg >= 0) ? hit_t : R;
        double inv_alpha = (on_seg >= 0) ? 2.0 : 1.0;

        if (has_sp) {
            double rv = R * std::sqrt(u1 * u2);
            if (rv < travel) {
                Vec2 y_pt = x + d * rv;
                double sv; Vec2 sg; double slap;
                sp_reg.eval(y_pt, sv, sg, slap);
                c_acc += -0.25 * R * R * slap;
            }
        }

        for (int j = 0; j < con.M; ++j) {
            if (j != on_seg && dot(x - con.a[j], con.n_obj[j]) <= 1e-12) continue;
            double g_int = 0.0;
            Vec2 cmid{};
            if (!integrate_green_segment(x, R, con.a[j], con.t[j], con.len[j], g_int, cmid))
                continue;
            if (j != on_seg && !con.visible(x, cmid, on_seg, j)) continue;
            double lf_v; Vec2 lf_g;
            eval_free_space(cmid, probes, e_weights, n_probes, lf_v, lf_g);
            y_acc += inv_alpha * g_int * (-dot(lf_g, con.n_omega[j]));
            if (has_sp) {
                double sv; Vec2 sg; double slap;
                sp_reg.eval(cmid, sv, sg, slap);
                c_acc += inv_alpha * g_int * dot(sg, con.n_omega[j]);
            }
        }

        if (hit_seg >= 0) {
            x = hit_pt;
            on_seg = hit_seg;
        } else {
            x = x + d * R;
            on_seg = -1;
            double rn = norm(x);
            if (rn > 1.0 - 1e-9) x = x * ((1.0 - 1e-9) / rn);
        }
    }
    return {y_acc, c_acc};
}

// ---------------------------------------------------------------------------
// 7. Faithful 2D DWoSt (Yu et al., SIGGRAPH 2025) Pass 1 & Pass 2
// ---------------------------------------------------------------------------

struct TangentPair2D {
    Vec2 z_plus, z_minus;
    double weight;
};

inline TangentPair2D sample_tangent_disk_2d(Vec2 s, Vec2 m, double R, double phi_min, PhiloxRNG &rng) {
    double half_pmin = 0.5 * phi_min;
    double t_min = std::tan(half_pmin);
    double cot_min = 1.0 / t_min;
    double xi = rng.uniform();
    double phi = 2.0 * std::atan(t_min / std::max(1.0 - xi, 1e-12));
    if (phi < phi_min) phi = phi_min;
    if (phi > PI) phi = PI;
    double cp = std::cos(phi);
    double sp = std::sin(phi);
    Vec2 tang = {-m.y, m.x};
    Vec2 base = s + m * (R * (1.0 - cp));
    Vec2 off = tang * (R * sp);
    double w = cot_min / (2.0 * R * (PI - phi_min));
    return {base + off, base - off, w};
}

// Pure WoSt for harmonic perturbation w = u - (dir_vec . x):
//   -Delta w = 0 in Omega, w = 0 on dB_1(0), d_{n_Omega} w = -(dir_vec . n_Omega) on dD.
// Works from both interior points (start_seg = -1) and boundary points (start_seg >= 0)!
double walk_w_pert_2d(const Contour2D &con, Vec2 dir_vec, Vec2 start, int start_seg, PhiloxRNG &rng) {
    Vec2 x = start;
    int on_seg = start_seg;
    double accum = 0.0;
    for (int step = 0; step < MAX_STEPS; ++step) {
        double r_norm = norm(x);
        if (on_seg < 0 && (1.0 - r_norm) <= EPS_DIR) {
            return accum; // w = 0 identically on dB_1(0)!
        }
        double R = con.star_radius(x, on_seg, 2.0);
        if (R < 1e-8) {
            if (on_seg >= 0) {
                x = con.mid[on_seg];
                R = con.star_radius(x, on_seg, 2.0);
            }
            if (R < 1e-8) R = 1e-6;
        }
        double inv_alpha = (on_seg >= 0) ? 2.0 : 1.0;
        if (on_seg >= 0 || norm(x - con.bound_ctr) - con.bound_rad < R) {
            for (int j = 0; j < con.M; ++j) {
                double r_pad = R + 0.5 * con.len[j];
                if (std::fabs(con.mid[j].x - x.x) > r_pad || std::fabs(con.mid[j].y - x.y) > r_pad) continue;
                if (j != on_seg && dot(x - con.a[j], con.n_obj[j]) <= 1e-12) continue;
                double g_int = 0.0;
                Vec2 cmid{};
                if (!integrate_green_segment(x, R, con.a[j], con.t[j], con.len[j], g_int, cmid))
                    continue;
                if (j != on_seg && !con.visible(x, cmid, on_seg, j)) continue;
                double h_w = -dot(dir_vec, con.n_omega[j]);
                accum += inv_alpha * g_int * h_w;
            }
        }
        Vec2 d;
        if (on_seg >= 0) {
            double psi = PI * rng.uniform();
            d = con.t[on_seg] * std::cos(psi) + con.n_obj[on_seg] * std::sin(psi);
        } else {
            double th = TWO_PI * rng.uniform();
            d = {std::cos(th), std::sin(th)};
        }
        double hit_t = R;
        Vec2 hit_pt{};
        int hit_seg = con.ray_hit(x, d, R, on_seg, hit_t, hit_pt);
        if (hit_seg >= 0) {
            x = hit_pt;
            on_seg = hit_seg;
        } else {
            x = x + d * R;
            on_seg = -1;
            double rn = norm(x);
            if (rn > 1.0 - 1e-9) x = x * ((1.0 - 1e-9) / rn);
        }
    }
    return accum;
}

// Uniform-phi antithetic tangent-disk sampler (Yu et al. 2024 Alg. 2) — optimal for w=0 on dB_1 where Var(w)~phi^2!
inline TangentPair2D sample_tangent_disk_unif_2d(Vec2 s, Vec2 m, double R, double phi_min, PhiloxRNG &rng) {
    double phi = phi_min + (PI - phi_min) * rng.uniform();
    double cp = std::cos(phi);
    double sp = std::sin(phi);
    Vec2 tang = {-m.y, m.x};
    Vec2 base = s + m * (R * (1.0 - cp));
    Vec2 off = tang * (R * sp);
    // Exact cap-normalized weight for (w(z+) + w(z-) - 2 w(s)) under phi ~ U(phi_min, pi):
    // E[ (w+ + w- - 2ws) / (2 R (1 - cos phi)) ] = (1/(pi - phi_min)) int_{phi_min}^pi ... dphi
    double w = 1.0 / (2.0 * R * (1.0 - cp));
    return {base + off, base - off, w};
}

struct DwostBranch {
    Vec2 x, v;
    int on_seg;
    double thr;
    int step;
};

double walk_dwost_dir_deriv_2d(const Contour2D &con, Vec2 dir_vec, Vec2 start, Vec2 start_dir,
                               int start_seg, double rho_max, double eps_dwost,
                               double phi_min_dir, PhiloxRNG &rng) {
    double vn0 = norm(start_dir);
    if (vn0 <= 1e-15) return 0.0;
    constexpr int MAX_BR = 64;
    DwostBranch stk[MAX_BR];
    int sp = 0;
    int br_cnt = 1;
    stk[sp++] = {start, start_dir * (1.0 / vn0), start_seg, 1.0, 0};
    double total = 0.0;

    while (sp > 0) {
        DwostBranch br = stk[--sp];
        Vec2 x = br.x;
        Vec2 v = br.v;
        int on_seg = br.on_seg;
        double throughput = br.thr;

        for (int step = br.step; step < MAX_STEPS; ++step) {
            double r_norm = norm(x);
            if (on_seg < 0 && (1.0 - r_norm) <= EPS_DIR) {
                Vec2 s = (r_norm > 1e-12) ? (x * (1.0 / r_norm)) : Vec2{1.0, 0.0};
                Vec2 m = -s;
                double res = dot(v, dir_vec);
                double vm = dot(v, m);
                if (std::fabs(vm) > 1e-10) {
                    double r_tan = con.find_tangent_disk_radius(s, m, -1);
                    if (r_tan > 1e-6) {
                        TangentPair2D tp = sample_tangent_disk_unif_2d(s, m, r_tan, phi_min_dir, rng);
                        double wz1 = walk_w_pert_2d(con, dir_vec, tp.z_plus, -1, rng);
                        double wz2 = walk_w_pert_2d(con, dir_vec, tp.z_minus, -1, rng);
                        res += vm * tp.weight * (wz1 + wz2);
                    }
                }
                total += throughput * res;
                break;
            }

            // Exact Yu et al. (2025) Alg. 1 Lines 1-2:
            // R = min(r_star, max(r_ref, eps_dwost)) — never exceeds strict star-shaped radius r_star!
            double R = con.dwost_radius(x, v, on_seg, 2.0, rho_max, eps_dwost);
            if (R < 1e-13) R = 1e-13;

            Vec2 d;
            if (on_seg >= 0) {
                double psi = PI * rng.uniform();
                d = con.t[on_seg] * std::cos(psi) + con.n_obj[on_seg] * std::sin(psi);
            } else {
                double th = TWO_PI * rng.uniform();
                d = {std::cos(th), std::sin(th)};
            }

            double hit_t = R;
            Vec2 hit_pt{};
            int hit_seg = con.ray_hit(x, d, R, on_seg, hit_t, hit_pt);
            if (hit_seg >= 0) {
                Vec2 n_om = con.n_omega[hit_seg];
                double dn = dot(d, n_om);
                if (dn <= 1e-12) {
                    x = hit_pt + con.n_obj[hit_seg] * 1e-6;
                    on_seg = -1;
                    continue;
                }
                double vn = dot(v, n_om);
                Vec2 rho = v - d * (vn / dn);
                rho = rho - n_om * dot(rho, n_om);
                double rho_len = norm(rho);
                if (rho_len <= 1e-12) break;
                throughput *= rho_len;
                v = rho * (1.0 / rho_len);
                x = hit_pt;
                on_seg = hit_seg;
                // Exact unbiased Russian roulette (< 1) + splitting (>= 2) dual variance control!
                if (throughput < 1.0) {
                    if (rng.uniform() >= throughput) break;
                    throughput = 1.0;
                } else if (throughput >= 2.0 && br_cnt < MAX_BR && sp < MAX_BR - 1) {
                    int max_add = std::min(MAX_BR - br_cnt, (MAX_BR - 1) - sp);
                    int k = std::min(int(std::floor(throughput)), max_add + 1);
                    if (k >= 2) {
                        throughput /= double(k);
                        for (int c = 1; c < k; ++c) {
                            stk[sp++] = {x, v, on_seg, throughput, step + 1};
                            br_cnt++;
                        }
                    }
                }
                if (throughput > 1e5 || !std::isfinite(throughput)) break;
            } else {
                x = x + d * R;
                on_seg = -1;
                double rn = norm(x);
                if (rn > 1.0 - 1e-9) x = x * ((1.0 - 1e-9) / rn);
            }
        }
    }
    return total;
}

double sample_dwost_d2n_2d(const Contour2D &con, Vec2 dir_vec, int seg_idx, double r_tan,
                           double rho_max, double eps_dwost, double phi_min_d2n, double phi_min_dir, PhiloxRNG &rng) {
    if (r_tan <= 1e-6) return 0.0;
    Vec2 s = con.mid[seg_idx];
    Vec2 m = con.n_obj[seg_idx];
    TangentPair2D tp = sample_tangent_disk_2d(s, m, r_tan, phi_min_d2n, rng);
    double w1 = walk_dwost_dir_deriv_2d(con, dir_vec, tp.z_plus, m, -1, rho_max, eps_dwost, phi_min_dir, rng);
    double w2 = walk_dwost_dir_deriv_2d(con, dir_vec, tp.z_minus, m, -1, rho_max, eps_dwost, phi_min_dir, rng);
    return tp.weight * (w1 + w2);
}

void walk_dwost_pass2_2d(const Contour2D &con, const double *h_dot_pm, int n_dof,
                         Vec2 start, double scale_w, double *grad_accum, PhiloxRNG &rng) {
    Vec2 x = start;
    int on_seg = -1;

    for (int step = 0; step < MAX_STEPS; ++step) {
        double r_norm = norm(x);
        if (on_seg < 0 && (1.0 - r_norm) <= EPS_DIR) return;

        double R = con.star_radius(x, on_seg, 2.0);
        if (R < 1e-8) {
            if (on_seg >= 0) {
                x = con.mid[on_seg];
                R = con.star_radius(x, on_seg, 2.0);
            }
            if (R < 1e-8) R = 1e-6;
        }

        double inv_alpha = (on_seg >= 0) ? 2.0 : 1.0;
        double pref = scale_w * inv_alpha;

        if (on_seg >= 0 || norm(x - con.bound_ctr) - con.bound_rad < R) {
            for (int j = 0; j < con.M; ++j) {
                double r_pad = R + 0.5 * con.len[j];
                if (std::fabs(con.mid[j].x - x.x) > r_pad || std::fabs(con.mid[j].y - x.y) > r_pad) continue;
                if (j != on_seg && dot(x - con.a[j], con.n_obj[j]) <= 1e-12) continue;
                double g_int = 0.0;
                Vec2 cmid{};
                if (!integrate_green_segment(x, R, con.a[j], con.t[j], con.len[j], g_int, cmid))
                    continue;
                if (j != on_seg && !con.visible(x, cmid, on_seg, j)) continue;
                double w = pref * g_int;
                const double *hd = h_dot_pm + j * n_dof;
                for (int p = 0; p < n_dof; ++p) {
                    grad_accum[p] += w * hd[p];
                }
            }
        }

        Vec2 d;
        if (on_seg >= 0) {
            double psi = PI * rng.uniform();
            d = con.t[on_seg] * std::cos(psi) + con.n_obj[on_seg] * std::sin(psi);
        } else {
            double th = TWO_PI * rng.uniform();
            d = {std::cos(th), std::sin(th)};
        }

        double hit_t = R;
        Vec2 hit_pt{};
        int hit_seg = con.ray_hit(x, d, R, on_seg, hit_t, hit_pt);
        if (hit_seg >= 0) {
            x = hit_pt;
            on_seg = hit_seg;
        } else {
            x = x + d * R;
            on_seg = -1;
            double rn = norm(x);
            if (rn > 1.0 - 1e-9) x = x * ((1.0 - 1e-9) / rn);
        }
    }
}

// Primal walk with exact harmonic MFS prior (Delta tilde_u == 0 -> ZERO volume residual!)
// Evaluates exact grad tilde_u at clipped segment midpoint `cmid` so E[C] == tilde_u(x) with zero bias!
YCResult walk_primal_mfs_yc_2d(const Contour2D &con, Vec2 dir_vec, const Harmonic2DView &hp,
                               Vec2 start, int start_seg, PhiloxRNG &rng) {
    Vec2 x = start;
    int on_seg = start_seg;
    double y_acc = 0.0;
    double c_acc = 0.0;

    for (int step = 0; step < MAX_STEPS; ++step) {
        double r_norm = norm(x);
        if (on_seg < 0 && (1.0 - r_norm) <= EPS_DIR) {
            Vec2 s = (r_norm > 1e-12) ? (x * (1.0 / r_norm)) : Vec2{1.0, 0.0};
            y_acc += dot(dir_vec, s);
            c_acc += hp.eval_val(s);
            return {y_acc, c_acc};
        }

        double R = con.star_radius(x, on_seg, 2.0);
        if (R < 1e-8) {
            if (on_seg >= 0) {
                x = con.mid[on_seg];
                R = con.star_radius(x, on_seg, 2.0);
            }
            if (R < 1e-8) R = 1e-6;
        }

        double inv_alpha = (on_seg >= 0) ? 2.0 : 1.0;
        if (on_seg >= 0 || norm(x - con.bound_ctr) - con.bound_rad < R) {
            for (int j = 0; j < con.M; ++j) {
                double r_pad = R + 0.5 * con.len[j];
                if (std::fabs(con.mid[j].x - x.x) > r_pad || std::fabs(con.mid[j].y - x.y) > r_pad) continue;
                if (j != on_seg && dot(x - con.a[j], con.n_obj[j]) <= 1e-12) continue;
                double g_int = 0.0;
                Vec2 cmid{};
                if (!integrate_green_segment(x, R, con.a[j], con.t[j], con.len[j], g_int, cmid))
                    continue;
                if (j != on_seg && !con.visible(x, cmid, on_seg, j)) continue;
                Vec2 g_hp = hp.eval_grad(cmid);
                c_acc += inv_alpha * g_int * dot(g_hp, con.n_omega[j]);
            }
        }

        Vec2 d;
        if (on_seg >= 0) {
            double psi = PI * rng.uniform();
            d = con.t[on_seg] * std::cos(psi) + con.n_obj[on_seg] * std::sin(psi);
        } else {
            double th = TWO_PI * rng.uniform();
            d = {std::cos(th), std::sin(th)};
        }

        double hit_t = R;
        Vec2 hit_pt{};
        int hit_seg = con.ray_hit(x, d, R, on_seg, hit_t, hit_pt);
        if (hit_seg >= 0) {
            x = hit_pt;
            on_seg = hit_seg;
        } else {
            x = x + d * R;
            on_seg = -1;
            double rn = norm(x);
            if (rn > 1.0 - 1e-9) x = x * ((1.0 - 1e-9) / rn);
        }
    }
    return {y_acc, c_acc};
}

// Regularized adjoint walk with exact harmonic MFS prior (Delta == 0 -> ZERO volume residual!)
YCResult walk_adjoint_mfs_yc_2d(const Contour2D &con, const Vec2 *probes, const double *e_weights, int n_probes,
                                const Harmonic2DView &hp_reg, Vec2 start, int start_seg, PhiloxRNG &rng) {
    Vec2 x = start;
    int on_seg = start_seg;
    double y_acc = 0.0;
    double c_acc = 0.0;

    for (int step = 0; step < MAX_STEPS; ++step) {
        double r_norm = norm(x);
        if (on_seg < 0 && (1.0 - r_norm) <= EPS_DIR) {
            Vec2 s = (r_norm > 1e-12) ? (x * (1.0 / r_norm)) : Vec2{1.0, 0.0};
            double lf_v; Vec2 lf_g;
            eval_free_space(s, probes, e_weights, n_probes, lf_v, lf_g);
            y_acc += -lf_v;
            c_acc += hp_reg.eval_val(s);
            return {y_acc, c_acc};
        }

        double R = con.star_radius(x, on_seg, 2.0);
        if (R < 1e-8) {
            if (on_seg >= 0) {
                x = con.mid[on_seg];
                R = con.star_radius(x, on_seg, 2.0);
            }
            if (R < 1e-8) R = 1e-6;
        }

        double inv_alpha = (on_seg >= 0) ? 2.0 : 1.0;
        if (on_seg >= 0 || norm(x - con.bound_ctr) - con.bound_rad < R) {
            for (int j = 0; j < con.M; ++j) {
                double r_pad = R + 0.5 * con.len[j];
                if (std::fabs(con.mid[j].x - x.x) > r_pad || std::fabs(con.mid[j].y - x.y) > r_pad) continue;
                if (j != on_seg && dot(x - con.a[j], con.n_obj[j]) <= 1e-12) continue;
                double g_int = 0.0;
                Vec2 cmid{};
                if (!integrate_green_segment(x, R, con.a[j], con.t[j], con.len[j], g_int, cmid))
                    continue;
                if (j != on_seg && !con.visible(x, cmid, on_seg, j)) continue;
                double lf_v; Vec2 lf_g;
                eval_free_space(cmid, probes, e_weights, n_probes, lf_v, lf_g);
                Vec2 g_hp = hp_reg.eval_grad(cmid);
                y_acc += inv_alpha * g_int * (-dot(lf_g, con.n_omega[j]));
                c_acc += inv_alpha * g_int * dot(g_hp, con.n_omega[j]);
            }
        }

        Vec2 d;
        if (on_seg >= 0) {
            double psi = PI * rng.uniform();
            d = con.t[on_seg] * std::cos(psi) + con.n_obj[on_seg] * std::sin(psi);
        } else {
            double th = TWO_PI * rng.uniform();
            d = {std::cos(th), std::sin(th)};
        }

        double hit_t = R;
        Vec2 hit_pt{};
        int hit_seg = con.ray_hit(x, d, R, on_seg, hit_t, hit_pt);
        if (hit_seg >= 0) {
            x = hit_pt;
            on_seg = hit_seg;
        } else {
            x = x + d * R;
            on_seg = -1;
            double rn = norm(x);
            if (rn > 1.0 - 1e-9) x = x * ((1.0 - 1e-9) / rn);
        }
    }
    return {y_acc, c_acc};
}

template <typename Fn>
void parallel_for(int n_items, int n_threads, Fn &&fn) {
    int nt = std::max(1, std::min(n_threads, n_items));
    if (nt <= 1) {
        for (int i = 0; i < n_items; ++i) fn(i, 0);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        workers.emplace_back([t, nt, n_items, &fn]() {
            for (int i = t; i < n_items; i += nt) fn(i, t);
        });
    }
    for (auto &w : workers) w.join();
}

} // namespace

// ---------------------------------------------------------------------------
// 8. C API Exports (ctypes)
// ---------------------------------------------------------------------------

extern "C" {

// Stream 0: Estimate u(probes[j]) via WoSt (raw if sp_coeffs == nullptr, else exact cross-fitted CV!)
void t2_eval_primal_probes(
    const double *pts_xy, int n_seg,
    const double *probes_xy, int n_probes,
    double dir_x, double dir_y,
    const double *sp_coeffs, int sp_n, double sp_xmin, double sp_ymin, double sp_invh,
    int n_walks_per_probe,
    uint32_t seed_lo, uint32_t seed_hi, uint32_t stream,
    int n_threads,
    double *out_u_mean,
    double *out_u_var
) {
    Contour2D con;
    con.init(pts_xy, n_seg);
    Vec2 dir_vec{dir_x, dir_y};
    Spline2DView sp{sp_coeffs, sp_xmin, sp_ymin, sp_invh, sp_n};
    const bool has_sp = sp.valid();

    int nt = std::max(1, n_threads);
    std::vector<SplitCVStats> stA(nt * n_probes);
    std::vector<SplitCVStats> stB(nt * n_probes);

    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        workers.emplace_back([&, t]() {
            for (int j = 0; j < n_probes; ++j) {
                Vec2 pj{probes_xy[2 * j], probes_xy[2 * j + 1]};
                SplitCVStats locA, locB;
                for (int w = t; w < n_walks_per_probe; w += nt) {
                    PhiloxRNG rng(uint32_t(w), uint32_t(j), seed_lo, seed_hi, stream);
                    YCResult r;
                    if (has_sp) {
                        r = walk_primal_yc_2d(con, dir_vec, sp, pj, -1, rng);
                    } else {
                        // Shared exact harmonic decomposition u = a.x + w (zero prior!)
                        r = {dot(dir_vec, pj) + walk_w_pert_2d(con, dir_vec, pj, -1, rng), 0.0};
                    }
                    if ((w & 1) == 0) locA.add(r.y, r.c);
                    else locB.add(r.y, r.c);
                }
                stA[t * n_probes + j] = locA;
                stB[t * n_probes + j] = locB;
            }
        });
    }
    for (auto &w : workers) w.join();

    for (int j = 0; j < n_probes; ++j) {
        SplitCVStats totA, totB;
        for (int t = 0; t < nt; ++t) {
            totA.merge(stA[t * n_probes + j]);
            totB.merge(stB[t * n_probes + j]);
        }
        if (has_sp) {
            double sv; Vec2 sg; double slap;
            sp.eval({probes_xy[2 * j], probes_xy[2 * j + 1]}, sv, sg, slap);
            double v_est = 0.0;
            out_u_mean[j] = cross_fit_estimate(totA, totB, sv, 1.25, &v_est);
            if (out_u_var != nullptr) out_u_var[j] = v_est;
        } else {
            double sy = totA.sy + totB.sy;
            double syy = totA.syy + totB.syy;
            double n = double(totA.n + totB.n);
            double mean = sy / n;
            out_u_mean[j] = mean;
            if (out_u_var != nullptr) out_u_var[j] = std::max(0.0, syy / n - mean * mean);
        }
    }
}

// DR.Walk Eq. (14) w/o prior
void t2_drwalk_no_prior_grad(
    const double *pts_xy, int n_seg,
    const double *V_obj_pm, int n_dof,
    const double *probes_xy, const double *e_weights, int n_probes,
    double dir_x, double dir_y,
    double delta_s,
    int n_walks_u,
    int n_walks_lam,
    uint32_t seed_lo, uint32_t seed_hi,
    int n_threads,
    double *out_grad,
    double *out_dsu,
    double *out_dslam
) {
    Contour2D con;
    con.init(pts_xy, n_seg);
    Vec2 dir_vec{dir_x, dir_y};

    std::vector<Vec2> probes(n_probes);
    for (int j = 0; j < n_probes; ++j) probes[j] = {probes_xy[2 * j], probes_xy[2 * j + 1]};

    std::vector<double> dsu(n_seg, 0.0);
    std::vector<double> dslam(n_seg, 0.0);
    double inv_2ds = 1.0 / (2.0 * delta_s);

    parallel_for(n_seg, n_threads, [&](int seg, int /*tid*/) {
        double s_mid = 0.5 * (con.cum_s[seg] + con.cum_s[seg + 1]);
        Vec2 xp, xm;
        int seg_p, seg_m;
        con.eval_arclen(s_mid + delta_s, xp, seg_p);
        con.eval_arclen(s_mid - delta_s, xm, seg_m);

        // Use exact harmonic decomposition u = a.x + w (shared across ALL methods!)
        double dsu_lin = dot(dir_vec, xp - xm) * inv_2ds;
        double sum_du = 0.0;
        for (int w = 0; w < n_walks_u; ++w) {
            PhiloxRNG rng_p(uint32_t(w), uint32_t(seg), seed_lo, seed_hi, 200u);
            PhiloxRNG rng_m(uint32_t(w), uint32_t(seg), seed_lo, seed_hi, 200u);
            double wp = walk_w_pert_2d(con, dir_vec, xp, seg_p, rng_p);
            double wm = walk_w_pert_2d(con, dir_vec, xm, seg_m, rng_m);
            sum_du += (wp - wm) * inv_2ds;
        }
        dsu[seg] = dsu_lin + sum_du / double(n_walks_u);

        double sum_dl = 0.0;
        for (int w = 0; w < n_walks_lam; ++w) {
            PhiloxRNG rng_p(uint32_t(w), uint32_t(seg), seed_lo, seed_hi, 100u);
            PhiloxRNG rng_m(uint32_t(w), uint32_t(seg), seed_lo, seed_hi, 100u);
            double lp = walk_adjoint_raw_2d(con, probes.data(), e_weights, n_probes, xp, seg_p, rng_p);
            double lm = walk_adjoint_raw_2d(con, probes.data(), e_weights, n_probes, xm, seg_m, rng_m);
            sum_dl += (lp - lm) * inv_2ds;
        }
        dslam[seg] = sum_dl / double(n_walks_lam);
    });

    for (int p = 0; p < n_dof; ++p) out_grad[p] = 0.0;
    for (int seg = 0; seg < n_seg; ++seg) {
        double prod_ds = dsu[seg] * dslam[seg] * con.len[seg];
        for (int p = 0; p < n_dof; ++p) {
            out_grad[p] += prod_ds * V_obj_pm[p * n_seg + seg];
        }
        if (out_dsu != nullptr) out_dsu[seg] = dsu[seg];
        if (out_dslam != nullptr) out_dslam[seg] = dslam[seg];
    }
}

// DR.Walk Eq. (14) + FVM Prior with EXACT Cross-Fitted Control Variate (Zero Bias, Guaranteed <= Raw Var!)
void t2_drwalk_prior_grad(
    const double *pts_xy, int n_seg,
    const double *V_obj_pm, int n_dof,
    const double *probes_xy, const double *e_weights, int n_probes,
    double dir_x, double dir_y,
    const double *sp_u_coeffs, int sp_n, double sp_xmin, double sp_ymin, double sp_invh,
    const double *sp_l_coeffs,
    double delta_s,
    int n_walks_u,
    int n_walks_lam,
    uint32_t seed_lo, uint32_t seed_hi,
    int n_threads,
    double *out_grad,
    double *out_dsu,
    double *out_dslam
) {
    Contour2D con;
    con.init(pts_xy, n_seg);
    Vec2 dir_vec{dir_x, dir_y};
    Spline2DView sp_u{sp_u_coeffs, sp_xmin, sp_ymin, sp_invh, sp_n};
    Spline2DView sp_l{sp_l_coeffs, sp_xmin, sp_ymin, sp_invh, sp_n};

    std::vector<Vec2> probes(n_probes);
    for (int j = 0; j < n_probes; ++j) probes[j] = {probes_xy[2 * j], probes_xy[2 * j + 1]};

    std::vector<double> dsu(n_seg, 0.0);
    std::vector<double> dslam(n_seg, 0.0);
    double inv_2ds = 1.0 / (2.0 * delta_s);

    parallel_for(n_seg, n_threads, [&](int seg, int /*tid*/) {
        double s_mid = 0.5 * (con.cum_s[seg] + con.cum_s[seg + 1]);
        Vec2 xp, xm;
        int seg_p, seg_m;
        con.eval_arclen(s_mid + delta_s, xp, seg_p);
        con.eval_arclen(s_mid - delta_s, xm, seg_m);

        double sup, sum_, slp, slm, lap_tmp;
        Vec2 g_tmp;
        sp_u.eval(xp, sup, g_tmp, lap_tmp);
        sp_u.eval(xm, sum_, g_tmp, lap_tmp);
        double mu_du = (sup - sum_) * inv_2ds;

        double lfp, lfm;
        eval_free_space(xp, probes.data(), e_weights, n_probes, lfp, g_tmp);
        eval_free_space(xm, probes.data(), e_weights, n_probes, lfm, g_tmp);
        double dsl_free = (lfp - lfm) * inv_2ds;

        sp_l.eval(xp, slp, g_tmp, lap_tmp);
        sp_l.eval(xm, slm, g_tmp, lap_tmp);
        double mu_dl_reg = (slp - slm) * inv_2ds;

        // Stream 2: Paired (Y, C) primal tangential stencil with exact cross-fitted beta!
        SplitCVStats uA, uB;
        for (int w = 0; w < n_walks_u; ++w) {
            PhiloxRNG rng_p(uint32_t(w), uint32_t(seg), seed_lo, seed_hi, 200u);
            PhiloxRNG rng_m(uint32_t(w), uint32_t(seg), seed_lo, seed_hi, 200u);
            YCResult rp = walk_primal_yc_2d(con, dir_vec, sp_u, xp, seg_p, rng_p);
            YCResult rm = walk_primal_yc_2d(con, dir_vec, sp_u, xm, seg_m, rng_m);
            double dy = (rp.y - rm.y) * inv_2ds;
            double dc = (rp.c - rm.c) * inv_2ds;
            if ((w & 1) == 0) uA.add(dy, dc);
            else uB.add(dy, dc);
        }
        dsu[seg] = cross_fit_estimate(uA, uB, mu_du, 1.25);

        // Stream 1: Paired (Y, C) regularized adjoint tangential stencil with exact cross-fitted beta!
        SplitCVStats lA, lB;
        for (int w = 0; w < n_walks_lam; ++w) {
            PhiloxRNG rng_p(uint32_t(w), uint32_t(seg), seed_lo, seed_hi, 100u);
            PhiloxRNG rng_m(uint32_t(w), uint32_t(seg), seed_lo, seed_hi, 100u);
            YCResult rp = walk_adjoint_reg_yc_2d(con, probes.data(), e_weights, n_probes, sp_l, xp, seg_p, rng_p);
            YCResult rm = walk_adjoint_reg_yc_2d(con, probes.data(), e_weights, n_probes, sp_l, xm, seg_m, rng_m);
            double dy = (rp.y - rm.y) * inv_2ds;
            double dc = (rp.c - rm.c) * inv_2ds;
            if ((w & 1) == 0) lA.add(dy, dc);
            else lB.add(dy, dc);
        }
        dslam[seg] = dsl_free + cross_fit_estimate(lA, lB, mu_dl_reg, 1.25);
    });

    for (int p = 0; p < n_dof; ++p) out_grad[p] = 0.0;
    for (int seg = 0; seg < n_seg; ++seg) {
        double prod_ds = dsu[seg] * dslam[seg] * con.len[seg];
        for (int p = 0; p < n_dof; ++p) {
            out_grad[p] += prod_ds * V_obj_pm[p * n_seg + seg];
        }
        if (out_dsu != nullptr) out_dsu[seg] = dsu[seg];
        if (out_dslam != nullptr) out_dslam[seg] = dslam[seg];
    }
}

// Faithful 2D Two-Pass DWoSt (Yu et al., SIGGRAPH 2025)
void t2_dwost_grad(
    const double *pts_xy, int n_seg,
    const double *V_obj_pm,
    const double *dV_ds_pm,
    int n_dof,
    const double *probes_xy, const double *e_weights, int n_probes,
    double dir_x, double dir_y,
    double rho_max,
    double eps_dwost,
    double phi_min_d2n,
    double phi_min_dir,
    int n_walks_grad,
    int n_walks_d2n,
    int n_walks_pass2,
    uint32_t seed_lo, uint32_t seed_hi,
    int n_threads,
    double *out_grad,
    double *out_dsu,
    double *out_d2n
) {
    Contour2D con;
    con.init(pts_xy, n_seg);
    Vec2 dir_vec{dir_x, dir_y};

    std::vector<double> dsu(n_seg, 0.0);
    std::vector<double> d2n(n_seg, 0.0);

    parallel_for(n_seg, n_threads, [&](int seg, int /*tid*/) {
        Vec2 s = con.mid[seg];
        Vec2 tang = con.t[seg];
        Vec2 m = con.n_obj[seg];

        double sum_g = 0.0;
        for (int w = 0; w < n_walks_grad; ++w) {
            PhiloxRNG rng(uint32_t(w), uint32_t(seg), seed_lo, seed_hi, 300u);
            sum_g += walk_dwost_dir_deriv_2d(con, dir_vec, s, tang, seg, rho_max, eps_dwost, phi_min_dir, rng);
        }
        dsu[seg] = sum_g / double(n_walks_grad);

        double r_tan = con.find_tangent_disk_radius(s, m, seg);
        double sum_d2 = 0.0;
        for (int w = 0; w < n_walks_d2n; ++w) {
            PhiloxRNG rng(uint32_t(w), uint32_t(seg), seed_lo, seed_hi, 400u);
            sum_d2 += sample_dwost_d2n_2d(con, dir_vec, seg, r_tan, rho_max, eps_dwost, phi_min_d2n, phi_min_dir, rng);
        }
        d2n[seg] = sum_d2 / double(n_walks_d2n);
    });

    std::vector<double> h_dot(n_seg * n_dof, 0.0);
    for (int seg = 0; seg < n_seg; ++seg) {
        double g_t = dsu[seg];
        double g_nn = d2n[seg];
        for (int p = 0; p < n_dof; ++p) {
            h_dot[seg * n_dof + p] = g_nn * V_obj_pm[p * n_seg + seg] - g_t * dV_ds_pm[p * n_seg + seg];
        }
        if (out_dsu != nullptr) out_dsu[seg] = g_t;
        if (out_d2n != nullptr) out_d2n[seg] = g_nn;
    }

    int nt = std::max(1, n_threads);
    std::vector<double> thread_grads(nt * n_dof, 0.0);
    double inv_nw2 = 1.0 / double(n_walks_pass2);

    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        workers.emplace_back([&, t]() {
            double *g_loc = thread_grads.data() + t * n_dof;
            for (int j = 0; j < n_probes; ++j) {
                double ew = e_weights[j] * inv_nw2;
                if (std::fabs(ew) < 1e-30) continue;
                Vec2 pj{probes_xy[2 * j], probes_xy[2 * j + 1]};
                for (int w = t; w < n_walks_pass2; w += nt) {
                    PhiloxRNG rng(uint32_t(w), uint32_t(j), seed_lo, seed_hi, 500u);
                    walk_dwost_pass2_2d(con, h_dot.data(), n_dof, pj, ew, g_loc, rng);
                }
            }
        });
    }
    for (auto &w : workers) w.join();

    for (int p = 0; p < n_dof; ++p) {
        double tot = 0.0;
        for (int t = 0; t < nt; ++t) tot += thread_grads[t * n_dof + p];
        out_grad[p] = tot;
    }
}

// Stream 0 with Coarse Harmonic MFS Prior (exact cross-fitted beta CV, zero volume residual!)
void t2_eval_primal_probes_mfs(
    const double *pts_xy, int n_seg,
    const double *probes_xy, int n_probes,
    double dir_x, double dir_y,
    const double *poles_xy, const double *hp_coeffs, int n_poles,
    int n_walks_per_probe,
    uint32_t seed_lo, uint32_t seed_hi, uint32_t stream,
    int n_threads,
    double *out_u_mean,
    double *out_u_var
) {
    Contour2D con;
    con.init(pts_xy, n_seg);
    Vec2 dir_vec{dir_x, dir_y};
    Harmonic2DView hp{poles_xy, hp_coeffs, n_poles};

    int nt = std::max(1, n_threads);
    std::vector<SplitCVStats> stA(nt * n_probes);
    std::vector<SplitCVStats> stB(nt * n_probes);

    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        workers.emplace_back([&, t]() {
            for (int j = 0; j < n_probes; ++j) {
                Vec2 pj{probes_xy[2 * j], probes_xy[2 * j + 1]};
                SplitCVStats locA, locB;
                for (int w = t; w < n_walks_per_probe; w += nt) {
                    PhiloxRNG rng(uint32_t(w), uint32_t(j), seed_lo, seed_hi, stream);
                    YCResult r = walk_primal_mfs_yc_2d(con, dir_vec, hp, pj, -1, rng);
                    if ((w & 1) == 0) locA.add(r.y, r.c);
                    else locB.add(r.y, r.c);
                }
                stA[t * n_probes + j] = locA;
                stB[t * n_probes + j] = locB;
            }
        });
    }
    for (auto &w : workers) w.join();

    for (int j = 0; j < n_probes; ++j) {
        SplitCVStats totA, totB;
        for (int t = 0; t < nt; ++t) {
            totA.merge(stA[t * n_probes + j]);
            totB.merge(stB[t * n_probes + j]);
        }
        double mu_c = hp.eval_val({probes_xy[2 * j], probes_xy[2 * j + 1]});
        double v_est = 0.0;
        out_u_mean[j] = cross_fit_estimate(totA, totB, mu_c, 1.25, &v_est);
        if (out_u_var != nullptr) out_u_var[j] = v_est;
    }
}

// DR.Walk Eq. (14) + Coarse Harmonic MFS Prior (exact cross-fitted beta CV, zero bias!)
void t2_drwalk_mfs_prior_grad(
    const double *pts_xy, int n_seg,
    const double *V_obj_pm, int n_dof,
    const double *probes_xy, const double *e_weights, int n_probes,
    double dir_x, double dir_y,
    const double *poles_xy, const double *hp_u_coeffs, const double *hp_l_coeffs, int n_poles,
    double delta_s,
    int n_walks_u,
    int n_walks_lam,
    uint32_t seed_lo, uint32_t seed_hi,
    int n_threads,
    double *out_grad,
    double *out_dsu,
    double *out_dslam
) {
    Contour2D con;
    con.init(pts_xy, n_seg);
    Vec2 dir_vec{dir_x, dir_y};
    Harmonic2DView hp_u{poles_xy, hp_u_coeffs, n_poles};
    Harmonic2DView hp_l{poles_xy, hp_l_coeffs, n_poles};

    std::vector<Vec2> probes(n_probes);
    for (int j = 0; j < n_probes; ++j) probes[j] = {probes_xy[2 * j], probes_xy[2 * j + 1]};

    std::vector<double> dsu(n_seg, 0.0);
    std::vector<double> dslam(n_seg, 0.0);
    double inv_2ds = 1.0 / (2.0 * delta_s);

    parallel_for(n_seg, n_threads, [&](int seg, int /*tid*/) {
        double s_mid = 0.5 * (con.cum_s[seg] + con.cum_s[seg + 1]);
        Vec2 xp, xm;
        int seg_p, seg_m;
        con.eval_arclen(s_mid + delta_s, xp, seg_p);
        con.eval_arclen(s_mid - delta_s, xm, seg_m);

        double mu_du = (hp_u.eval_val(xp) - hp_u.eval_val(xm)) * inv_2ds;

        double lfp, lfm;
        Vec2 g_tmp;
        eval_free_space(xp, probes.data(), e_weights, n_probes, lfp, g_tmp);
        eval_free_space(xm, probes.data(), e_weights, n_probes, lfm, g_tmp);
        double dsl_free = (lfp - lfm) * inv_2ds;
        double mu_dl_reg = (hp_l.eval_val(xp) - hp_l.eval_val(xm)) * inv_2ds;

        SplitCVStats uA, uB;
        for (int w = 0; w < n_walks_u; ++w) {
            PhiloxRNG rng_p(uint32_t(w), uint32_t(seg), seed_lo, seed_hi, 200u);
            PhiloxRNG rng_m(uint32_t(w), uint32_t(seg), seed_lo, seed_hi, 200u);
            YCResult rp = walk_primal_mfs_yc_2d(con, dir_vec, hp_u, xp, seg_p, rng_p);
            YCResult rm = walk_primal_mfs_yc_2d(con, dir_vec, hp_u, xm, seg_m, rng_m);
            double dy = (rp.y - rm.y) * inv_2ds;
            double dc = (rp.c - rm.c) * inv_2ds;
            if ((w & 1) == 0) uA.add(dy, dc);
            else uB.add(dy, dc);
        }
        dsu[seg] = cross_fit_estimate(uA, uB, mu_du, 1.25);

        SplitCVStats lA, lB;
        for (int w = 0; w < n_walks_lam; ++w) {
            PhiloxRNG rng_p(uint32_t(w), uint32_t(seg), seed_lo, seed_hi, 100u);
            PhiloxRNG rng_m(uint32_t(w), uint32_t(seg), seed_lo, seed_hi, 100u);
            YCResult rp = walk_adjoint_mfs_yc_2d(con, probes.data(), e_weights, n_probes, hp_l, xp, seg_p, rng_p);
            YCResult rm = walk_adjoint_mfs_yc_2d(con, probes.data(), e_weights, n_probes, hp_l, xm, seg_m, rng_m);
            double dy = (rp.y - rm.y) * inv_2ds;
            double dc = (rp.c - rm.c) * inv_2ds;
            if ((w & 1) == 0) lA.add(dy, dc);
            else lB.add(dy, dc);
        }
        dslam[seg] = dsl_free + cross_fit_estimate(lA, lB, mu_dl_reg, 1.25);
    });

    for (int p = 0; p < n_dof; ++p) out_grad[p] = 0.0;
    for (int seg = 0; seg < n_seg; ++seg) {
        double prod_ds = dsu[seg] * dslam[seg] * con.len[seg];
        for (int p = 0; p < n_dof; ++p) {
            out_grad[p] += prod_ds * V_obj_pm[p * n_seg + seg];
        }
        if (out_dsu != nullptr) out_dsu[seg] = dsu[seg];
        if (out_dslam != nullptr) out_dslam[seg] = dslam[seg];
    }
}

} // extern "C"

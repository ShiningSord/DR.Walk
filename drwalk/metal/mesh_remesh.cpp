// Fast topology-safe Botsch-Kobbelt (2004) isotropic remesher for closed 2-manifold meshes.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

struct Vec3 {
    double x, y, z;
};

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double dist2(Vec3 a, Vec3 b) { return dot(a - b, a - b); }

inline bool fp32_area_ok(Vec3 a, Vec3 b, Vec3 c) {
    const float ax = float(a.x), ay = float(a.y), az = float(a.z);
    const float bx = float(b.x), by = float(b.y), bz = float(b.z);
    const float cx = float(c.x), cy = float(c.y), cz = float(c.z);
    const float e1x = bx - ax, e1y = by - ay, e1z = bz - az;
    const float e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
    const float nx = e1y * e2z - e1z * e2y;
    const float ny = e1z * e2x - e1x * e2z;
    const float nz = e1x * e2y - e1y * e2x;
    const float n2f = nx * nx + ny * ny + nz * nz;
    if (!(n2f > 1e-22f && std::isfinite(n2f))) return false;
    const Vec3 cr = cross(b - a, c - a);
    return dot(cr, cr) > 1e-24;
}

inline bool unit_normal(Vec3 a, Vec3 b, Vec3 c, Vec3 &n) {
    if (!fp32_area_ok(a, b, c)) return false;
    const Vec3 cr = cross(b - a, c - a);
    const double len = std::sqrt(dot(cr, cr));
    if (!(len > 1e-12)) return false;
    n = cr * (1.0 / len);
    return true;
}

struct Tri {
    int v[3];
};

inline uint64_t edge_key(int a, int b) {
    const uint32_t lo = uint32_t(a < b ? a : b);
    const uint32_t hi = uint32_t(a < b ? b : a);
    return (uint64_t(lo) << 32) | uint64_t(hi);
}

inline void erase_val(std::vector<int> &vec, int val) {
    for (size_t i = 0; i < vec.size(); ++i) {
        if (vec[i] == val) {
            vec[i] = vec.back();
            vec.pop_back();
            return;
        }
    }
}

inline void add_unique(std::vector<int> &vec, int val) {
    for (int x : vec) {
        if (x == val) return;
    }
    vec.push_back(val);
}

struct Mesh {
    std::vector<Vec3> V;
    std::vector<uint8_t> v_alive;
    std::vector<Tri> F;
    std::vector<uint8_t> f_alive;
    std::vector<std::vector<int>> vf;
    int alive_faces = 0;

    int find_edge_faces(int u, int v, int &f0, int &w0, int &f1, int &w1) const {
        f0 = f1 = w0 = w1 = -1;
        int count = 0;
        for (int fi : vf[u]) {
            if (!f_alive[fi]) continue;
            const Tri &t = F[fi];
            for (int k = 0; k < 3; ++k) {
                const int a = t.v[k];
                const int b = t.v[(k + 1) % 3];
                const int c = t.v[(k + 2) % 3];
                if (a == u && b == v) {
                    if (f0 >= 0) return 3;
                    f0 = fi;
                    w0 = c;
                    ++count;
                } else if (a == v && b == u) {
                    if (f1 >= 0) return 3;
                    f1 = fi;
                    w1 = c;
                    ++count;
                }
            }
        }
        return count;
    }

    int other_face_on_edge(int u, int v, int skip_f) const {
        for (int fi : vf[u]) {
            if (fi == skip_f || !f_alive[fi]) continue;
            const Tri &t = F[fi];
            if (t.v[0] == v || t.v[1] == v || t.v[2] == v) return fi;
        }
        return -1;
    }

    bool has_edge(int u, int v) const {
        for (int fi : vf[u]) {
            if (!f_alive[fi]) continue;
            const Tri &t = F[fi];
            if (t.v[0] == v || t.v[1] == v || t.v[2] == v) return true;
        }
        return false;
    }

    void neighbors(int u, std::vector<int> &out) const {
        out.clear();
        for (int fi : vf[u]) {
            if (!f_alive[fi]) continue;
            const Tri &t = F[fi];
            for (int k = 0; k < 3; ++k) {
                if (t.v[k] != u) add_unique(out, t.v[k]);
            }
        }
    }

    int add_face(int a, int b, int c) {
        const int fi = int(F.size());
        F.push_back({{a, b, c}});
        f_alive.push_back(1);
        vf[a].push_back(fi);
        vf[b].push_back(fi);
        vf[c].push_back(fi);
        ++alive_faces;
        return fi;
    }

    void kill_face(int fi) {
        if (!f_alive[fi]) return;
        f_alive[fi] = 0;
        const Tri &t = F[fi];
        erase_val(vf[t.v[0]], fi);
        erase_val(vf[t.v[1]], fi);
        erase_val(vf[t.v[2]], fi);
        --alive_faces;
    }

    void collect_edges(std::vector<uint64_t> &edges) const {
        edges.clear();
        edges.reserve(size_t(alive_faces) * 3u);
        for (size_t fi = 0; fi < F.size(); ++fi) {
            if (!f_alive[fi]) continue;
            const Tri &t = F[fi];
            for (int k = 0; k < 3; ++k) {
                const int a = t.v[k], b = t.v[(k + 1) % 3];
                if (a < b) edges.push_back(edge_key(a, b));
            }
        }
    }

    void split_long_edges(double hi2) {
        std::vector<uint64_t> edges;
        collect_edges(edges);
        for (uint64_t ek : edges) {
            const int u = int(ek >> 32);
            const int v = int(ek & 0xFFFFFFFFu);
            if (!v_alive[u] || !v_alive[v]) continue;
            if (!(dist2(V[u], V[v]) > hi2)) continue;
            int f0, w0, f1, w1;
            if (find_edge_faces(u, v, f0, w0, f1, w1) != 2 || f0 < 0 || f1 < 0 || w0 == w1) continue;
            const Vec3 mid = (V[u] + V[v]) * 0.5;
            if (!fp32_area_ok(V[u], mid, V[w0]) || !fp32_area_ok(mid, V[v], V[w0]) ||
                !fp32_area_ok(V[v], mid, V[w1]) || !fp32_area_ok(mid, V[u], V[w1])) {
                continue;
            }
            const int m = int(V.size());
            V.push_back(mid);
            v_alive.push_back(1);
            vf.emplace_back();
            kill_face(f0);
            kill_face(f1);
            add_face(u, m, w0);
            add_face(m, v, w0);
            add_face(v, m, w1);
            add_face(m, u, w1);
        }
    }

    void collapse_short_edges(double lo2, double hi2, double min_cos) {
        std::vector<uint64_t> edges;
        collect_edges(edges);
        std::vector<int> nu, nv, nw0, nw1, ring_f;
        std::vector<Vec3> old_n, new_n;
        for (uint64_t ek : edges) {
            if (alive_faces <= 8) break;
            const int u = int(ek >> 32);
            const int v = int(ek & 0xFFFFFFFFu);
            if (!v_alive[u] || !v_alive[v]) continue;
            if (!(dist2(V[u], V[v]) < lo2)) continue;
            int f0, w0, f1, w1;
            if (find_edge_faces(u, v, f0, w0, f1, w1) != 2 || f0 < 0 || f1 < 0 || w0 == w1) continue;

            neighbors(u, nu);
            neighbors(v, nv);
            int shared = 0;
            bool shared_ok = true;
            for (int x : nu) {
                for (int y : nv) {
                    if (x == y) {
                        ++shared;
                        if (x != w0 && x != w1) shared_ok = false;
                    }
                }
            }
            if (shared != 2 || !shared_ok) continue;
            neighbors(w0, nw0);
            neighbors(w1, nw1);
            if (nw0.size() < 4 || nw1.size() < 4) continue;

            const Vec3 mid = (V[u] + V[v]) * 0.5;
            ring_f.clear();
            for (int fi : vf[u]) {
                if (fi != f0 && fi != f1 && f_alive[fi]) ring_f.push_back(fi);
            }
            for (int fi : vf[v]) {
                if (fi != f0 && fi != f1 && f_alive[fi]) ring_f.push_back(fi);
            }
            old_n.resize(ring_f.size());
            new_n.resize(ring_f.size());
            bool ok = true;
            for (size_t i = 0; i < ring_f.size(); ++i) {
                const Tri &t = F[ring_f[i]];
                Vec3 p[3] = {V[t.v[0]], V[t.v[1]], V[t.v[2]]};
                if (!unit_normal(p[0], p[1], p[2], old_n[i])) {
                    ok = false;
                    break;
                }
                Vec3 q[3] = {p[0], p[1], p[2]};
                for (int k = 0; k < 3; ++k) {
                    if (t.v[k] == u || t.v[k] == v) {
                        q[k] = mid;
                    } else if (dist2(mid, p[k]) > hi2) {
                        ok = false;
                    }
                }
                if (!ok || !unit_normal(q[0], q[1], q[2], new_n[i]) || dot(old_n[i], new_n[i]) <= 0.35) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;

            // Dihedral check against exterior neighbors and across ring edges sharing mid.
            for (size_t i = 0; i < ring_f.size() && ok; ++i) {
                const int fi = ring_f[i];
                const Tri &t = F[fi];
                for (int k = 0; k < 3; ++k) {
                    const int a = t.v[k], b = t.v[(k + 1) % 3];
                    if (a != u && a != v && b != u && b != v) {
                        const int nb = other_face_on_edge(a, b, fi);
                        if (nb >= 0) {
                            const Tri &tn = F[nb];
                            Vec3 nn;
                            if (unit_normal(V[tn.v[0]], V[tn.v[1]], V[tn.v[2]], nn)) {
                                const double c_old = dot(old_n[i], nn);
                                const double c_new = dot(new_n[i], nn);
                                if (c_new < std::min(min_cos, c_old)) ok = false;
                            }
                        }
                    }
                }
                for (size_t j = i + 1; j < ring_f.size() && ok; ++j) {
                    const Tri &tj = F[ring_f[j]];
                    int common_outer = -1;
                    for (int a : t.v) {
                        if (a == u || a == v) continue;
                        for (int b : tj.v) {
                            if (a == b) common_outer = a;
                        }
                    }
                    if (common_outer >= 0) {
                        const double c_new = dot(new_n[i], new_n[j]);
                        const double c_old = dot(old_n[i], old_n[j]);
                        if (c_new < std::min(min_cos, c_old)) ok = false;
                    }
                }
            }
            if (!ok) continue;

            V[u] = mid;
            v_alive[v] = 0;
            kill_face(f0);
            kill_face(f1);
            std::vector<int> move_f = vf[v];
            vf[v].clear();
            for (int fi : move_f) {
                if (!f_alive[fi]) continue;
                Tri &t = F[fi];
                for (int k = 0; k < 3; ++k) {
                    if (t.v[k] == v) t.v[k] = u;
                }
                vf[u].push_back(fi);
            }
        }
    }

    void flip_edges(double min_cos) {
        std::vector<uint64_t> edges;
        collect_edges(edges);
        std::vector<int> nb;
        auto degree = [&](int u) -> int {
            neighbors(u, nb);
            return int(nb.size());
        };
        auto sq = [](int d) -> int { return d * d; };
        for (uint64_t ek : edges) {
            const int u = int(ek >> 32);
            const int v = int(ek & 0xFFFFFFFFu);
            if (!v_alive[u] || !v_alive[v]) continue;
            int f0, w0, f1, w1;
            if (find_edge_faces(u, v, f0, w0, f1, w1) != 2 || f0 < 0 || f1 < 0 || w0 == w1) continue;
            const int du = degree(u), dv = degree(v), d0 = degree(w0), d1 = degree(w1);
            if (du < 4 || dv < 4) continue;
            const int before = sq(du - 6) + sq(dv - 6) + sq(d0 - 6) + sq(d1 - 6);
            const int after = sq(du - 7) + sq(dv - 7) + sq(d0 - 5) + sq(d1 - 5);
            if (after >= before) continue;
            if (has_edge(w0, w1)) continue;

            Vec3 no0, no1, ng0, ng1;
            if (!unit_normal(V[u], V[v], V[w0], no0) || !unit_normal(V[v], V[u], V[w1], no1)) continue;
            if (!unit_normal(V[w0], V[u], V[w1], ng0) || !unit_normal(V[w1], V[v], V[w0], ng1)) continue;
            if (dot(ng0, no0) <= 0.35 || dot(ng0, no1) <= 0.35 ||
                dot(ng1, no0) <= 0.35 || dot(ng1, no1) <= 0.35) {
                continue;
            }
            if (dot(ng0, ng1) < min_cos) continue;

            const int outer[4][4] = {
                {w0, u, f0, 0},
                {u, w1, f1, 0},
                {w1, v, f1, 1},
                {v, w0, f0, 1},
            };
            bool ok = true;
            for (int e = 0; e < 4; ++e) {
                const int of = other_face_on_edge(outer[e][0], outer[e][1], outer[e][2]);
                if (of >= 0) {
                    const Tri &to = F[of];
                    Vec3 n_out;
                    if (unit_normal(V[to.v[0]], V[to.v[1]], V[to.v[2]], n_out)) {
                        const Vec3 n_old_ref = (outer[e][2] == f0) ? no0 : no1;
                        const Vec3 n_new_ref = (outer[e][3] == 0) ? ng0 : ng1;
                        if (dot(n_new_ref, n_out) < std::min(min_cos, dot(n_old_ref, n_out))) {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if (!ok) continue;

            kill_face(f0);
            kill_face(f1);
            add_face(w0, u, w1);
            add_face(w1, v, w0);
        }
    }

    void tangential_relax(double weight, double min_cos) {
        if (!(weight > 0.0)) return;
        const size_t nv = V.size();
        std::vector<Vec3> vnorm(nv, {0.0, 0.0, 0.0});
        for (size_t fi = 0; fi < F.size(); ++fi) {
            if (!f_alive[fi]) continue;
            const Tri &t = F[fi];
            Vec3 fn;
            if (!unit_normal(V[t.v[0]], V[t.v[1]], V[t.v[2]], fn)) continue;
            for (int k = 0; k < 3; ++k) {
                const Vec3 e1 = V[t.v[(k + 1) % 3]] - V[t.v[k]];
                const Vec3 e2 = V[t.v[(k + 2) % 3]] - V[t.v[k]];
                const double l = std::sqrt(dot(e1, e1) * dot(e2, e2));
                const double c = l > 1e-30 ? std::clamp(dot(e1, e2) / l, -1.0, 1.0) : 1.0;
                const double ang = std::acos(c);
                vnorm[t.v[k]] = vnorm[t.v[k]] + fn * ang;
            }
        }
        std::vector<Vec3> old_n, new_n;
        for (size_t u = 0; u < nv; ++u) {
            if (!v_alive[u] || vf[u].empty()) continue;
            const double nlen = std::sqrt(dot(vnorm[u], vnorm[u]));
            if (!(nlen > 1e-15)) continue;
            const Vec3 n = vnorm[u] * (1.0 / nlen);
            Vec3 avg{0.0, 0.0, 0.0};
            double wsum = 0.0;
            for (int fi : vf[u]) {
                if (!f_alive[fi]) continue;
                const Tri &t = F[fi];
                const Vec3 p0 = V[t.v[0]], p1 = V[t.v[1]], p2 = V[t.v[2]];
                const Vec3 cr = cross(p1 - p0, p2 - p0);
                const double a = 0.5 * std::sqrt(dot(cr, cr));
                const Vec3 c = (p0 + p1 + p2) * (1.0 / 3.0);
                avg = avg + c * a;
                wsum += a;
            }
            if (!(wsum > 1e-24)) continue;
            Vec3 delta = (avg * (1.0 / wsum) - V[u]) * weight;
            delta = delta - n * dot(delta, n);
            const Vec3 cand = V[u] + delta;

            const auto &inc = vf[u];
            old_n.resize(inc.size());
            new_n.resize(inc.size());
            bool ok = true;
            for (size_t i = 0; i < inc.size(); ++i) {
                const Tri &t = F[inc[i]];
                Vec3 p[3] = {V[t.v[0]], V[t.v[1]], V[t.v[2]]};
                if (!unit_normal(p[0], p[1], p[2], old_n[i])) {
                    ok = false;
                    break;
                }
                for (int k = 0; k < 3; ++k) {
                    if (t.v[k] == int(u)) p[k] = cand;
                }
                if (!unit_normal(p[0], p[1], p[2], new_n[i]) || dot(old_n[i], new_n[i]) <= 0.5) {
                    ok = false;
                    break;
                }
            }
            for (size_t i = 0; i < inc.size() && ok; ++i) {
                const int fi = inc[i];
                const Tri &t = F[fi];
                for (int k = 0; k < 3; ++k) {
                    const int a = t.v[k], b = t.v[(k + 1) % 3];
                    if (a != int(u) && b != int(u)) {
                        const int of = other_face_on_edge(a, b, fi);
                        if (of >= 0) {
                            const Tri &to = F[of];
                            Vec3 n_out;
                            if (unit_normal(V[to.v[0]], V[to.v[1]], V[to.v[2]], n_out)) {
                                if (dot(new_n[i], n_out) < std::min(min_cos, dot(old_n[i], n_out))) {
                                    ok = false;
                                }
                            }
                        }
                    }
                }
            }
            if (ok) V[u] = cand;
        }
    }
};

} // namespace

extern "C" {

int mesh_remesh_isotropic(const double *in_verts, int n_verts,
                          const int32_t *in_faces, int n_faces,
                          double target_edge_len, int n_iters,
                          double relax_weight, double min_dihedral_deg,
                          double **out_verts, int *out_n_verts,
                          int32_t **out_faces, int *out_n_faces) {
    if (!in_verts || !in_faces || n_verts < 4 || n_faces < 4 ||
        !(target_edge_len > 0.0) || n_iters < 0 ||
        !out_verts || !out_n_verts || !out_faces || !out_n_faces) {
        return 1;
    }
    Mesh mesh;
    mesh.V.resize(size_t(n_verts));
    mesh.v_alive.assign(size_t(n_verts), 1);
    mesh.vf.resize(size_t(n_verts));
    for (int i = 0; i < n_verts; ++i) {
        mesh.V[i] = {in_verts[3 * i], in_verts[3 * i + 1], in_verts[3 * i + 2]};
    }
    mesh.F.reserve(size_t(n_faces) * 2u);
    mesh.f_alive.reserve(size_t(n_faces) * 2u);
    for (int i = 0; i < n_faces; ++i) {
        const int a = in_faces[3 * i], b = in_faces[3 * i + 1], c = in_faces[3 * i + 2];
        if (a < 0 || a >= n_verts || b < 0 || b >= n_verts || c < 0 || c >= n_verts) return 2;
        if (a == b || b == c || c == a) return 2;
        mesh.add_face(a, b, c);
    }

    const double hi = (4.0 / 3.0) * target_edge_len;
    const double lo = (4.0 / 5.0) * target_edge_len;
    const double hi2 = hi * hi;
    const double lo2 = lo * lo;
    constexpr double kPi = 3.14159265358979323846;
    const double min_cos = -std::cos(std::clamp(min_dihedral_deg, 0.0, 179.0) * kPi / 180.0);

    for (int it = 0; it < n_iters; ++it) {
        mesh.split_long_edges(hi2);
        mesh.collapse_short_edges(lo2, hi2, min_cos);
        mesh.flip_edges(min_cos);
        mesh.tangential_relax(relax_weight, min_cos);
    }

    std::vector<int> remap(mesh.V.size(), -1);
    int nv_out = 0;
    for (size_t fi = 0; fi < mesh.F.size(); ++fi) {
        if (!mesh.f_alive[fi]) continue;
        for (int k = 0; k < 3; ++k) {
            const int vi = mesh.F[fi].v[k];
            if (remap[vi] < 0) remap[vi] = nv_out++;
        }
    }
    const int nf_out = mesh.alive_faces;
    auto *vb = static_cast<double *>(std::malloc(size_t(nv_out) * 3u * sizeof(double)));
    auto *fb = static_cast<int32_t *>(std::malloc(size_t(nf_out) * 3u * sizeof(int32_t)));
    if (!vb || !fb) {
        std::free(vb);
        std::free(fb);
        return 3;
    }
    for (size_t vi = 0; vi < mesh.V.size(); ++vi) {
        const int ni = remap[vi];
        if (ni < 0) continue;
        vb[3 * ni] = mesh.V[vi].x;
        vb[3 * ni + 1] = mesh.V[vi].y;
        vb[3 * ni + 2] = mesh.V[vi].z;
    }
    int fo = 0;
    for (size_t fi = 0; fi < mesh.F.size(); ++fi) {
        if (!mesh.f_alive[fi]) continue;
        fb[3 * fo] = remap[mesh.F[fi].v[0]];
        fb[3 * fo + 1] = remap[mesh.F[fi].v[1]];
        fb[3 * fo + 2] = remap[mesh.F[fi].v[2]];
        ++fo;
    }
    *out_verts = vb;
    *out_n_verts = nv_out;
    *out_faces = fb;
    *out_n_faces = nf_out;
    return 0;
}

void mesh_remesh_free(void *ptr) {
    std::free(ptr);
}

} // extern "C"

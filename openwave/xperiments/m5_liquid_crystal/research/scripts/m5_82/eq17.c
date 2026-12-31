/* Eq. (17) on a cubic lattice in three dimensions: a tensor Q and the connection A of its axes.

     L = c4 ( sum_i |F_0i|^2 - sum_{i<j} |F_ij|^2 ) + kap ( |D_t Q|^2 - sum_i |D_i Q|^2 ) - C U(Q)
     U = (tr Q^2)^2 / 4 - (2/3) tr Q^3 + 1/27 ,   |X|^2 = tr X X^T ,   C = c4 = 1
     D Q = dQ + [A, Q] ,   F = dA + [A, A]

   Q    six numbers a site, in the order xx yy zz xy xz yz, trace zero; V: its rate
   u    the connection as links: unit quaternions, one for each site and direction, which carry
        the frame of the next site to this one by the rotation R(u)
   E    F_0i in the frame of the site, three numbers for each direction
   Leapfrog: kick (forces), drift (positions). It keeps Gauss's law, which project() imposes at
   the start. The outer layer of sites is held, unless freewall() is called.
   Compiled by eq17.py: cc -O3 -ffast-math -fopenmp -shared -fPIC eq17.c -lm */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifndef NOOMP
#include <omp.h>
#endif
typedef double D;
static int NX, NY, NZ;
static long SX, SY;
static D H, KAP, C4 = 1., CC = 1.;
#define ID(i, j, k) ((long)(i) * SX + (long)(j) * SY + (k))
void setup(int nx, int ny, int nz, D h, D kap, D c4, D cc) {
  NX = nx;
  NY = ny;
  NZ = nz;
  SY = nz;
  SX = (long)ny * nz;
  H = h;
  KAP = kap;
  C4 = c4;
  CC = cc;
}
static inline void qm(const D* a, const D* b, D* c) {
  c[0] = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
  c[1] = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
  c[2] = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
  c[3] = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
}
static inline void qmd(const D* a, const D* b, D* c) {
  D d[4] = {b[0], -b[1], -b[2], -b[3]};
  qm(a, d, c);
}  // a b^+
static inline void qdm(const D* a, const D* b, D* c) {
  D d[4] = {a[0], -a[1], -a[2], -a[3]};
  qm(d, b, c);
}  // a^+ b
static inline void rot(const D* u, D R[3][3]) {
  D w = u[0], x = u[1], y = u[2], z = u[3];
  R[0][0] = 1 - 2 * (y * y + z * z);
  R[0][1] = 2 * (x * y - w * z);
  R[0][2] = 2 * (x * z + w * y);
  R[1][0] = 2 * (x * y + w * z);
  R[1][1] = 1 - 2 * (x * x + z * z);
  R[1][2] = 2 * (y * z - w * x);
  R[2][0] = 2 * (x * z - w * y);
  R[2][1] = 2 * (y * z + w * x);
  R[2][2] = 1 - 2 * (x * x + y * y);
}
// Q as xx yy zz xy xz yz
static inline void trans(D R[3][3], const D* q, D* o, int inv) {
  D S[3][3] = {{q[0], q[3], q[4]}, {q[3], q[1], q[5]}, {q[4], q[5], q[2]}}, T[3][3];
  for (int a = 0; a < 3; a++)
    for (int b = 0; b < 3; b++)
      T[a][b] = inv ? R[0][a] * S[0][b] + R[1][a] * S[1][b] + R[2][a] * S[2][b]
                    : R[a][0] * S[0][b] + R[a][1] * S[1][b] + R[a][2] * S[2][b];
#define EL(a, b)                                                   \
  (inv ? T[a][0] * R[0][b] + T[a][1] * R[1][b] + T[a][2] * R[2][b] \
       : T[a][0] * R[b][0] + T[a][1] * R[b][1] + T[a][2] * R[b][2])
  o[0] = EL(0, 0);
  o[1] = EL(1, 1);
  o[2] = EL(2, 2);
  o[3] = EL(0, 1);
  o[4] = EL(0, 2);
  o[5] = EL(1, 2);
}
static inline void comm(const D* p, const D* q,
                        D* g) {  // eps_abc [P,Q]_bc for symmetric P,Q: g0 = 2 [P,Q]_12 ...
  g[0] = 2 * ((p[3] * q[4] + p[1] * q[5] + p[5] * q[2]) -
              (q[3] * p[4] + q[1] * p[5] + q[5] * p[2]));  // [P,Q]_{yz}
  g[1] = 2 * ((p[4] * q[0] + p[5] * q[3] + p[2] * q[4]) -
              (q[4] * p[0] + q[5] * p[3] + q[2] * p[4]));  // [P,Q]_{zx}
  g[2] =
      2 * ((p[0] * q[3] + p[3] * q[1] + p[4] * q[5]) - (q[0] * p[3] + q[3] * p[1] + q[4] * p[5]));
}  // [P,Q]_{xy}
static inline D tr2(const D* q) {
  return q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + 2 * (q[3] * q[3] + q[4] * q[4] + q[5] * q[5]);
}
static inline void sq(const D* q, D* s) {
  s[0] = q[0] * q[0] + q[3] * q[3] + q[4] * q[4];
  s[1] = q[3] * q[3] + q[1] * q[1] + q[5] * q[5];
  s[2] = q[4] * q[4] + q[5] * q[5] + q[2] * q[2];
  s[3] = q[0] * q[3] + q[3] * q[1] + q[4] * q[5];
  s[4] = q[0] * q[4] + q[3] * q[5] + q[4] * q[2];
  s[5] = q[3] * q[4] + q[1] * q[5] + q[5] * q[2];
}
static inline D pot(const D* q) {
  D s[6];
  sq(q, s);
  D t2 = s[0] + s[1] + s[2],
    t3 = q[0] * s[0] + q[1] * s[1] + q[2] * s[2] + 2 * (q[3] * s[3] + q[4] * s[4] + q[5] * s[5]);
  return .25 * t2 * t2 - 2. / 3 * t3 + 1. / 27;
}
static inline long st(int d) {
  return d == 0 ? SX : d == 1 ? SY : 1;
}
// momenta: V += dt * force, E += dt * force ; gam: friction field (or NULL)
void kick(const D* Q, const D* u, D* V, D* E, D dt) {
#pragma omp parallel for schedule(static)
  for (int i = 0; i < NX - 1; i++)
    for (int j = 0; j < NY - 1; j++)
      for (int k = 0; k < NZ - 1; k++) {
        long x = ID(i, j, k);
        const D* q = Q + 6 * x;
        D f[6];
        int c[3] = {i, j, k}, in = i && j && k;
        if ((i == 0) + (j == 0) + (k == 0) > 1)
          continue;
        for (int a = 0; a < 6; a++)
          f[a] = -6 * q[a];
        for (int d = 0; d < 3; d++) {
          long s = st(d);
          D R[3][3], p[6], g[3];
          if (in || c[d] == 0) {
            rot(u + 12 * x + 4 * d, R);
            trans(R, Q + 6 * (x + s), p, 0);
            for (int a = 0; a < 6; a++)
              f[a] += p[a];
            comm(p, q, g);  // a link moves if one of its ends is inside
            D S[4] = {0, 0, 0, 0};
            for (int e = 0; e < 3; e++)
              if (e != d) {
                long t = st(e);
                D a[4], b[4];
                qmd(u + 12 * (x + s) + 4 * e, u + 12 * (x + t) + 4 * d, a);
                qmd(a, u + 12 * x + 4 * e, b);
                for (int m = 0; m < 4; m++)
                  S[m] += b[m];
                const D* w = u + 12 * (x + s - t) + 4 * e;
                D wc[4] = {w[0], -w[1], -w[2], -w[3]};
                qmd(wc, u + 12 * (x - t) + 4 * d, a);
                qm(a, u + 12 * (x - t) + 4 * e, b);
                for (int m = 0; m < 4; m++)
                  S[m] += b[m];
              }
            D P[4];
            qm(u + 12 * x + 4 * d, S, P);
            D* ee = E + 9 * x + 3 * d;
            for (int a = 0; a < 3; a++)
              ee[a] += dt * (-2 / (H * H * H) * P[a + 1] + KAP / (2 * C4 * H) * g[a]);
          }
          if (in) {
            rot(u + 12 * (x - s) + 4 * d, R);
            trans(R, Q + 6 * (x - s), p, 1);
            for (int a = 0; a < 6; a++)
              f[a] += p[a];
          }
        }
        if (in) {
          D s2[6];
          sq(q, s2);
          D t2 = s2[0] + s2[1] + s2[2];
          D* v = V + 6 * x;
          for (int a = 0; a < 6; a++) {
            D du = t2 * q[a] - 2 * s2[a] + (a < 3 ? 2 * t2 / 3 : 0);
            v[a] += dt * (f[a] / (H * H) - CC / (2 * KAP) * du);
          }
        }
      }
}
void drift(D* Q, D* u, const D* V, const D* E, D dt) {
#pragma omp parallel for schedule(static)
  for (int i = 0; i < NX - 1; i++)
    for (int j = 0; j < NY - 1; j++)
      for (int k = 0; k < NZ - 1; k++) {
        long x = ID(i, j, k);
        int c[3] = {i, j, k}, in = i && j && k;
        if ((i == 0) + (j == 0) + (k == 0) > 1)
          continue;
        if (in)
          for (int a = 0; a < 6; a++)
            Q[6 * x + a] += dt * V[6 * x + a];
        for (int d = 0; d < 3; d++)
          if (in || c[d] == 0) {
            const D* e = E + 9 * x + 3 * d;
            D n = sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]), t = .5 * H * dt * n,
              s = n > 1e-14 ? sin(t) / n : .5 * H * dt;
            D g[4] = {cos(t), s * e[0], s * e[1], s * e[2]}, b[4];
            qm(g, u + 12 * x + 4 * d, b);
            D m = 1 / sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2] + b[3] * b[3]);
            for (int a = 0; a < 4; a++)
              u[12 * x + 4 * d + a] = b[a] * m;
          }
      }
}
// energies: 0 magnetic part |F_ij|^2, 1 gradient, 2 potential, 3 |F_0i|^2, 4 |D_t Q|^2 ; dens:
// total per site if not NULL. Links leaving the box are not counted.
void energy(const D* Q, const D* u, const D* V, const D* E, D* o, D* dens) {
  D e0 = 0, e1 = 0, e2 = 0, e3 = 0, e4 = 0;
#pragma omp parallel for schedule(static) reduction(+ : e0, e1, e2, e3, e4)
  for (int i = 0; i < NX - 1; i++)
    for (int j = 0; j < NY - 1; j++)
      for (int k = 0; k < NZ - 1; k++) {
        long x = ID(i, j, k);
        D a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0;
        for (int d = 0; d < 3; d++) {
          D R[3][3], p[6];
          rot(u + 12 * x + 4 * d, R);
          trans(R, Q + 6 * (x + st(d)), p, 0);
          D z[6];
          for (int a = 0; a < 6; a++)
            z[a] = p[a] - Q[6 * x + a];
          a1 += KAP * H * tr2(z);
          for (int e = d + 1; e < 3; e++) {
            D a[4], b[4], c[4];
            qm(u + 12 * x + 4 * d, u + 12 * (x + st(d)) + 4 * e, a);
            qmd(a, u + 12 * (x + st(e)) + 4 * d, b);
            qmd(b, u + 12 * x + 4 * e, c);
            D s = c[1] * c[1] + c[2] * c[2] + c[3] * c[3];
            a0 += 16 * C4 / H * (s / (1 + c[0]));
          }
          const D* ee = E + 9 * x + 3 * d;
          a3 += 2 * C4 * H * H * H * (ee[0] * ee[0] + ee[1] * ee[1] + ee[2] * ee[2]);
        }
        a2 = CC * H * H * H * pot(Q + 6 * x);
        a4 = KAP * H * H * H * tr2(V + 6 * x);
        e0 += a0;
        e1 += a1;
        e2 += a2;
        e3 += a3;
        e4 += a4;
        if (dens)
          dens[x] = (a0 + a1 + a2 + a3 + a4) / (H * H * H);
      }
  o[0] = e0;
  o[1] = e1;
  o[2] = e2;
  o[3] = e3;
  o[4] = e4;
}
// Gauss: G_a = (4 c4/h) sum_i [E_i(x) - R_i(x-i)^T E_i(x-i)] + 2 kap eps_abc [Q,V]_bc
void gauss(const D* Q, const D* u, const D* V, const D* E, D* G) {
#pragma omp parallel for schedule(static)
  for (int i = 1; i < NX - 1; i++)
    for (int j = 1; j < NY - 1; j++)
      for (int k = 1; k < NZ - 1; k++) {
        long x = ID(i, j, k);
        D g[3] = {0, 0, 0}, c[3];
        for (int d = 0; d < 3; d++) {
          D R[3][3];
          long y = x - st(d);
          rot(u + 12 * y + 4 * d, R);
          const D* e = E + 9 * y + 3 * d;
          for (int a = 0; a < 3; a++)
            g[a] += E[9 * x + 3 * d + a] - (R[0][a] * e[0] + R[1][a] * e[1] + R[2][a] * e[2]);
        }
        comm(Q + 6 * x, V + 6 * x, c);
        for (int a = 0; a < 3; a++)
          G[3 * x + a] = 4 * C4 / H * g[a] + 2 * KAP * c[a];
      }
}
// velocities of a turn lam(x) of the axes:  E_i = (lam(x) - R lam(x+i))/h ,  V = [lam.T, Q]
void turn(const D* Q, const D* u, const D* lam, D* V, D* E) {
#pragma omp parallel for schedule(static)
  for (int i = 0; i < NX - 1; i++)
    for (int j = 0; j < NY - 1; j++)
      for (int k = 0; k < NZ - 1; k++) {
        long x = ID(i, j, k);
        const D* l = lam + 3 * x;
        for (int d = 0; d < 3; d++) {
          D R[3][3];
          rot(u + 12 * x + 4 * d, R);
          const D* m = lam + 3 * (x + st(d));
          for (int a = 0; a < 3; a++)
            E[9 * x + 3 * d + a] = (l[a] - (R[a][0] * m[0] + R[a][1] * m[1] + R[a][2] * m[2])) / H;
        }
        const D* q = Q + 6 * x;
        D W[3][3] = {{0, -l[2], l[1]}, {l[2], 0, -l[0]}, {-l[1], l[0], 0}},
          S[3][3] = {{q[0], q[3], q[4]}, {q[3], q[1], q[5]}, {q[4], q[5], q[2]}}, T[3][3];
        for (int a = 0; a < 3; a++)
          for (int b = 0; b < 3; b++) {
            T[a][b] = 0;
            for (int c = 0; c < 3; c++)
              T[a][b] += W[a][c] * S[c][b] - S[a][c] * W[c][b];
          }
        D* v = V + 6 * x;
        v[0] = T[0][0];
        v[1] = T[1][1];
        v[2] = T[2][2];
        v[3] = T[0][1];
        v[4] = T[0][2];
        v[5] = T[1][2];
      }
}
static D dot(const D* a, const D* b, long n) {
  D s = 0;
#pragma omp parallel for reduction(+ : s)
  for (long i = 0; i < n; i++)
    s += a[i] * b[i];
  return s;
}
// take the part along turns out of (V,E): then Gauss's law holds. Conjugate gradients. Returns the
// number of steps; res: rms of G before and after
int project(const D* Q, const D* u, D* V, D* E, D tol, int maxit, D* res) {
  long n = (long)NX * NY * NZ;
  D *x = calloc(3 * n, 8), *r = calloc(3 * n, 8), *p = calloc(3 * n, 8), *Ap = calloc(3 * n, 8),
    *dV = calloc(6 * n, 8), *dE = calloc(9 * n, 8);
  gauss(Q, u, V, E, r);
  D rr = dot(r, r, 3 * n), r0 = rr;
  res[0] = sqrt(rr / n);
  memcpy(p, r, 24 * n);
  int it = 0;
  while (it < maxit && rr > tol * tol * r0 && r0 > 0) {
    turn(Q, u, p, dV, dE);
    gauss(Q, u, dV, dE, Ap);
    D al = rr / dot(p, Ap, 3 * n);
#pragma omp parallel for
    for (long i = 0; i < 3 * n; i++) {
      x[i] += al * p[i];
      r[i] -= al * Ap[i];
    }
    D rn = dot(r, r, 3 * n), be = rn / rr;
    rr = rn;
#pragma omp parallel for
    for (long i = 0; i < 3 * n; i++)
      p[i] = r[i] + be * p[i];
    it++;
  }
  turn(Q, u, x, dV, dE);
#pragma omp parallel for
  for (int i = 0; i < NX - 1; i++)
    for (int j = 0; j < NY - 1; j++)
      for (int k = 0; k < NZ - 1; k++) {
        long y = ID(i, j, k);
        int c[3] = {i, j, k}, in = i && j && k;
        if ((i == 0) + (j == 0) + (k == 0) > 1)
          continue;
        if (in)
          for (int a = 0; a < 6; a++)
            V[6 * y + a] -= dV[6 * y + a];
        for (int d = 0; d < 3; d++)
          if (in || c[d] == 0)
            for (int a = 0; a < 3; a++)
              E[9 * y + 3 * d + a] -= dE[9 * y + 3 * d + a];
      }
  gauss(Q, u, V, E, r);
  res[1] = sqrt(dot(r, r, 3 * n) / n);
  free(x);
  free(r);
  free(p);
  free(Ap);
  free(dV);
  free(dE);
  return it;
}
// F of the four plaquettes around the site, brought to it: F[x][d][a], d = yz zx xy
void clover(const D* u, D* F) {
  memset(F, 0, 72 * (long)NX * NY * NZ);
#pragma omp parallel for schedule(static)
  for (int i = 1; i < NX - 1; i++)
    for (int j = 1; j < NY - 1; j++)
      for (int k = 1; k < NZ - 1; k++) {
        long x = ID(i, j, k);
        for (int d = 0; d < 3; d++) {
          int p = (d + 1) % 3, q = (d + 2) % 3;
          long s = st(p), t = st(q);
#define U_(y, m) (u + 12 * (y) + 4 * (m))
          D a[4], b[4], c[4], o[3] = {0, 0, 0};
          qm(U_(x, p), U_(x + s, q), a);
          qmd(a, U_(x + t, p), b);
          qmd(b, U_(x, q), c);
          for (int m = 0; m < 3; m++)
            o[m] += c[m + 1];
          qmd(U_(x, q), U_(x - s + t, p), a);
          qmd(a, U_(x - s, q), b);
          qm(b, U_(x - s, p), c);
          for (int m = 0; m < 3; m++)
            o[m] += c[m + 1];
          const D* w = U_(x - s, p);
          D e[4] = {w[0], -w[1], -w[2], -w[3]};
          qmd(e, U_(x - s - t, q), a);
          qm(a, U_(x - s - t, p), b);
          qm(b, U_(x - t, q), c);
          for (int m = 0; m < 3; m++)
            o[m] += c[m + 1];
          w = U_(x - t, q);
          D f[4] = {w[0], -w[1], -w[2], -w[3]};
          qm(f, U_(x - t, p), a);
          qm(a, U_(x - t + s, q), b);
          qmd(b, U_(x, p), c);
          for (int m = 0; m < 3; m++)
            o[m] += c[m + 1];
          for (int m = 0; m < 3; m++)
            F[9 * x + 3 * d + m] = o[m] / (2 * H * H);
        }
      }
}
// site values Es[x][i][a] to links (mean of both ends, brought to x); inner links and those that
// leave a wall
void tolinks(const D* u, const D* Es, D* E) {
#pragma omp parallel for schedule(static)
  for (int i = 0; i < NX - 1; i++)
    for (int j = 0; j < NY - 1; j++)
      for (int k = 0; k < NZ - 1; k++) {
        long x = ID(i, j, k);
        int c[3] = {i, j, k}, in = i && j && k;
        if ((i == 0) + (j == 0) + (k == 0) > 1)
          continue;
        for (int d = 0; d < 3; d++)
          if (in || c[d] == 0) {
            D R[3][3];
            rot(u + 12 * x + 4 * d, R);
            const D* e = Es + 9 * (x + st(d)) + 3 * d;
            for (int a = 0; a < 3; a++)
              E[9 * x + 3 * d + a] =
                  .5 * (Es[9 * x + 3 * d + a] + R[a][0] * e[0] + R[a][1] * e[1] + R[a][2] * e[2]);
          }
      }
}
// centred covariant slopes of Q: dQ[x][i][6]
void slopes(const D* Q, const D* u, D* dQ) {
  memset(dQ, 0, 144 * (long)NX * NY * NZ);
#pragma omp parallel for schedule(static)
  for (int i = 1; i < NX - 1; i++)
    for (int j = 1; j < NY - 1; j++)
      for (int k = 1; k < NZ - 1; k++) {
        long x = ID(i, j, k);
        for (int d = 0; d < 3; d++) {
          D R[3][3], p[6], q[6];
          long s = st(d);
          rot(u + 12 * x + 4 * d, R);
          trans(R, Q + 6 * (x + s), p, 0);
          rot(u + 12 * (x - s) + 4 * d, R);
          trans(R, Q + 6 * (x - s), q, 1);
          for (int a = 0; a < 6; a++)
            dQ[18 * x + 6 * d + a] = (p[a] - q[a]) / (2 * H);
        }
      }
}
// ---- additions of B453 ----
// free faces: the outer layer is a copy of the next one, links that leave a face are 1: no slope
// and no field across the face
void freewall(D* Q, D* u, D* V, D* E) {
  int N[3] = {NX, NY, NZ};
  for (int f = 0; f < 3; f++) {
    int g = (f + 1) % 3, h = (f + 2) % 3;
    for (int side = 0; side < 2; side++) {
#pragma omp parallel for schedule(static)
      for (int a = 0; a < N[g]; a++)
        for (int b = 0; b < N[h]; b++) {
          int c[3];
          c[g] = a;
          c[h] = b;
          c[f] = side ? N[f] - 1 : 0;
          long x = ID(c[0], c[1], c[2]);
          c[f] = side ? N[f] - 2 : 1;
          long y = ID(c[0], c[1], c[2]);
          for (int m = 0; m < 6; m++) {
            Q[6 * x + m] = Q[6 * y + m];
            V[6 * x + m] = 0;
          }
          long l = side ? y : x;
          for (int m = 0; m < 4; m++)
            u[12 * l + 4 * f + m] = (m == 0);
          for (int m = 0; m < 3; m++)
            E[9 * l + 3 * f + m] = 0;
          int t[2] = {g, h};
          for (int q = 0; q < 2; q++) {
            for (int m = 0; m < 4; m++)
              u[12 * x + 4 * t[q] + m] = u[12 * y + 4 * t[q] + m];
            for (int m = 0; m < 3; m++)
              E[9 * x + 3 * t[q] + m] = 0;
          }
        }
    }
  }
}
// n leapfrog steps; fr: friction per site or NULL; mask: 0 = held site or NULL; freef: free faces;
// arrest: stop when the energy rises. Returns the energy taken by friction.
D evolve(D* Q, D* u, D* V, D* E, const D* fr, const D* mask, D dt, int n, int freef, int arrest,
         D* last) {
  long m = (long)NX * NY * NZ;
  D loss = 0, o[5], e0 = 1e300;
  for (int s = 0; s < n; s++) {
    kick(Q, u, V, E, (s || arrest) ? dt : .5 * dt);
    if (mask) {
#pragma omp parallel for
      for (long x = 0; x < m; x++)
        if (mask[x] == 0) {
          for (int a = 0; a < 6; a++)
            V[6 * x + a] = 0;
          for (int a = 0; a < 9; a++)
            E[9 * x + a] = 0;
        }
    }
    if (fr) {
      D l = 0;
#pragma omp parallel for reduction(+ : l)
      for (long x = 0; x < m; x++)
        if (fr[x] > 0) {
          D f = exp(-fr[x] * dt), t = KAP * tr2(V + 6 * x);
          for (int a = 0; a < 9; a++)
            t += 2 * C4 * E[9 * x + a] * E[9 * x + a];
          l += (1 - f * f) * t;
          for (int a = 0; a < 6; a++)
            V[6 * x + a] *= f;
          for (int a = 0; a < 9; a++)
            E[9 * x + a] *= f;
        }
      loss += l * H * H * H;
    }
    drift(Q, u, V, E, dt);
    if (freef)
      freewall(Q, u, V, E);
    if (arrest) {
      energy(Q, u, V, E, o, NULL);
      D e = o[0] + o[1] + o[2];
      if (e > e0) {
        memset(V, 0, 48 * m);
        memset(E, 0, 72 * m);
      }
      e0 = e;
    }
  }
  if (!arrest)
    kick(Q, u, V, E, .5 * dt);
  if (last)
    *last = e0;
  return loss;
}

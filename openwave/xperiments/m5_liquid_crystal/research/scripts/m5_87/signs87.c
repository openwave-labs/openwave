/* signs87.c - free signs of the steps of a charge, and waves without spin that feel them

   State.  On each link of a periodic box of L^4 cells (L even) a sign s = +1 or -1: which of the two turns of the
   double cover belongs to the step.  The field itself (an axis, a tensor) does not say which, so both count alike:
   no price, no preferred face.
   Waves.  One number for each cell.  One step forth has s/2, the step back -s/2 (kind '-', a closed line counts -1)
   or the same sign (kind '+', a closed line counts +1).
     '-'  D = the steps;  a sublattice of even cells is joined to the odd one by T, det D = (det T)^2.  The weight of
          W such waves is (det T)^(2 W).
     '+'  K = m^2 + 8 - the steps x 2;  the weight of W complex waves of this kind is det K^(-W).
   The sum over all signs is made link by link (Metropolis for '-', heat bath for '+', exact change of the determinant, the inverse is kept and
   made anew by the caller), and the sign of the box in each direction is summed as well.
   Nothing in this file knows of a spin.

   int sweep_minus(G, N, s, e, o, c, F, fb, order, nl, W, dl)     G = T^-1, N = L^4/2
   int sweep_plus (G, V, s, x, y, F, fb, order, nl, W, dl)        G = K^-1, V = L^4
   F: signs of the faces; fb: the six faces of each link; dl: change of ln|det T| or of ln det K                      */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static uint64_t q[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t next(void) { /* xoshiro256++ */
  uint64_t r = rotl(q[0] + q[3], 23) + q[0], t = q[1] << 17;
  q[2] ^= q[0]; q[3] ^= q[1]; q[1] ^= q[2]; q[0] ^= q[3]; q[2] ^= t; q[3] = rotl(q[3], 45);
  return r;
}
static inline double U(void) { return (next() >> 11) * 0x1.0p-53; }
void seed(uint64_t x) { /* splitmix64 */
  for (int i = 0; i < 4; i++) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; q[i] = z ^ (z >> 31);
  }
}
static void flip(int l, signed char *s, signed char *F, const int *fb) {
  s[l] = -s[l];
  for (int k = 0; k < 6; k++) F[fb[6 * l + k]] = -F[fb[6 * l + k]];
}

int sweep_minus(double *restrict G, int N, signed char *s, const int *e, const int *o, const double *c, signed char *F,
                const int *fb, const int *order, int nl, double W, double *dl) {
  int taken = 0;
  double *col = malloc(8 * (size_t)N), *row = malloc(8 * (size_t)N);
  for (int k = 0; k < nl; k++) {
    int l = order[k], E = e[l], O = o[l];
    double t = c[l] * s[l], r = 1 - 2 * t * G[(size_t)O * N + E]; /* T(E,O) goes from t to -t */
    double a = log(fabs(r) + 1e-300);
    if (2 * W * a < 0 && log(U()) >= 2 * W * a) continue;
    taken++; *dl += a;
    double f = 2 * t / r, *ro = G + (size_t)O * N;
    for (int j = 0; j < N; j++) row[j] = ro[j] * f;
    for (int i = 0; i < N; i++) col[i] = G[(size_t)i * N + E];
    for (int i = 0; i < N; i++) { double x = col[i], *g = G + (size_t)i * N; for (int j = 0; j < N; j++) g[j] += x * row[j]; }
    flip(l, s, F, fb);
  }
  free(col); free(row);
  return taken;
}

int sweep_plus(double *restrict G, int V, signed char *s, const int *x, const int *y, signed char *F, const int *fb,
               const int *order, int nl, double W, double *dl) {
  int taken = 0;
  double *gx = malloc(8 * (size_t)V), *gy = malloc(8 * (size_t)V);
  for (int k = 0; k < nl; k++) {
    int l = order[k], a = x[l], b = y[l];
    double d = 2.0 * s[l]; /* K(a,b) = K(b,a) = -s goes to +s: change d on both */
    double A = G[(size_t)a * V + a], B = G[(size_t)b * V + b], C = G[(size_t)a * V + b];
    double u = 1 + d * C, det = u * u - d * d * A * B, p = -W * log(det);
    if (!(det > 0) || U() * (1 + exp(-p)) >= 1) continue; /* heat bath: nearly every change would be taken otherwise, and
                                                             four changes round a face leave its sign as it was */
    taken++; *dl += log(det);
    for (int i = 0; i < V; i++) { gx[i] = G[(size_t)a * V + i]; gy[i] = G[(size_t)b * V + i]; }
    /* (K + d(ab^T + ba^T))^-1 = G - d [gx gy] M^-1 [gy gx]^T, M = [[1 + dC, dB], [dA, 1 + dC]] */
    double w = d / det, aa = -w * d * B, bb = -w * d * A, ab = w * u;
    for (int i = 0; i < V; i++) {
      double p1 = aa * gx[i] + ab * gy[i], p2 = ab * gx[i] + bb * gy[i], *g = G + (size_t)i * V;
      for (int j = 0; j < V; j++) g[j] -= p1 * gx[j] + p2 * gy[j];
    }
    flip(l, s, F, fb);
  }
  free(gx); free(gy);
  return taken;
}

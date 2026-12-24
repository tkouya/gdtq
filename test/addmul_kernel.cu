/* SPDX-License-Identifier: BSD-3-Clause */
/* addmul_kernel.cu -- gdtq 0.0.5-dev: the machine-proved addition / multiplication on
 * the GPU must agree BIT FOR BIT with the same generated networks on the host
 * (inc/dtq_proved.h, generated from the Rocq definitions; identical to dtq's
 * include/qd/dtq_proved.h).  For all six classes and for operator+, fast_add,
 * operator-, operator* and operator/ (gtd/gqd: dtq_divsqrt.h divk; gts/gqs: K digits by the
 * class FMA of ref_float_fma.h + renorm_kp1 K of (q, 0)), on random normalized inputs (|a_{i+1}| <= ulp(a_i)/2) with
 * heavy cancellation.  Exit code 0 iff no difference.
 *
 * build: nvcc -arch=sm_XX -Xcompiler -ffp-contract=off -I../inc addmul_kernel.cu -o addmul
 */
#ifndef __NV_NO_VECTOR_DEPRECATION_DIAG
#define __NV_NO_VECTOR_DEPRECATION_DIAG
#endif
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <random>
#include <vector>

#include "cuda_header.cu"
#include "gqd.cu"
#include "gqs.cu"
#include "dtq_divsqrt.h"
#include "ref_float_fma.h"   /* host reference of the float-class FMA (= dtq) */

#define NE 200000
#define BLOCK 128

template <class R, class S>
__global__ void k_op(const R *a, const R *b, R *z, int op, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (op == 0) z[i] = a[i] + b[i];
  else if (op == 1) z[i] = fast_add(a[i], b[i]);
  else if (op == 2) z[i] = a[i] - b[i];
  else if (op == 3) z[i] = a[i] * b[i];
  else if (op == 4) z[i] = a[i] / b[i];
  else if (op == 5) z[i] = a[i] + ((const S *)&b[i])[0];   /* class + scalar */
  else if (op == 6) z[i] = a[i] * ((const S *)&b[i])[0];   /* class * scalar */
  else if (op == 7) z[i] = sqr(a[i]);
  else z[i] = a[i] / ((const S *)&b[i])[0];               /* class / scalar */
}

template <class T, int K> static void host_op(const T *a, const T *b0, T *z, int op) {
  T nb[K], bp[K];
  const T *b = b0;
  for (int i = 0; i < K; i++) bp[i] = (i == 0) ? b0[0] : (T)0;   /* scalar promoted: (b0, 0, ..) */
  if (op == 5) { op = 0; b = bp; }
  else if (op == 6) { op = 3; b = bp; }
  else if (op == 7) { op = 3; b = a; }
  else if (op == 8 && K == 2) {      /* gdd/gds / scalar: two digits (rocq/DivDWQ2.v), full DW FMA on (b0, 0) */
    T q1 = a[0] / b0[0], mq[2] = {-q1, (T)0}, r[2];
    dtq_proved::fma2<T>(bp, mq, a, r);
    T q2 = (r[0] + r[1]) / b0[0], e;
    T s = q1 + q2; e = q2 - (s - q1);            /* quick_two_sum */
    z[0] = s; z[1] = e; return;
  }
  else if (op == 8) { op = 4; b = bp; }
  for (int i = 0; i < K; i++) nb[i] = -b[i];
  switch (op) {
  case 0: if (K == 2) dtq_proved::acc_add2<T>(a, b, z); else if (K == 3) dtq_proved::acc_add3<T>(a, b, z); else dtq_proved::acc_add4<T>(a, b, z); break;
  case 1: if (K == 2) dtq_proved::fast_add2<T>(a, b, z); else if (K == 3) dtq_proved::fast_add3<T>(a, b, z); else dtq_proved::fast_add4<T>(a, b, z); break;
  case 2: if (K == 2) dtq_proved::acc_add2<T>(a, nb, z); else if (K == 3) dtq_proved::acc_add3<T>(a, nb, z); else dtq_proved::acc_add4<T>(a, nb, z); break;
  case 3: if (K == 2) dtq_proved::mul2<T>(a, b, z); else if (K == 3) dtq_proved::mul3<T>(a, b, z); else dtq_proved::mul4<T>(a, b, z); break;
  default:
    if (sizeof(T) == 8) { dtq_proved::divk<T, K>(a, b, z); break; }
    { /* float classes: K digits by the class FMA, then K-1 TwoSum sweeps (dtq ts/qs fma_div) */
      T q[K];
      if (K == 3) { reff::ts_real A(a[0], a[1], a[2]), B(b[0], b[1], b[2]), r = A;
        for (int i = 0; i < 3; i++) { q[i] = r[0] / B[0]; if (i < 2) r = reff::tw_fma(B, -q[i], r); } }
      else { reff::qs_real A(a[0], a[1], a[2], a[3]), B(b[0], b[1], b[2], b[3]), r = A;
        for (int i = 0; i < 4; i++) { q[i] = r[0] / B[0]; if (i < 3) r = reff::qw_fma(B, -q[i], r); } }
      T v[K + 1];                   /* rocq/DivTWS.v, DivQWS.v: renorm_kp1 K [q_0; ...; q_{K-1}; 0] */
      for (int i = 0; i < K; i++) v[i] = q[i];
      v[K] = 0;
      dtq_proved::renorm_kp1<T, K>(v, z);
    }
    break;
  }
}

static std::mt19937_64 rng(20261223);
static double uni() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); }
template <class T> static double ulp(T x, int prec) {
  if (x == 0) return 0.0;
  return ldexp(1.0, ilogb((double)x) - (prec - 1));
}
template <class T, int K> static void rnd(T *w, double lead, int prec) {
  w[0] = (T)lead;
  for (int i = 1; i < K; i++) {
    double h = ulp<T>(w[i - 1], prec) / 2;
    T x = (T)(h * uni());
    if (uni() < 0.05) x = (T)h;
    w[i] = (uni() < 0.5) ? -x : x;
    if (uni() < 0.03) w[i] = 0;
  }
}

/* R = CUDA vector type (double2 ... float4), T = word type, K = words */
template <class R, class T, int K>
static long run(const char *name, int prec, int elo, int ehi, int nop = 4) {
  std::vector<R> a(NE), b(NE), z(NE);
  for (int i = 0; i < NE; i++) {
    T *pa = (T *)&a[i], *pb = (T *)&b[i];
    double m = (1.0 + uni()) * (uni() < 0.5 ? 1 : -1);
    double la = ldexp(m, elo + (int)((ehi - elo + 1) * uni()));
    rnd<T, K>(pa, la, prec);
    double r = uni();
    if (r < 0.3) {
      double b0 = -(double)pa[0];
      if (r < 0.15) b0 += (uni() < 0.5 ? 1 : -1) * ulp<T>((T)b0, prec) * (1 + (int)(4 * uni()));
      rnd<T, K>(pb, b0, prec);
    } else {
      double mb = (1.0 + uni()) * (uni() < 0.5 ? 1 : -1);
      rnd<T, K>(pb, ldexp(mb, elo + (int)((ehi - elo + 1) * uni())), prec);
    }
  }
  R *da, *db, *dz;
  cudaMalloc(&da, NE * sizeof(R)); cudaMalloc(&db, NE * sizeof(R)); cudaMalloc(&dz, NE * sizeof(R));
  cudaMemcpy(da, a.data(), NE * sizeof(R), cudaMemcpyHostToDevice);
  cudaMemcpy(db, b.data(), NE * sizeof(R), cudaMemcpyHostToDevice);
  long diff = 0;
  static const char *opn[9] = {"a+b", "fast_add", "a-b", "a*b", "a/b", "a+scalar", "a*scalar", "sqr(a)", "a/scalar"};
  for (int op = 0; op < nop; op++) {
    if (K == 2 && op >= 4 && op <= 7) continue;   /* gdd/gds: class division and QD-style scalar ops */
    k_op<R, T><<<(NE + BLOCK - 1) / BLOCK, BLOCK>>>(da, db, dz, op, NE);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { printf("CUDA error %s\n", cudaGetErrorString(err)); return 1; }
    cudaMemcpy(z.data(), dz, NE * sizeof(R), cudaMemcpyDeviceToHost);
    long d = 0;
    for (int i = 0; i < NE; i++) {
      T h[K];
      host_op<T, K>((const T *)&a[i], (const T *)&b[i], h, op);
      const T *g = (const T *)&z[i];
      for (int k = 0; k < K; k++)
        if (memcmp(&h[k], &g[k], sizeof(T)) != 0 && !(h[k] == 0 && g[k] == 0)) {   /* +0 == -0: the proofs model reals */
          if (d < 3 && getenv("ADDMUL_DEBUG")) { printf("  case %d word %d: host", i, k); for (int j = 0; j < K; j++) printf(" %a", (double)h[j]);
            printf("  gpu"); for (int j = 0; j < K; j++) printf(" %a", (double)g[j]); printf("\n"); }
          d++; break; }
    }
    printf("%-9s %-9s %d cases, %ld differ from the host\n", name, opn[op], NE, d);
    diff += d;
  }
  cudaFree(da); cudaFree(db); cudaFree(dz);
  return diff;
}

int main() {
  long d = 0;
  d += run<gdd_real, double, 2>("gdd_real", 53, -20, 20, 9);
  d += run<gtd_real, double, 3>("gtd_real", 53, -20, 20, 9);
  d += run<gqd_real, double, 4>("gqd_real", 53, -20, 20, 9);
  d += run<gds_real, float, 2>("gds_real", 24, 0, 20, 9);
  d += run<gts_real, float, 3>("gts_real", 24, 10, 20, 9);
  d += run<gqs_real, float, 4>("gqs_real", 24, 20, 30, 9);
  printf("%s\n", d ? "FAIL" : "all bitwise identical to the host (dtq_proved.h)");
  return d ? 1 : 0;
}

/* SPDX-License-Identifier: BSD-3-Clause */
/* ball_kernel.cu -- gdtq 0.0.5-dev (test use): the ball operations of inc/gdtq_ball.cuh
 * (+, -, *; midpoint by the machine-proved networks, radius rounded upward) must agree
 * BIT FOR BIT, midpoint and radius, with the same kernels on the host
 * (inc/dtq_ball_core.h, identical to dtq's include/qd/dtq_ball_core.h).
 * Random normalized midpoints with cancellation, random radii (some 0, some Inf).
 * Exit code 0 iff no difference.
 *
 * build: nvcc -arch=sm_XX -Xcompiler -ffp-contract=off -I../inc ball_kernel.cu -o balltest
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
#include "gdtq_ball.cuh"

#define NE 200000
#define BLOCK 128

template <class R>
__global__ void k_ball(const gball<R> *a, const gball<R> *b, gball<R> *z, int op, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (op == 0) z[i] = a[i] + b[i];
  else if (op == 1) z[i] = a[i] - b[i];
  else if (op == 2) z[i] = a[i] * b[i];
  else if (op == 3) z[i] = a[i] / b[i];
  else z[i] = sqrt(a[i]);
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


template <class R, class T, int K>
static long run(const char *name, int prec, int elo, int ehi) {
  typedef gball<R> B;
  std::vector<B> a(NE), b(NE), z(NE);
  for (int i = 0; i < NE; i++) {
    T *pa = (T *)&a[i].m, *pb = (T *)&b[i].m;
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
    for (B *x : {&a[i], &b[i]}) {
      double q = uni();
      T lead = ((T *)&x->m)[0];
      x->r = (q < 0.3) ? (T)0 : (q < 0.001 + 0.3) ? (T)INFINITY
           : (T)(fabs((double)lead) * ldexp(uni(), -(int)(K * prec * uni())));
    }
  }
  B *da, *db, *dz;
  cudaMalloc(&da, NE * sizeof(B)); cudaMalloc(&db, NE * sizeof(B)); cudaMalloc(&dz, NE * sizeof(B));
  cudaMemcpy(da, a.data(), NE * sizeof(B), cudaMemcpyHostToDevice);
  cudaMemcpy(db, b.data(), NE * sizeof(B), cudaMemcpyHostToDevice);
  long diff = 0;
  static const char *opn[5] = {"x+y", "x-y", "x*y", "x/y", "sqrt"};
  for (int op = 0; op < 5; op++) {
    k_ball<R><<<(NE + BLOCK - 1) / BLOCK, BLOCK>>>(da, db, dz, op, NE);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { printf("CUDA error %s\n", cudaGetErrorString(err)); return 1; }
    cudaMemcpy(z.data(), dz, NE * sizeof(B), cudaMemcpyDeviceToHost);
    long d = 0;
    for (int i = 0; i < NE; i++) {
      T hm[K], hr;
      const T *am = (const T *)&a[i].m, *bm = (const T *)&b[i].m;
      if (op == 0) dtq_ball::ball_add<T, K>(am, a[i].r, bm, b[i].r, hm, hr);
      else if (op == 1) dtq_ball::ball_sub<T, K>(am, a[i].r, bm, b[i].r, hm, hr);
      else if (op == 2) dtq_ball::ball_mul<T, K>(am, a[i].r, bm, b[i].r, hm, hr);
      else if (op == 3) dtq_ball::ball_div<T, K>(am, a[i].r, bm, b[i].r, hm, hr);
      else dtq_ball::ball_sqrt<T, K>(am, a[i].r, hm, hr);
      const T *g = (const T *)&z[i].m;
      bool bad = memcmp(&hr, &z[i].r, sizeof(T)) != 0;
      for (int k = 0; k < K; k++) if (memcmp(&hm[k], &g[k], sizeof(T)) != 0 && !(hm[k] != hm[k] && g[k] != g[k])) bad = true;   /* NaN == NaN (invalid sqrt: radius +Inf) */
      if (bad) d++;
    }
    printf("%-9s %-4s %d cases, %ld differ from the host\n", name, opn[op], NE, d);
    diff += d;
  }
  cudaFree(da); cudaFree(db); cudaFree(dz);
  return diff;
}

int main() {
  long d = 0;
  d += run<gdd_real, double, 2>("gdd_ball", 53, -20, 20);
  d += run<gtd_real, double, 3>("gtd_ball", 53, -20, 20);
  d += run<gqd_real, double, 4>("gqd_ball", 53, -20, 20);
  d += run<gds_real, float, 2>("gds_ball", 24, 0, 20);
  d += run<gts_real, float, 3>("gts_ball", 24, 10, 20);
  d += run<gqs_real, float, 4>("gqs_ball", 24, 20, 30);
  printf("%s\n", d ? "FAIL" : "all bitwise identical to the host (dtq_ball_core.h)");
  return d ? 1 : 0;
}

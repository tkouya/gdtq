/* dtq_divsqrt.h -- branch-free DW/TW/QW division and square root whose error bounds are
   machine-proved in Rocq/Flocq (bf_lean/rocq).  Hand-written COMPOSITION of the generated
   kernels of dtq_proved.h, following the Rocq definitions line by line:

   division  (DivDW.v / DivTW.v / DivQW.v; source: acs2026-08 divsqrt.hpp mc_div<B,K,1>)
       r = a;  for i = 0..K-1:  q_i = RN(r_0 / b_0);  r = FMA(b, (-q_i, 0, ..., 0), r)
       q_K = RN(r_0 / b_0);  z = renorm_kp1(q_0, ..., q_K)   (K TwoSum sweeps, keep K)
       proved: |z - a/b| <= 26u^2, 77u^3, 310u^4 |a/b| (prec >= 6, 8, 8); output premise H
   square root (SqrtDW.v / SqrtTW.v / SqrtQW.v; source: mc_sqrt<B,K,1>)
       r = (RN(1/RN(sqrt(a_0))), 0, ..);  h = a/2;  m times:  sq = mul(r, r);
       e = FMA(-h, sq, (1/2, 0, ..));  r = FMA(r, e, r)        (m = 2 for K = 2, 3; 3 for K = 4)
       z = mul(a, r)
       proved: |z - sqrt(a)| <= 31u^2, 110u^3, 545u^4 sqrt(a); output premise H (DW),
       premise U (TW), |z_i| <= 2u^i |z_0| (QW)
   mul is the DW mul / ORIGINAL TW and QW multiplications (mul2, mulo3, mulo4), as in the proofs.

   Assumptions of the theorems: inputs premise U (|a_{i+1}| <= u|a_i|), a_0 > 0 for sqrt,
   b_0 != 0, no underflow of the quotients and intermediate products, no overflow.
   The division and sqrt must be IEEE round-to-nearest: on CUDA keep the defaults
   -prec-div=true -prec-sqrt=true (no --use_fast_math).
*/
#ifndef DTQ_DIVSQRT_H
#define DTQ_DIVSQRT_H

#if defined(__CUDACC__)
# include "dtq_proved.h"
#else
# include <qd/dtq_proved.h>
# include <cmath>
#endif

#ifndef DTQ_PV_UNROLL
# if defined(__CUDACC__) || defined(__clang__)
#  define DTQ_PV_UNROLL _Pragma("unroll")
# elif defined(__GNUC__)
#  define DTQ_PV_UNROLL _Pragma("GCC unroll 8")
# else
#  define DTQ_PV_UNROLL
# endif
#endif

namespace dtq_proved {

#if defined(__CUDACC__)
DTQ_PV_INLINE double pv_sqrt(double x) { return sqrt(x); }
DTQ_PV_INLINE float pv_sqrt(float x) { return sqrtf(x); }
#else
DTQ_PV_INLINE double pv_sqrt(double x) { return std::sqrt(x); }
DTQ_PV_INLINE float pv_sqrt(float x) { return std::sqrt(x); }
#endif

template <class T, int K> struct ds_ops;
template <class T> struct ds_ops<T, 2> {
  static DTQ_PV_INLINE void fmad(const T *a, T q, const T *c, T *z) { fmad2<T>(a, q, c, z); }
  static DTQ_PV_INLINE void fma(const T *a, const T *b, const T *c, T *z) { fma2<T>(a, b, c, z); }
  static DTQ_PV_INLINE void mul(const T *a, const T *b, T *z) { mul2<T>(a, b, z); }
  static const int newton = 2;
};
template <class T> struct ds_ops<T, 3> {
  static DTQ_PV_INLINE void fmad(const T *a, T q, const T *c, T *z) { fmad3<T>(a, q, c, z); }
  static DTQ_PV_INLINE void fma(const T *a, const T *b, const T *c, T *z) { fma3<T>(a, b, c, z); }
  static DTQ_PV_INLINE void mul(const T *a, const T *b, T *z) { mulo3<T>(a, b, z); }
  static const int newton = 2;
};
template <class T> struct ds_ops<T, 4> {
  static DTQ_PV_INLINE void fmad(const T *a, T q, const T *c, T *z) { fmad4<T>(a, q, c, z); }
  static DTQ_PV_INLINE void fma(const T *a, const T *b, const T *c, T *z) { fma4<T>(a, b, c, z); }
  static DTQ_PV_INLINE void mul(const T *a, const T *b, T *z) { mulo4<T>(a, b, z); }
  static const int newton = 3;
};

/* renorm_kp1 (DivRenorm.v): K bottom-up TwoSum sweeps over K+1 words, keep the first K */
template <class T, int K> DTQ_PV_INLINE void renorm_kp1(T *v, T *z) {
  DTQ_PV_UNROLL
  for (int p = 0; p < K; p++) {
    DTQ_PV_UNROLL
    for (int i = K - 1; i >= 0; i--) { T e; v[i] = two_sum<T>(v[i], v[i + 1], e); v[i + 1] = e; }
  }
  DTQ_PV_UNROLL
  for (int i = 0; i < K; i++) z[i] = v[i];
}

/* thresholds of the no-underflow hypotheses of the proofs: 2^(emin + n*prec - 1), with
   Flocq's emin = -1074 (double), -149 (float).  A computed value v satisfies
   "v = 0 or thr <= |v|" if RN(|v|) > thr (RN is monotone and thr is a float) or v is an
   exact zero; the check below is that sufficient condition. */
template <class T> struct ds_lim;
template <> struct ds_lim<double> {
  static DTQ_PV_INLINE double t(int n) { return n == 1 ? 0x1p-1022 : n == 2 ? 0x1p-969 : n == 3 ? 0x1p-916 : 0x1p-863; } };
template <> struct ds_lim<float> {
  static DTQ_PV_INLINE float t(int n) { return n == 1 ? 0x1p-126f : n == 2 ? 0x1p-102f : n == 3 ? 0x1p-78f : 0x1p-54f; } };
template <class T> DTQ_PV_INLINE bool ds_ok(T v, int n) {   /* v is an exact zero or |v| > thr */
  const T a = v < T(0) ? -v : v;
  return (a == T(0)) | (a > ds_lim<T>::t(n));
}
template <class T> DTQ_PV_INLINE bool ds_okp(T x, T y, int n) { return ds_ok<T>(pv_mul(x, y), n) | (x == T(0)) | (y == T(0)); }
/* the product hypotheses of one FMA/mul with operands x, y (SqrtTW/QW.v NP / NStep):
   x0*y0 against 2^(emin+K*prec-1), x_i*y_j with 1 <= i+j <= K-2 against 2^(emin+2prec-1) */
template <class T, int K> DTQ_PV_INLINE bool ds_okNP(const T *x, const T *y) {
  bool ok = ds_okp<T>(x[0], y[0], K);
  for (int i = 0; i < K - 1; i++)
    for (int j = 0; i + j <= K - 2; j++)
      if (i + j >= 1) ok &= ds_okp<T>(x[i], y[j], 2);
  return ok;
}

/* z = a / b.  ok is set to false if a no-underflow hypothesis of DivDW/TW/QW.v may fail:
   the digits q_i (Nq), the products b_0 q_i (Np, 2^(emin+K prec-1)) and b_j q_i for
   1 <= j <= K-2 (2^(emin+2prec-1)). */
template <class T, int K> DTQ_PV_INLINE void divk_chk(const T *a, const T *b, T *z, bool &ok) {
  T q[K + 1], r[K], s[K];
  ok = true;
  for (int i = 0; i < K; i++) r[i] = a[i];
  for (int i = 0; i < K; i++) {
    q[i] = r[0] / b[0];
    ok &= ds_ok<T>(q[i], 1) & ds_okp<T>(b[0], q[i], K);
    for (int j = 1; j <= K - 2; j++) ok &= ds_okp<T>(b[j], q[i], 2);
    ds_ops<T, K>::fmad(b, -q[i], r, s);
    for (int j = 0; j < K; j++) r[j] = s[j];
  }
  q[K] = r[0] / b[0];
  ok &= ds_ok<T>(q[K], 1);
  renorm_kp1<T, K>(q, z);
}
template <class T, int K> DTQ_PV_INLINE void divk(const T *a, const T *b, T *z) { bool ok; divk_chk<T, K>(a, b, z, ok); }

/* z = sqrt(a), a_0 > 0.  ok: the no-underflow hypotheses of SqrtDW/TW/QW.v (Ns, Ni, the
   products of every Newton step and of the final multiplication). */
template <class T, int K> DTQ_PV_INLINE void sqrtk_chk(const T *a, T *z, bool &ok) {
  const T half = T(0.5);
  T r[K], nh[K], hf[K], sq[K], e[K], t[K];
  const T s0 = pv_sqrt(a[0]);
  r[0] = T(1) / s0;
  ok = ds_ok<T>(s0, 1) & ds_ok<T>(r[0], 1) & (s0 != T(0));
  for (int i = 1; i < K; i++) r[i] = T(0);
  for (int i = 0; i < K; i++) { nh[i] = -pv_mul(a[i], half); hf[i] = T(0); }   /* -a/2, exact */
  hf[0] = half;
  for (int it = 0; it < ds_ops<T, K>::newton; it++) {
    ok &= ds_okNP<T, K>(r, r);
    ds_ops<T, K>::mul(r, r, sq);
    ok &= ds_okNP<T, K>(nh, sq);
    ds_ops<T, K>::fma(nh, sq, hf, e);
    ok &= ds_okNP<T, K>(r, e);
    ds_ops<T, K>::fma(r, e, r, t);
    for (int i = 0; i < K; i++) r[i] = t[i];
  }
  ok &= ds_okNP<T, K>(a, r);
  ds_ops<T, K>::mul(a, r, z);
}
template <class T, int K> DTQ_PV_INLINE void sqrtk(const T *a, T *z) { bool ok; sqrtk_chk<T, K>(a, z, ok); }

template <class T> DTQ_PV_INLINE void div2(const T *a, const T *b, T *z) { divk<T, 2>(a, b, z); }
template <class T> DTQ_PV_INLINE void div3(const T *a, const T *b, T *z) { divk<T, 3>(a, b, z); }
template <class T> DTQ_PV_INLINE void div4(const T *a, const T *b, T *z) { divk<T, 4>(a, b, z); }
template <class T> DTQ_PV_INLINE void sqrt2(const T *a, T *z) { sqrtk<T, 2>(a, z); }
template <class T> DTQ_PV_INLINE void sqrt3(const T *a, T *z) { sqrtk<T, 3>(a, z); }
template <class T> DTQ_PV_INLINE void sqrt4(const T *a, T *z) { sqrtk<T, 4>(a, z); }

} /* namespace dtq_proved */
#endif /* DTQ_DIVSQRT_H */

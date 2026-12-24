/* dtq_mixed.h -- division of a multi-word number by a double / float (or a double-word) with the
   zero words of the promoted divisor folded away.

   Each routine is the class division of a / X(b) (X = the multi-word class, b padded with zeros)
   with the remainder FMAs replaced by the generated kernels fma{K}_x{M}q of dtq_proved.h, which
   compute bit for bit what the full FMA computes when the divisor has only M nonzero words.  So
   every routine here is an instance of the proved division of the full class:
     dd / double, ds / float : DivDWQ2.v (the ds_real::fma_div scheme, 2 digits), 28 u^2
     td, qd / (double or dd_real) : DivTW.v / DivQW.v (K+1 digits + renorm_kp1 K), 77 u^3 / 310 u^4
     ts, qs / float : DivTWS.v / DivQWS.v (K digits + K TwoSum sweeps), 114 u^3 / 437 u^4
   The tests (tests/mixed_test.cpp) check bit for bit equality with the promoted division. */
#ifndef DTQ_MIXED_H
#define DTQ_MIXED_H

#ifdef __CUDACC__
# include "dtq_proved.h"
#else
# include <qd/dtq_proved.h>
#endif

namespace dtq_mixed {

/* remainder update r <- b*(-q) + r, b with M nonzero words, K words */
template <class T, int K, int M> struct rem;
#define DTQ_MIXED_REM(K, M) \
  template <class T> struct rem<T, K, M> { \
    static DTQ_PV_INLINE void f(const T *b, T q, const T *r, T *z) { \
      const T mq = -q; dtq_proved::fma##K##_x##M##q<T>(b, &mq, r, z); } };
DTQ_MIXED_REM(2, 1)
DTQ_MIXED_REM(3, 1) DTQ_MIXED_REM(3, 2)
DTQ_MIXED_REM(4, 1) DTQ_MIXED_REM(4, 2)
#undef DTQ_MIXED_REM

/* td/qd style (DivTW.v / DivQW.v): K+1 digits, then renorm_kp1 K (K bottom-up TwoSum sweeps) */
template <class T, int K, int M> DTQ_PV_INLINE void div_kp1(const T *a, const T *b, T *z) {
  T r[K], t[K], q[K + 1];
  for (int i = 0; i < K; i++) r[i] = a[i];
  for (int i = 0; i < K; i++) {
    q[i] = r[0] / b[0];
    rem<T, K, M>::f(b, q[i], r, t);
    for (int j = 0; j < K; j++) r[j] = t[j];
  }
  q[K] = r[0] / b[0];
  for (int p = 0; p < K; p++)
    for (int i = K - 1; i >= 0; i--) { T e; q[i] = dtq_proved::two_sum<T>(q[i], q[i + 1], e); q[i + 1] = e; }
  for (int i = 0; i < K; i++) z[i] = q[i];
}

/* ts/qs style (DivTWS.v / DivQWS.v): K digits, then K bottom-up TwoSum sweeps over (q_0..q_{K-1}) */
template <class T, int K> DTQ_PV_INLINE void div_k(const T *a, T b, T *z) {
  T r[K], t[K], q[K];
  for (int i = 0; i < K; i++) r[i] = a[i];
  for (int i = 0; i < K; i++) {
    q[i] = r[0] / b;
    if (i + 1 < K) {
      rem<T, K, 1>::f(&b, q[i], r, t);
      for (int j = 0; j < K; j++) r[j] = t[j];
    }
  }
  for (int p = 0; p < K; p++)
    for (int i = K - 2; i >= 0; i--) { T e; q[i] = dtq_proved::two_sum<T>(q[i], q[i + 1], e); q[i + 1] = e; }
  for (int i = 0; i < K; i++) z[i] = q[i];
}

} /* namespace dtq_mixed */
#endif /* DTQ_MIXED_H */

/*
 * dtq_ball_core.h -- ball arithmetic kernels for the proved multi-word operations
 *                    (dtq / gdtq 0.0.5-dev, TEST USE ONLY).
 *
 * A ball is (m, r): a K-word midpoint m = m[0] + ... + m[K-1] (premise H) and a
 * one-word radius r >= 0; it stands for every real x with |x - m| <= r.
 *
 *   add:  m_z = acc_addK(m_x, m_y)                         (dtq_proved.h)
 *         r_z = RU( RU(r_x + r_y) + RU(RU(c_add |z0|) + 0) )
 *   mul:  m_z = mulK(m_x, m_y)
 *         r_z = RU( RU(RU(a_x r_y) + RU(a_y r_x)) + RU(RU(r_x r_y) + RU(RU(c_mul |z0|) + d)) )
 *         with a_x >= |m_x| (computed by rounding upward)
 *
 * These are the radius formulas of rocq/BallCore.v (theorems ball_add and ball_mul);
 * c = (C + 1) u^K, where C u^K is the proved relative error bound of the operation
 * (add: 8, 48, 770; mul: 9, 36, 116 for K = 2, 3, 4) and |z| <= (1 + 2u)|z0|
 * (BallCore.words4_bound).  Every RU(.) below returns a value >= the exact RU(.),
 * so each radius is >= the radius of the theorem.
 *
 * Status of the guarantee (read before use):
 *   - add, K = 4 (add444): the radius formula is machine-checked (rocq/BallQW.v,
 *     theorem ball_add444; ties-to-even, p >= 10).
 *   - add, K = 2, 3 and mul, K = 2, 3, 4: the same theorem applied to the proved
 *     error bounds; the instantiation is NOT yet machine-checked.
 *   - mul: the absolute term d covers underflow of the partial products; this term
 *     is an engineering choice, not proved (the proved mul bounds assume no underflow).
 *   - overflow / NaN: the radius becomes +Inf.
 *   - the inputs must satisfy premise H (true for outputs of the proved operations).
 */
#ifndef DTQ_BALL_CORE_H
#define DTQ_BALL_CORE_H

#include <math.h>
#include <string.h>
#include "dtq_divsqrt.h"

namespace dtq_ball {

template <class T> struct base;
template <> struct base<double> {
  static constexpr int p = 53;
  /* absolute term for underflow in mul: 2^-1060 (>= 2^14 subnormal units) */
  DTQ_PV_INLINE static double d_mul() { return 0x1p-1060; }
  /* below 2^(emin + 2p) a product error may not be representable */
  DTQ_PV_INLINE static double tiny() { return 0x1p-916; }
};
template <> struct base<float> {
  static constexpr int p = 24;
  DTQ_PV_INLINE static float d_mul() { return 0x1p-135f; }
  DTQ_PV_INLINE static float tiny() { return 0x1p-78f; }
};

/* u^K (a power of two; exact) */
template <class T, int K> DTQ_PV_INLINE T uK();
template <> DTQ_PV_INLINE double uK<double, 1>() { return 0x1p-53; }
template <> DTQ_PV_INLINE double uK<double, 2>() { return 0x1p-106; }
template <> DTQ_PV_INLINE double uK<double, 3>() { return 0x1p-159; }
template <> DTQ_PV_INLINE double uK<double, 4>() { return 0x1p-212; }
template <> DTQ_PV_INLINE float uK<float, 1>() { return 0x1p-24f; }
template <> DTQ_PV_INLINE float uK<float, 2>() { return 0x1p-48f; }
template <> DTQ_PV_INLINE float uK<float, 3>() { return 0x1p-72f; }
template <> DTQ_PV_INLINE float uK<float, 4>() { return 0x1p-96f; }
template <int K> struct cst;
template <> struct cst<2> { static constexpr int add = 8,   mul = 9,   div = 26,  sqrt = 31;  };
template <> struct cst<3> { static constexpr int add = 48,  mul = 36,  div = 77,  sqrt = 110; };
template <> struct cst<4> { static constexpr int add = 770, mul = 116, div = 310, sqrt = 545; };

template <class T> DTQ_PV_INLINE bool finite_(T x) { return (x - x) == T(0); }   /* false for Inf and NaN */
DTQ_PV_INLINE double abs_(double x) { return fabs(x); }
DTQ_PV_INLINE float abs_(float x) { return fabsf(x); }

/* the next float above x when inc is true, for x >= 0 (Inf and NaN are returned
   unchanged).  Branch-free: the bit pattern of a nonnegative float is monotone,
   +0 -> min subnormal, max finite -> Inf. */
DTQ_PV_INLINE double up_if(double x, bool inc) {
  unsigned long long b; memcpy(&b, &x, sizeof b);
  b += (unsigned long long)(inc & (x < (double)INFINITY)); memcpy(&x, &b, sizeof b); return x;
}
DTQ_PV_INLINE float up_if(float x, bool inc) {
  unsigned int b; memcpy(&b, &x, sizeof b);
  b += (unsigned int)(inc & (x < (float)INFINITY)); memcpy(&x, &b, sizeof b); return x;
}
template <class T> DTQ_PV_INLINE T next_up(T x) { return up_if(x, true); }

/* Upper bounds of RU(a+b), RU(a*b) for nonnegative a, b.
   Default: the next float above the rounded-to-nearest result, always (succ(RN(x)) >= x
   for every x >= 0, subnormals included, so no underflow test is needed); this costs
   one ulp of the radius (relative 2^-53 / 2^-24) per step and has no branches.
   -DDTQ_BALL_TIGHT_RU: exact when the error term is zero (TwoSum / FMA error test). */
#ifndef DTQ_BALL_TIGHT_RU
template <class T> DTQ_PV_INLINE T ru_add(T a, T b) { return next_up(a + b); }
template <class T> DTQ_PV_INLINE T ru_mul(T a, T b) { return next_up(dtq_proved::pv_mul(a, b)); }
#else
template <class T> DTQ_PV_INLINE T ru_add(T a, T b) {
  T e;
  const T s = dtq_proved::two_sum<T>(a, b, e);
  return up_if(s, e > T(0));
}
template <class T> DTQ_PV_INLINE T ru_mul(T a, T b) {
  const T q = dtq_proved::pv_mul(a, b);
  const T e = DTQ_PV_FMA(a, b, -q);
  /* |q| < tiny: possible underflow, so always step up */
  return up_if(q, (e > T(0)) | (q < base<T>::tiny()));
}
#endif



/* lower bounds: down(x) <= x for x > 0 (previous float, bit decrement); for x <= 0 a
   negative number (callers only test the sign then).  pred(RN(t)) <= t for every t > 0. */
DTQ_PV_INLINE double down(double x) {
  unsigned long long b; memcpy(&b, &x, sizeof b); b -= 1ull; double y; memcpy(&y, &b, sizeof b);
  return x > 0.0 ? y : -1.0; }
DTQ_PV_INLINE float down(float x) {
  unsigned int b; memcpy(&b, &x, sizeof b); b -= 1u; float y; memcpy(&y, &b, sizeof b);
  return x > 0.0f ? y : -1.0f; }
template <class T> DTQ_PV_INLINE T rd_sub(T a, T b) { return down(a - b); }          /* <= a - b */
template <class T> DTQ_PV_INLINE T ru_div(T a, T b) { return next_up(a / b); }       /* >= a / b, a >= 0, b > 0 */
template <class T> DTQ_PV_INLINE T rd_sqrt(T a) { return down(dtq_proved::pv_sqrt(a)); }  /* <= sqrt(a) */

/* m_lo <= |m| for a K-word m: |m_0| - RU(|m_1| + ... + |m_{K-1}|), rounded down */
template <class T, int K> DTQ_PV_INLINE T abs_lower(const T *m) {
  T s = T(0);
  for (int i = 1; i < K; i++) s = ru_add(s, abs_(m[i]));
  return rd_sub(abs_(m[0]), s);
}

/* a_x >= |m_x| */
template <class T, int K> DTQ_PV_INLINE T abs_upper(const T *m) {
  T a = abs_(m[0]);
  for (int i = 1; i < K; i++) a = ru_add(a, abs_(m[i]));
  return a;
}

template <class T, int K> DTQ_PV_INLINE void acc_add(const T *a, const T *b, T *z);
template <> DTQ_PV_INLINE void acc_add<double, 2>(const double *a, const double *b, double *z) { dtq_proved::acc_add2<double>(a, b, z); }
template <> DTQ_PV_INLINE void acc_add<double, 3>(const double *a, const double *b, double *z) { dtq_proved::acc_add3<double>(a, b, z); }
template <> DTQ_PV_INLINE void acc_add<double, 4>(const double *a, const double *b, double *z) { dtq_proved::acc_add4<double>(a, b, z); }
template <> DTQ_PV_INLINE void acc_add<float, 2>(const float *a, const float *b, float *z) { dtq_proved::acc_add2<float>(a, b, z); }
template <> DTQ_PV_INLINE void acc_add<float, 3>(const float *a, const float *b, float *z) { dtq_proved::acc_add3<float>(a, b, z); }
template <> DTQ_PV_INLINE void acc_add<float, 4>(const float *a, const float *b, float *z) { dtq_proved::acc_add4<float>(a, b, z); }
template <class T, int K> DTQ_PV_INLINE void mul(const T *a, const T *b, T *z);
template <> DTQ_PV_INLINE void mul<double, 2>(const double *a, const double *b, double *z) { dtq_proved::mul2<double>(a, b, z); }
template <> DTQ_PV_INLINE void mul<double, 3>(const double *a, const double *b, double *z) { dtq_proved::mul3<double>(a, b, z); }
template <> DTQ_PV_INLINE void mul<double, 4>(const double *a, const double *b, double *z) { dtq_proved::mul4<double>(a, b, z); }
template <> DTQ_PV_INLINE void mul<float, 2>(const float *a, const float *b, float *z) { dtq_proved::mul2<float>(a, b, z); }
template <> DTQ_PV_INLINE void mul<float, 3>(const float *a, const float *b, float *z) { dtq_proved::mul3<float>(a, b, z); }
template <> DTQ_PV_INLINE void mul<float, 4>(const float *a, const float *b, float *z) { dtq_proved::mul4<float>(a, b, z); }

template <class T, int K> DTQ_PV_INLINE T fix_inf(const T *z, T r) {
  for (int i = 0; i < K; i++) if (!finite_(z[i])) return (T)INFINITY;
  return finite_(r) ? r : (T)INFINITY;
}

/* z = x + y */
template <class T, int K>
DTQ_PV_INLINE void ball_add(const T *xm, T xr, const T *ym, T yr, T *zm, T &zr) {
  acc_add<T, K>(xm, ym, zm);
  const T c = T(cst<K>::add + 1) * uK<T, K>();
  T err = ru_add(ru_mul(c, abs_(zm[0])), T(0));
  zr = fix_inf<T, K>(zm, ru_add(ru_add(xr, yr), err));
}
/* z = x - y */
template <class T, int K>
DTQ_PV_INLINE void ball_sub(const T *xm, T xr, const T *ym, T yr, T *zm, T &zr) {
  T ny[K];
  for (int i = 0; i < K; i++) ny[i] = -ym[i];
  ball_add<T, K>(xm, xr, ny, yr, zm, zr);
}
/* z = x * y */
template <class T, int K>
DTQ_PV_INLINE void ball_mul(const T *xm, T xr, const T *ym, T yr, T *zm, T &zr) {
  mul<T, K>(xm, ym, zm);
  const T c = T(cst<K>::mul + 1) * uK<T, K>();
  const T ax = abs_upper<T, K>(xm), ay = abs_upper<T, K>(ym);
  T err = ru_add(ru_mul(c, abs_(zm[0])), base<T>::d_mul());
  T prop = ru_add(ru_mul(ax, yr), ru_mul(ay, xr));
  zr = fix_inf<T, K>(zm, ru_add(prop, ru_add(ru_mul(xr, yr), err)));
}



/* exact scaling by powers of 2, used to move the operands of the division and the square root
   into the range where the no-underflow hypotheses of the proofs hold (x/y = (x 2^a)/(y 2^b) 2^(b-a),
   sqrt(x) = sqrt(x 4^k) 2^-k).  ex(): exponent of a normal x (clamped for 0 / subnormals);
   p2(k): 2^k for k in the normal range (k is clamped). */
DTQ_PV_INLINE int ex_(double x) { unsigned long long b; memcpy(&b, &x, sizeof b); return (int)((b >> 52) & 0x7ff) - 1023; }
DTQ_PV_INLINE int ex_(float x) { unsigned int b; memcpy(&b, &x, sizeof b); return (int)((b >> 23) & 0xff) - 127; }
template <class T> DTQ_PV_INLINE T p2(int k);
template <> DTQ_PV_INLINE double p2<double>(int k) {
  k = k < -1000 ? -1000 : (k > 1000 ? 1000 : k);
  unsigned long long b = (unsigned long long)(k + 1023) << 52; double y; memcpy(&y, &b, sizeof b); return y; }
template <> DTQ_PV_INLINE float p2<float>(int k) {
  k = k < -120 ? -120 : (k > 120 ? 120 : k);
  unsigned int b = (unsigned int)(k + 127) << 23; float y; memcpy(&y, &b, sizeof b); return y; }
/* target exponents of the scaled operands (see the no-underflow hypotheses in DivQW.v/SqrtQW.v:
   for binary32 the QW thresholds are 2^-54 for the leading products) */
template <class T, int K> struct sc_tgt { static const int div_a = 0, div_b = 0, sqrt_a = 0; };
template <int K> struct sc_tgt<float, K> { static const int div_a = 64, div_b = 0, sqrt_a = 0; };
/* QS sqrt: the hypotheses need a small a (leading products r_0 e_0 >= 2^-54) while the words of
   a must stay normal; 2^-24 is the best compromise, most QS square roots still get radius +Inf */
template <> struct sc_tgt<float, 4> { static const int div_a = 64, div_b = 0, sqrt_a = -24; };
/* w <- w 2^k word by word; returns false if some word was not scaled exactly */
template <class T, int K> DTQ_PV_INLINE bool scale_(const T *w, int k, T *o) {
  const int k1 = k / 2, k2 = k - k1;             /* two steps: each factor stays in range */
  const T f1 = p2<T>(k1), f2 = p2<T>(k2), g1 = p2<T>(-k1), g2 = p2<T>(-k2);
  bool ok = true;
  for (int i = 0; i < K; i++) {
    o[i] = dtq_proved::pv_mul(dtq_proved::pv_mul(w[i], f1), f2);
    ok &= dtq_proved::pv_mul(dtq_proved::pv_mul(o[i], g2), g1) == w[i];
  }
  return ok;
}

/* z = x / y.  Radius: for y in the ball, |y| >= |m_y| - r_y =: den > 0 and
     |x/y - m_x/m_y| <= (r_x + |m_x/m_y| r_y) / den,   |m_x/m_y| <= |z| / (1-e) <= (1+2u) a_z,
   plus the rounding error of the proved division, e |m_x/m_y| <= c a_z (c = (C+1)u^K >= e/(1-e)),
   a_z >= |z| (no premise on the output needed).  Radius +Inf if the y ball may contain 0 or
   a no-underflow hypothesis of the division theorem may fail (checked at run time). */
template <class T, int K>
DTQ_PV_INLINE void ball_div(const T *xm, T xr, const T *ym, T yr, T *zm, T &zr) {
  bool ok, okd;
  T xs[K], ys[K], zs[K];
  const int ka = sc_tgt<T, K>::div_a - ex_(xm[0]), kb = sc_tgt<T, K>::div_b - ex_(ym[0]);
  ok = scale_<T, K>(xm, ka, xs) & scale_<T, K>(ym, kb, ys);
  dtq_proved::divk_chk<T, K>(xs, ys, zs, okd);
  ok &= okd & scale_<T, K>(zs, kb - ka, zm);
  const T c = T(cst<K>::div + 1) * uK<T, K>();
  const T F = T(1) + T(2) * uK<T, 1>();
  const T den = rd_sub(abs_lower<T, K>(ym), yr);
  ok &= den > T(0);
  const T az = abs_upper<T, K>(zm);
  const T num = ru_add(xr, ru_mul(ru_mul(az, F), yr));
  const T r = ru_add(ru_div(num, den), ru_mul(c, az));
  zr = ok ? fix_inf<T, K>(zm, r) : (T)INFINITY;
}
/* z = sqrt(x).  For x >= 0 in the ball, |sqrt(x) - sqrt(m)| <= r / (sqrt(x) + sqrt(m)) <= r / sqrt(m_lo),
   plus c a_z for the rounding error of the proved square root.  Radius +Inf if the ball may
   contain negative numbers, m_0 <= 0, or a no-underflow hypothesis may fail. */
template <class T, int K>
DTQ_PV_INLINE void ball_sqrt(const T *xm, T xr, T *zm, T &zr) {
  bool ok, oks;
  T xs[K], zs[K];
  int k = sc_tgt<T, K>::sqrt_a - ex_(xm[0]);
  k -= (k & 1);                                  /* even: sqrt(x 2^k) = sqrt(x) 2^(k/2) */
  ok = scale_<T, K>(xm, k, xs);
  dtq_proved::sqrtk_chk<T, K>(xs, zs, oks);
  ok &= oks & scale_<T, K>(zs, -k / 2, zm);
  const T c = T(cst<K>::sqrt + 1) * uK<T, K>();
  const T mlo = abs_lower<T, K>(xm);
  ok &= (xm[0] > T(0)) & (rd_sub(mlo, xr) >= T(0));
  const T den = rd_sqrt(mlo);
  ok &= den > T(0);
  const T r = ru_add(ru_div(xr, den), ru_mul(c, abs_upper<T, K>(zm)));
  zr = ok ? fix_inf<T, K>(zm, r) : (T)INFINITY;
}

} /* namespace dtq_ball */

#endif /* DTQ_BALL_CORE_H */

/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * gdtq_ball.cuh -- ball (midpoint-radius) types over the six gdtq types
 *                  (0.0.5-dev, TEST USE ONLY; see dtq_ball_core.h for the guarantee status).
 *
 *   gqd_ball x = make_ball(m, r);     // |x - m| <= r, m a gqd_real, r a double
 *   gqd_ball z = x * y + x;           // z.m, z.r on host and device
 *
 * Only +, -, * and unary minus.  The kernels are those of dtq's dtq_ball.h
 * (dtq_ball_core.h is the same file), so GPU and host results agree bit for bit.
 */
#ifndef GDTQ_BALL_CUH
#define GDTQ_BALL_CUH

#include "gqd_type.h"
#include "dtq_ball_core.h"

template <class R> struct gball_traits;
template <> struct gball_traits<gdd_real> { typedef double T; static const int K = 2; };
template <> struct gball_traits<gtd_real> { typedef double T; static const int K = 3; };
template <> struct gball_traits<gqd_real> { typedef double T; static const int K = 4; };
template <> struct gball_traits<gds_real> { typedef float T; static const int K = 2; };
template <> struct gball_traits<gts_real> { typedef float T; static const int K = 3; };
template <> struct gball_traits<gqs_real> { typedef float T; static const int K = 4; };

template <class R> struct gball {
  typedef typename gball_traits<R>::T T;
  static const int K = gball_traits<R>::K;
  R m; T r;
};
typedef gball<gdd_real> gdd_ball; typedef gball<gtd_real> gtd_ball; typedef gball<gqd_real> gqd_ball;
typedef gball<gds_real> gds_ball; typedef gball<gts_real> gts_ball; typedef gball<gqs_real> gqs_ball;

#define GB_LS(R, T, K, LOAD, STORE) \
  DTQ_PV_INLINE void gb_load(const R &v, T *w) { LOAD } \
  DTQ_PV_INLINE void gb_store(R &v, const T *w) { STORE }
GB_LS(gdd_real, double, 2, w[0] = v.x; w[1] = v.y;, v.x = w[0]; v.y = w[1];)
GB_LS(gtd_real, double, 3, w[0] = v.x; w[1] = v.y; w[2] = v.z;, v.x = w[0]; v.y = w[1]; v.z = w[2];)
GB_LS(gqd_real, double, 4, w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;, v.x = w[0]; v.y = w[1]; v.z = w[2]; v.w = w[3];)
GB_LS(gds_real, float, 2, w[0] = v.x; w[1] = v.y;, v.x = w[0]; v.y = w[1];)
GB_LS(gts_real, float, 3, w[0] = v.x; w[1] = v.y; w[2] = v.z;, v.x = w[0]; v.y = w[1]; v.z = w[2];)
GB_LS(gqs_real, float, 4, w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;, v.x = w[0]; v.y = w[1]; v.z = w[2]; v.w = w[3];)
#undef GB_LS

template <class R> DTQ_PV_INLINE gball<R> make_ball(const R &m, typename gball_traits<R>::T r = 0) {
  gball<R> b; b.m = m; b.r = r; return b;
}

#define GB_OP(OP, FN) \
template <class R> DTQ_PV_INLINE gball<R> operator OP(const gball<R> &x, const gball<R> &y) { \
  typedef typename gball_traits<R>::T T; const int K = gball_traits<R>::K; \
  T a[K], b[K], z[K]; gball<R> s; gb_load(x.m, a); gb_load(y.m, b); \
  dtq_ball::FN<T, K>(a, x.r, b, y.r, z, s.r); gb_store(s.m, z); return s; }
GB_OP(+, ball_add)
GB_OP(-, ball_sub)
GB_OP(*, ball_mul)
GB_OP(/, ball_div)
#undef GB_OP

template <class R> DTQ_PV_INLINE gball<R> sqrt(const gball<R> &x) {
  typedef typename gball_traits<R>::T T; const int K = gball_traits<R>::K;
  T a[K], z[K]; gball<R> s; gb_load(x.m, a);
  dtq_ball::ball_sqrt<T, K>(a, x.r, z, s.r); gb_store(s.m, z); return s; }

template <class R> DTQ_PV_INLINE gball<R> operator-(const gball<R> &x) {
  typedef typename gball_traits<R>::T T; const int K = gball_traits<R>::K;
  T a[K]; gball<R> s; gb_load(x.m, a); for (int i = 0; i < K; i++) a[i] = -a[i];
  gb_store(s.m, a); s.r = x.r; return s;
}

#endif /* GDTQ_BALL_CUH */

/* SPDX-License-Identifier: BSD-3-Clause */
/* ref_float_fma.h -- host reference for test/addmul: the float-class FMA used by the
 * ts / qs (gts / gqs) long division, copied verbatim from dtq 0.0.5-dev
 * (include/qd/ts_real.h tw_fma, include/qd/qs_real.h qw_fma).  Words as plain arrays. */
#pragma once
#include <cmath>
namespace reff {
namespace qs {
inline float quick_two_sum(float a, float b, float &err) { float s = a + b; err = b - (s - a); return s; }
inline float two_sum(float a, float b, float &err) { float s = a + b; float bb = s - a; err = (a - (s - bb)) + (b - bb); return s; }
inline float two_prod(float a, float b, float &err) { float p = a * b; err = std::fma(a, b, -p); return p; }
}
struct ts_real { float x[3]; ts_real(float a, float b, float c) { x[0] = a; x[1] = b; x[2] = c; } float operator[](int i) const { return x[i]; } };
struct qs_real { float x[4]; qs_real(float a, float b, float c, float d) { x[0] = a; x[1] = b; x[2] = c; x[3] = d; } float operator[](int i) const { return x[i]; } };
inline ts_real tw_fma(const ts_real &a, float b, const ts_real &c) {
  float P00, E00, P01, E01, P10, E10, P02, P11, P20, sg, G;
  float A, q1, q2, q3, B, r, m1, m2, w0, w1, w2;
  P00 = qs::two_prod(a[0], b, E00);
  P01 = 0.0; E01 = 0.0;
  P10 = qs::two_prod(a[1], b, E10);
  P02 = 0.0;
  P11 = 0.0;
  P20 = a[2] * b;
  sg  = (P02 + P20) + P11;
  G   = ((E01 + E10) + sg) + c[2];
  A   = qs::two_sum(P01, P10, q1);
  A   = qs::two_sum(A, E00, q2);
  A   = qs::two_sum(A, c[1], q3);
  G   = G + ((q1 + q2) + q3);
  B   = qs::two_sum(P00, c[0], r);
  m1  = qs::two_sum(r, A, m2);
  m2  = m2 + G;
  float z0, z1, z2;
  /* renormalization pass 1/3 */
  w0 = qs::quick_two_sum(B, m1, w1);
  w1 = qs::two_sum(w1, m2, w2);
  /* renormalization pass 2/3 */
  w0 = qs::two_sum(w0, w1, w1);
  w1 = qs::quick_two_sum(w1, w2, w2);
  /* renormalization pass 3/3 */
  z0 = qs::quick_two_sum(w0, w1, w1);
  z1 = qs::quick_two_sum(w1, w2, z2);
  return ts_real(z0, z1, z2);
}
inline qs_real qw_fma(const qs_real &a, float b, const qs_real &c) {
  float P00, E00, P01, E01, P10, E10, P02, E02, P11, E11, P20, E20;
  float P03, P12, P21, P30, D, B, r, Et;
  float A1, f1, f2, f3, f4;
  float A2, g1, g2, g3, g4, g5, g6, g7, g8, g9;
  float A3, t1, t2, t3, t4;
  float w0, w1, w2, w3;
  P00 = qs::two_prod(a[0], b, E00);
  P01 = 0.0; E01 = 0.0;
  P10 = qs::two_prod(a[1], b, E10);
  P02 = 0.0; E02 = 0.0;
  P11 = 0.0; E11 = 0.0;
  P20 = qs::two_prod(a[2], b, E20);
  P03 = 0.0;
  P12 = 0.0;
  P21 = 0.0;
  P30 = a[3] * b;
  D   = (P03 + P30) + (P12 + P21);
  B   = qs::two_sum(P00, c[0], r);
  A1  = qs::two_sum(P01, P10, f1);
  A1  = qs::two_sum(A1, E00, f2);
  A1  = qs::two_sum(A1, c[1], f3);
  A1  = qs::two_sum(A1, r, f4);
  A2  = qs::two_sum(P02, P20, g1);
  A2  = qs::two_sum(A2, P11, g2);
  Et  = qs::two_sum(E01, E10, g4);
  A2  = qs::two_sum(A2, Et, g3);
  A2  = qs::two_sum(A2, c[2], g5);
  A2  = qs::two_sum(A2, f1, g6);
  A2  = qs::two_sum(A2, f2, g7);
  A2  = qs::two_sum(A2, f3, g8);
  A2  = qs::two_sum(A2, f4, g9);
  t1  = E02 + E20;
  t2  = E11 + D;
  t3  = (t1 + t2) + c[3];
  t1  = g1 + g2;
  t2  = g3 + g4;
  t1  = t1 + t2;
  t2  = g6 + g7;
  t4  = g8 + g9;
  t2  = t2 + t4;
  t1  = t1 + t2;
  t1  = t1 + g5;
  A3  = t3 + t1;
  float z0, z1, z2, z3;
  /* renormalization pass 1/5 */
  w0 = qs::quick_two_sum(B, A1, w1);
  w1 = qs::two_sum(w1, A2, w2);
  w2 = qs::two_sum(w2, A3, w3);
  /* renormalization pass 2/5 */
  w0 = qs::two_sum(w0, w1, w1);
  w1 = qs::two_sum(w1, w2, w2);
  w2 = qs::quick_two_sum(w2, w3, w3);
  /* renormalization pass 3/5 */
  w0 = qs::two_sum(w0, w1, w1);
  w1 = qs::quick_two_sum(w1, w2, w2);
  w2 = qs::quick_two_sum(w2, w3, w3);
  /* renormalization pass 4/5 */
  w0 = qs::quick_two_sum(w0, w1, w1);
  w1 = qs::quick_two_sum(w1, w2, w2);
  w2 = qs::quick_two_sum(w2, w3, w3);
  /* renormalization pass 5/5 */
  z0 = qs::quick_two_sum(w0, w1, w1);
  z1 = qs::quick_two_sum(w1, w2, w2);
  z2 = qs::quick_two_sum(w2, w3, z3);
  return qs_real(z0, z1, z2, z3);
}
}  // namespace reff

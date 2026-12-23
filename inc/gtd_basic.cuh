/* SPDX-License-Identifier: BSD-3-Clause */
/* Copyright (c) 2026 Tomonori Kouya. Based on GQD (Mian Lu) and QD (Bailey et al., LBNL).
 * Triple-double layer (gtd_real) modelled on CAMPARY's TD operators
 * (Joldes-Muller-Popescu, "Tight and rigorous error bounds for basic
 * building blocks of double-word arithmetic"). */

#ifndef __GTD_BASIC_CUH__
#define __GTD_BASIC_CUH__

#include "gqd.cuh"

/* renormalization */
__host__ __device__
void renorm( gtd_real &x );

__host__ __device__
gtd_real make_td_renorm(double x0, double x1, double x2, double x3);

/* additions */
__host__ __device__
gtd_real negative(const gtd_real &a);

__host__ __device__
gtd_real operator+(const gtd_real &a, double b);

__host__ __device__
gtd_real operator+(double a, const gtd_real &b);

__host__ __device__
gtd_real standard_add(const gtd_real &a, const gtd_real &b);

__host__ __device__
gtd_real bf_add(const gtd_real &a, const gtd_real &b);

__host__ __device__
gtd_real operator+(const gtd_real &a, const gtd_real &b);

/* subtractions */
__host__ __device__
gtd_real operator-(const gtd_real &a, double b);

__host__ __device__
gtd_real operator-(double a, const gtd_real &b);

__host__ __device__
gtd_real operator-(const gtd_real &a, const gtd_real &b);

/* multiplications */
__host__ __device__
gtd_real mul_pwr2(const gtd_real &a, double b);

__device__
gtd_real operator*(const gtd_real &a, double b);

__device__
gtd_real operator*(double a, const gtd_real &b);

__device__
gtd_real standard_mul(const gtd_real &a, const gtd_real &b);

__device__
gtd_real bf_mul(const gtd_real &a, const gtd_real &b);

__device__
gtd_real operator*(const gtd_real &a, const gtd_real &b);

__device__
gtd_real sqr(const gtd_real &a);

/* fused multiply-add */
/* Branch-free triple-word FMA (T. Kouya):  a * b + c  as one fused
   operation, without renormalizing a * b on its own. */
__device__
gtd_real tw_fma(const gtd_real &a, const gtd_real &b, const gtd_real &c);

__device__
gtd_real tw_fma(const gtd_real &a, double b, const gtd_real &c);
__device__
gtd_real tw_fma_safe(const gtd_real &a, double b, const gtd_real &c);

/* Generic spelling; same operation. */
__device__
gtd_real fma(const gtd_real &a, const gtd_real &b, const gtd_real &c);

__device__
gtd_real fma(const gtd_real &a, double b, const gtd_real &c);

/* divisions */
__device__
gtd_real standard_div(const gtd_real &a, const gtd_real &b);

/* Division built on the branch-free triple-word FMA. */
__device__
gtd_real fma_div(const gtd_real &a, const gtd_real &b);

/* Polynomial evaluation by Horner's method, one fused
   multiply-add (tw_fma) per step. */
__device__
gtd_real polyeval(const gtd_real *c, int n, const gtd_real &x);

__device__
gtd_real operator/(const gtd_real &a, const gtd_real &b);

__device__
gtd_real operator/(const gtd_real &a, double b);

__device__
gtd_real operator/(double a, const gtd_real &b);

__device__
gtd_real inv(const gtd_real &a);

/* miscellaneous */
__host__ __device__
gtd_real abs(const gtd_real &a);

__host__ __device__
gtd_real fabs(const gtd_real &a);

__host__ __device__
double to_double(const gtd_real &a);

__host__ __device__
gtd_real ldexp(const gtd_real &a, int n);

__device__
gtd_real nint(const gtd_real &a);

/* comparisons */
__host__ __device__ bool is_zero    (const gtd_real &a);
__host__ __device__ bool is_one     (const gtd_real &a);
__host__ __device__ bool is_positive(const gtd_real &a);
__host__ __device__ bool is_negative(const gtd_real &a);

__host__ __device__ bool operator==(const gtd_real &a, const gtd_real &b);
__host__ __device__ bool operator==(const gtd_real &a, double b);
__host__ __device__ bool operator==(double a, const gtd_real &b);

__host__ __device__ bool operator!=(const gtd_real &a, const gtd_real &b);
__host__ __device__ bool operator!=(const gtd_real &a, double b);
__host__ __device__ bool operator!=(double a, const gtd_real &b);

__host__ __device__ bool operator< (const gtd_real &a, const gtd_real &b);
__host__ __device__ bool operator< (const gtd_real &a, double b);
__host__ __device__ bool operator< (double a, const gtd_real &b);

__host__ __device__ bool operator<=(const gtd_real &a, const gtd_real &b);
__host__ __device__ bool operator<=(const gtd_real &a, double b);
__host__ __device__ bool operator<=(double a, const gtd_real &b);

__host__ __device__ bool operator> (const gtd_real &a, const gtd_real &b);
__host__ __device__ bool operator> (const gtd_real &a, double b);
__host__ __device__ bool operator> (double a, const gtd_real &b);

__host__ __device__ bool operator>=(const gtd_real &a, const gtd_real &b);
__host__ __device__ bool operator>=(const gtd_real &a, double b);
__host__ __device__ bool operator>=(double a, const gtd_real &b);


/* Fast version of the addition (FMA-type network, proved in rocq/FMAAdd.v,
   error <= C u^3 (|a|+|b|), output premise H).  operator+ is the Accurate version. */
__inline__ __host__ __device__
gtd_real fast_add(const gtd_real &a, const gtd_real &b)
{
	const double a_[3] = {a.x, a.y, a.z}, b_[3] = {b.x, b.y, b.z};
	double z[3];
	dtq_proved::fast_add3<double>(a_, b_, z);
	return make_td(z[0], z[1], z[2]);
}
__inline__ __host__ __device__
gtd_real fast_sub(const gtd_real &a, const gtd_real &b)
{
	const double a_[3] = {a.x, a.y, a.z}, b_[3] = {-b.x, -b.y, -b.z};
	double z[3];
	dtq_proved::fast_add3<double>(a_, b_, z);
	return make_td(z[0], z[1], z[2]);
}

#endif /* __GTD_BASIC_CUH__ */

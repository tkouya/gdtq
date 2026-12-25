#ifndef __GDD_BASIC_CUH__
#define __GDD_BASIC_CUH__

/**
 * arithmetic operators
 * comparison
 */

//#include "common.cuh"

///////////////////// Addition /////////////////////

__device__
gdd_real negative( const gdd_real &a );

/* double-double = double + double */
__device__
gdd_real dd_add(double a, double b);

/* double-double + double */
__host__ __device__
gdd_real operator+(const gdd_real &a, double b);

/* double + double-double */
__host__ __device__
gdd_real operator+(const double &a, gdd_real b);

__inline__ __host__ __device__
gdd_real sloppy_add(const gdd_real &a, const gdd_real &b) 
{
	double s, e;

	s = two_sum(a.x, b.x, e);
	e += (a.y + b.y);
	s = quick_two_sum(s, e, e);
	return make_dd(s, e);
}

/* DTQ_FAST_ADD: define it for the WHOLE build (library and user code) to make
   the DW operator+ / operator- use the Fast network (fast_add2, 11 flops,
   |err| <= 4u^2(|a|+|b|)) instead of Accurate (acc_add2, 20 flops, 8u^2|a+b|).
   Off by default: under cancellation the Fast result has no bound relative to
   |a+b|.  Ball classes call acc_add2 directly and are not affected. */
#ifndef DTQ_DW_ADD_KERNEL
#ifdef DTQ_FAST_ADD
#define DTQ_DW_ADD_KERNEL dtq_proved::fast_add2
#else
#define DTQ_DW_ADD_KERNEL dtq_proved::acc_add2
#endif
#endif

__inline__ __host__ __device__
gdd_real operator+(const gdd_real &a, const gdd_real &b) 
{
#ifndef DTQ_LEGACY_ADDMUL
	const double a_[2] = {a.x, a.y}, b_[2] = {b.x, b.y};
	double z[2];
	DTQ_DW_ADD_KERNEL<double>(a_, b_, z);
	return make_dd(z[0], z[1]);
#else
	return sloppy_add(a, b);
#endif /* DTQ_LEGACY_ADDMUL */
}

/*********** Subtractions *********/

__device__
gdd_real operator-(const gdd_real &a, const gdd_real &b);

/* double-double - double */
__device__
gdd_real operator-(const gdd_real &a, double b);

/* double - double-double */
__device__
gdd_real operator-(double a, const gdd_real &b);

/*********** Squaring **********/
__device__
gdd_real sqr(const gdd_real &a);

/* `sqr_d` is the canonical name for "square a double, return gdd_real".
 * Always available regardless of which other libraries are in the TU.
 * Used internally by gdd_sqrt.cu so the build doesn't depend on the
 * conditional `sqr(double)` overload below. */
__device__
gdd_real sqr_d(double a);

/* Convenience alias `gdd_real sqr(double)`.  QD's <qd/inline.h>
 * declares `inline double sqr(double)`; if both headers are visible in
 * the same translation unit we get
 *   "cannot overload functions distinguished by return type alone".
 * Skip the alias when _QD_INLINE_H is defined; users in that case
 * should call `sqr_d(x)` (or `sqr(make_dd(x))`). */
#ifndef _QD_INLINE_H
__device__
gdd_real sqr(double a);
#endif

/****************** Multiplication ********************/


/* double-double * (2.0 ^ exp) */
__device__
gdd_real ldexp(const gdd_real &a, int exp);

/* double-double * double,  where double is a power of 2. */
__device__
gdd_real mul_pwr2(const gdd_real &a, double b);

/* double-double * double-double */
__device__
gdd_real operator*(const gdd_real &a, const gdd_real &b);

/* double-double * double */
__device__
gdd_real operator*(const gdd_real &a, double b);

/* double * double-double */
__device__
gdd_real operator*(double a, const gdd_real &b);


/**************** Fused multiply-add ****************/
/* Branch-free double-word FMA (T. Kouya):  a * b + c  as one fused
   operation, without renormalizing a * b on its own. */
__device__
gdd_real dw_fma(const gdd_real &a, const gdd_real &b, const gdd_real &c);

__device__
gdd_real dw_fma(const gdd_real &a, double b, const gdd_real &c);
__device__
gdd_real dw_fma_safe(const gdd_real &a, double b, const gdd_real &c);

/* Generic spelling; same operation. */
__device__
gdd_real fma(const gdd_real &a, const gdd_real &b, const gdd_real &c);

__device__
gdd_real fma(const gdd_real &a, double b, const gdd_real &c);


/******************* Division *********************/

__device__
gdd_real sloppy_div(const gdd_real &a, const gdd_real &b);

/* Division built on the branch-free double-word FMA. */
__device__
gdd_real fma_div(const gdd_real &a, const gdd_real &b);

/* Polynomial evaluation by Horner's method, one fused
   multiply-add (dw_fma) per step. */
__device__
gdd_real polyeval(const gdd_real *c, int n, const gdd_real &x);

/* double-double / double-double */
__device__
gdd_real operator/(const gdd_real &a, const gdd_real &b);

/* double-double / double */
__device__
gdd_real operator/(const gdd_real &a, double b);

__host__ __device__
bool is_zero( const gdd_real &a );

__host__ __device__
bool is_one( const gdd_real &a );

/*  this > 0 */
__device__ 
bool is_positive(const gdd_real &a);

/* this < 0 */
__device__ 
bool is_negative(const gdd_real &a);

/* Cast to double. */
__device__
double to_double(const gdd_real &a);

/************* Comparison ***************/


/* double-double <= double-double */
__host__ __device__
bool operator<=(const gdd_real &a, const gdd_real &b);



/*********** Equality Comparisons ************/
/* double-double == double */
__host__ __device__ bool operator==(const gdd_real &a, double b);

/* double-double == double-double */
__host__ __device__ bool operator==(const gdd_real &a, const gdd_real &b);

/* double == double-double */
__host__ __device__ bool operator==(double a, const gdd_real &b);

/*********** Greater-Than Comparisons ************/
/* double-double > double */
__host__ __device__ bool operator>(const gdd_real &a, double b);

/* double-double > double-double */
__host__ __device__ bool operator>(const gdd_real &a, const gdd_real &b);

/* double > double-double */
__host__ __device__ bool operator>(double a, const gdd_real &b);

/*********** Less-Than Comparisons ************/
/* double-double < double */
__host__ __device__ bool operator<(const gdd_real &a, double b);

/* double-double < double-double */
__host__ __device__ bool operator<(const gdd_real &a, const gdd_real &b);

/* double < double-double */
__host__ __device__ bool operator<(double a, const gdd_real &b);

/*********** Greater-Than-Or-Equal-To Comparisons ************/
/* double-double >= double */
__host__ __device__ bool operator>=(const gdd_real &a, double b);

/* double-double >= double-double */
__host__ __device__ bool operator>=(const gdd_real &a, const gdd_real &b);

/* double >= double-double */
//__host__ __device__ bool operator>=(double a, const gdd_real &b);

/*********** Less-Than-Or-Equal-To Comparisons ************/
/* double-double <= double */
__host__ __device__ bool operator<=(const gdd_real &a, double b);

/* double >= double-double */
__host__ __device__ bool operator>=(double a, const gdd_real &b);


/* double-double <= double-double */
//__host__ __device__ bool operator<=(const gdd_real &a, const gdd_real &b);

/* double <= double-double */
__host__ __device__ bool operator<=(double a, const gdd_real &b);

/*********** Not-Equal-To Comparisons ************/
/* double-double != double */
__host__ __device__ bool operator!=(const gdd_real &a, double b);

/* double-double != double-double */
__host__ __device__ bool operator!=(const gdd_real &a, const gdd_real &b);

/* double != double-double */
__host__ __device__ bool operator!=(double a, const gdd_real &b);

__device__
gdd_real nint(const gdd_real &a);

__device__
gdd_real abs(const gdd_real &a);

__device__
gdd_real fabs(const gdd_real &a);

/* double / double-double */
__device__
gdd_real operator/(double a, const gdd_real &b);

__device__
gdd_real inv(const gdd_real &a);


/* Fast version of the addition (FMA-type network, proved in rocq/FMAAdd.v,
   error <= C u^2 (|a|+|b|), output premise H).  operator+ is the Accurate version. */
__inline__ __host__ __device__
gdd_real fast_add(const gdd_real &a, const gdd_real &b)
{
	const double a_[2] = {a.x, a.y}, b_[2] = {b.x, b.y};
	double z[2];
	dtq_proved::fast_add2<double>(a_, b_, z);
	return make_dd(z[0], z[1]);
}
__inline__ __host__ __device__
gdd_real fast_sub(const gdd_real &a, const gdd_real &b)
{
	const double a_[2] = {a.x, a.y}, b_[2] = {-b.x, -b.y};
	double z[2];
	dtq_proved::fast_add2<double>(a_, b_, z);
	return make_dd(z[0], z[1]);
}

#endif /* __GDD_BASIC_CUH__ */


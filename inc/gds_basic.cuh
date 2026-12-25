#ifndef __GDS_BASIC_CUH__
#define __GDS_BASIC_CUH__

/**
 * arithmetic operators
 * comparison
 */

//#include "common.cuh"

///////////////////// Addition /////////////////////

__device__
gds_real negative( const gds_real &a );

/* float-float = float + float */
__device__
gds_real ds_add(float a, float b);

/* float-float + float */
__host__ __device__
gds_real operator+(const gds_real &a, float b);

/* float + float-float */
__host__ __device__
gds_real operator+(const float &a, gds_real b);

__inline__ __host__ __device__
gds_real sloppy_add(const gds_real &a, const gds_real &b) 
{
	float s, e;

	s = two_sum(a.x, b.x, e);
	e += (a.y + b.y);
	s = quick_two_sum(s, e, e);
	return make_ds(s, e);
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
gds_real operator+(const gds_real &a, const gds_real &b) 
{
#ifndef DTQ_LEGACY_ADDMUL
	const float a_[2] = {a.x, a.y}, b_[2] = {b.x, b.y};
	float z[2];
	DTQ_DW_ADD_KERNEL<float>(a_, b_, z);
	return make_ds(z[0], z[1]);
#else
	return sloppy_add(a, b);
#endif /* DTQ_LEGACY_ADDMUL */
}

/*********** Subtractions *********/

__device__
gds_real operator-(const gds_real &a, const gds_real &b);

/* float-float - float */
__device__
gds_real operator-(const gds_real &a, float b);

/* float - float-float */
__device__
gds_real operator-(float a, const gds_real &b);

/*********** Squaring **********/
__device__
gds_real sqr(const gds_real &a);

__device__
gds_real sqr(float a);

/****************** Multiplication ********************/


/* float-float * (2.0 ^ exp) */
__device__
gds_real ldexp(const gds_real &a, int exp);

/* float-float * float,  where float is a power of 2. */
__device__
gds_real mul_pwr2(const gds_real &a, float b);

/* float-float * float-float */
__device__
gds_real operator*(const gds_real &a, const gds_real &b);

/* float-float * float */
__device__
gds_real operator*(const gds_real &a, float b);

/* float * float-float */
__device__
gds_real operator*(float a, const gds_real &b);


/**************** Fused multiply-add ****************/
/* Branch-free double-word FMA (T. Kouya):  a * b + c  as one fused
   operation, without renormalizing a * b on its own. */
__device__
gds_real dw_fma(const gds_real &a, const gds_real &b, const gds_real &c);

__device__
gds_real dw_fma(const gds_real &a, float b, const gds_real &c);
__device__
gds_real dw_fma_safe(const gds_real &a, float b, const gds_real &c);

/* Generic spelling; same operation. */
__device__
gds_real fma(const gds_real &a, const gds_real &b, const gds_real &c);

__device__
gds_real fma(const gds_real &a, float b, const gds_real &c);


/******************* Division *********************/

__device__
gds_real sloppy_div(const gds_real &a, const gds_real &b);

/* Division built on the branch-free double-word FMA. */
__device__
gds_real fma_div(const gds_real &a, const gds_real &b);

/* Polynomial evaluation by Horner's method, one fused
   multiply-add (dw_fma) per step. */
__device__
gds_real polyeval(const gds_real *c, int n, const gds_real &x);

/* float-float / float-float */
__device__
gds_real operator/(const gds_real &a, const gds_real &b);

/* float-float / float */
__device__
gds_real operator/(const gds_real &a, float b);

__host__ __device__
bool is_zero( const gds_real &a );

__host__ __device__
bool is_one( const gds_real &a );

/*  this > 0 */
__device__ 
bool is_positive(const gds_real &a);

/* this < 0 */
__device__ 
bool is_negative(const gds_real &a);

/* Cast to float. */
__device__
float to_float(const gds_real &a);

/************* Comparison ***************/


/* float-float <= float-float */
__host__ __device__
bool operator<=(const gds_real &a, const gds_real &b);



/*********** Equality Comparisons ************/
/* float-float == float */
__host__ __device__ bool operator==(const gds_real &a, float b);

/* float-float == float-float */
__host__ __device__ bool operator==(const gds_real &a, const gds_real &b);

/* float == float-float */
__host__ __device__ bool operator==(float a, const gds_real &b);

/*********** Greater-Than Comparisons ************/
/* float-float > float */
__host__ __device__ bool operator>(const gds_real &a, float b);

/* float-float > float-float */
__host__ __device__ bool operator>(const gds_real &a, const gds_real &b);

/* float > float-float */
__host__ __device__ bool operator>(float a, const gds_real &b);

/*********** Less-Than Comparisons ************/
/* float-float < float */
__host__ __device__ bool operator<(const gds_real &a, float b);

/* float-float < float-float */
__host__ __device__ bool operator<(const gds_real &a, const gds_real &b);

/* float < float-float */
__host__ __device__ bool operator<(float a, const gds_real &b);

/*********** Greater-Than-Or-Equal-To Comparisons ************/
/* float-float >= float */
__host__ __device__ bool operator>=(const gds_real &a, float b);

/* float-float >= float-float */
__host__ __device__ bool operator>=(const gds_real &a, const gds_real &b);

/* float >= float-float */
//__host__ __device__ bool operator>=(float a, const gds_real &b);

/*********** Less-Than-Or-Equal-To Comparisons ************/
/* float-float <= float */
__host__ __device__ bool operator<=(const gds_real &a, float b);

/* float >= float-float */
__host__ __device__ bool operator>=(float a, const gds_real &b);


/* float-float <= float-float */
//__host__ __device__ bool operator<=(const gds_real &a, const gds_real &b);

/* float <= float-float */
__host__ __device__ bool operator<=(float a, const gds_real &b);

/*********** Not-Equal-To Comparisons ************/
/* float-float != float */
__host__ __device__ bool operator!=(const gds_real &a, float b);

/* float-float != float-float */
__host__ __device__ bool operator!=(const gds_real &a, const gds_real &b);

/* float != float-float */
__host__ __device__ bool operator!=(float a, const gds_real &b);

__device__
gds_real nint(const gds_real &a);

__device__
gds_real abs(const gds_real &a);

__device__
gds_real fabs(const gds_real &a);

/* float / float-float */
__device__
gds_real operator/(float a, const gds_real &b);

__device__
gds_real inv(const gds_real &a);


/* Fast version of the addition (FMA-type network, proved in rocq/FMAAdd.v,
   error <= C u^2 (|a|+|b|), output premise H).  operator+ is the Accurate version. */
__inline__ __host__ __device__
gds_real fast_add(const gds_real &a, const gds_real &b)
{
	const float a_[2] = {a.x, a.y}, b_[2] = {b.x, b.y};
	float z[2];
	dtq_proved::fast_add2<float>(a_, b_, z);
	return make_ds(z[0], z[1]);
}
__inline__ __host__ __device__
gds_real fast_sub(const gds_real &a, const gds_real &b)
{
	const float a_[2] = {a.x, a.y}, b_[2] = {-b.x, -b.y};
	float z[2];
	dtq_proved::fast_add2<float>(a_, b_, z);
	return make_ds(z[0], z[1]);
}

#endif /* __GDS_BASIC_CUH__ */


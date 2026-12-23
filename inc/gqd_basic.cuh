#ifndef __GQD_BASIC_CUH__
#define __GQD_BASIC_CUH__

//#include "gqd_basic.cuh" // New!
//#include "common.cu"
#include "gqd.cuh"


/** normalization functions */
__host__ __device__
void quick_renorm(double &c0, double &c1, 
				  double &c2, double &c3, double &c4);

__host__ __device__
void renorm(double &c0, double &c1, 
			double &c2, double &c3);

__host__ __device__
void renorm(double &c0, double &c1, 
			double &c2, double &c3, double &c4);

__host__ __device__
void renorm( gqd_real &x );

__host__ __device__
void renorm( gqd_real &x, double &e);

/** additions */
__host__ __device__
void three_sum(double &a, double &b, double &c);

__host__ __device__
void three_sum2(double &a, double &b, double &c);

///qd = qd + double
__host__ __device__
gqd_real operator+(const gqd_real &a, double b);

///qd = double + qd
__host__ __device__
gqd_real operator+( double a, const gqd_real &b );

///qd = qd + qd
__host__ __device__
gqd_real sloppy_add(const gqd_real &a, const gqd_real &b);

__host__ __device__
gqd_real bf_add(const gqd_real &a, const gqd_real &b);

__host__ __device__
gqd_real operator+(const gqd_real &a, const gqd_real &b);


/** subtractions */
__host__ __device__
gqd_real negative( const gqd_real &a );

__host__ __device__
gqd_real operator-(const gqd_real &a, double b);

__host__ __device__
gqd_real operator-(double a, const gqd_real &b);

__host__ __device__
gqd_real operator-(const gqd_real &a, const gqd_real &b);

/** multiplications */
__host__ __device__
gqd_real mul_pwr2(const gqd_real &a, double b);

//quad_double * double
 __device__
gqd_real operator*(const gqd_real &a, double b);

//quad_double = double*quad_double
__device__
gqd_real operator*( double a, const gqd_real &b );

__device__
gqd_real sloppy_mul(const gqd_real &a, const gqd_real &b);

__device__
gqd_real bf_mul(const gqd_real &a, const gqd_real &b);

 __device__
gqd_real operator*(const gqd_real &a, const gqd_real &b);

 __device__
gqd_real sqr(const gqd_real &a) ;

/** fused multiply-add */
/* Branch-free quad-word FMA (T. Kouya):  a * b + c  as one fused
   operation, without renormalizing a * b on its own. */
__device__
gqd_real qw_fma(const gqd_real &a, const gqd_real &b, const gqd_real &c);

__device__
gqd_real qw_fma(const gqd_real &a, double b, const gqd_real &c);
__device__
gqd_real qw_fma_safe(const gqd_real &a, double b, const gqd_real &c);

/* Generic spelling; same operation. */
__device__
gqd_real fma(const gqd_real &a, const gqd_real &b, const gqd_real &c);

__device__
gqd_real fma(const gqd_real &a, double b, const gqd_real &c);

/** divisions */
__device__
gqd_real sloppy_div(const gqd_real &a, const gqd_real &b);

/* Division built on the branch-free quad-word FMA. */
__device__
gqd_real fma_div(const gqd_real &a, const gqd_real &b);

/* Polynomial evaluation by Horner's method, one fused
   multiply-add (qw_fma) per step. */
__device__
gqd_real polyeval(const gqd_real *c, int n, const gqd_real &x);

__device__
gqd_real operator/(const gqd_real &a, const gqd_real &b);

/* double / quad-double */
__device__
gqd_real operator/(double a, const gqd_real &b);

/* quad-double / double */
__device__
gqd_real operator/( const gqd_real &a, double b );

/********** Miscellaneous **********/
__host__ __device__
gqd_real abs(const gqd_real &a);

/********************** Simple Conversion ********************/
__host__ __device__
double to_double(const gqd_real &a);

__host__ __device__
gqd_real ldexp(const gqd_real &a, int n);

__device__
gqd_real inv(const gqd_real &qd);


/********** Greater-Than Comparison ***********/

__host__ __device__
bool operator>=(const gqd_real &a, const gqd_real &b);

/********** Greater-Than-Or-Equal-To Comparison **********/
/*

__device__
bool operator>=(const gqd_real &a, double b);

__device__
bool operator>=(double a, const gqd_real &b);

__device__
bool operator>=(const gqd_real &a, const gqd_real &b);

*/

/********** Less-Than Comparison ***********/
__host__ __device__
bool operator<(const gqd_real &a, double b);

__host__ __device__
bool operator<(const gqd_real &a, const gqd_real &b);

__host__ __device__
bool operator<=(const gqd_real &a, const gqd_real &b);

__host__ __device__
bool operator==(const gqd_real &a, const gqd_real &b);


/********** Less-Than-Or-Equal-To Comparison **********/
__device__
bool operator<=(const gqd_real &a, double b);

/*

__device__
bool operator<=(double a, const gqd_real &b);

*/

/*

__device__
bool operator<=(const gqd_real &a, const gqd_real &b);

*/

/********** Greater-Than-Or-Equal-To Comparison **********/
__device__
bool operator>=(const gqd_real &a, double b);

__device__
bool operator<=(double a, const gqd_real &b);

__device__
bool operator>=(double a, const gqd_real &b);

/*

__device__
bool operator>=(const gqd_real &a, const gqd_real &b) {
  return (a.x > b.x ||
          (a.x == b.x && (a.y > b.y ||
                            (a.y == b.y && (a.z > b.z ||
                                              (a.z == b.z && a.w >= b.w))))));
}

*/

/********** Greater-Than Comparison ***********/
__host__ __device__
bool operator>(const gqd_real &a, double b);

__host__ __device__
bool operator<(double a, const gqd_real &b);

__host__ __device__
bool operator>(double a, const gqd_real &b);

__host__ __device__ 
bool operator>(const gqd_real &a, const gqd_real &b);

__host__ __device__
bool is_zero( const gqd_real &x );

__host__ __device__
bool is_one( const gqd_real &x );

__host__ __device__
bool is_positive( const gqd_real &x );

__host__ __device__
bool is_negative( const gqd_real &x );

__device__
gqd_real nint(const gqd_real &a);

__device__
gqd_real fabs(const gqd_real &a);



/* Fast version of the addition (FMA-type network, proved in rocq/FMAAdd.v,
   error <= C u^4 (|a|+|b|), output premise H).  operator+ is the Accurate version. */
__inline__ __host__ __device__
gqd_real fast_add(const gqd_real &a, const gqd_real &b)
{
	const double a_[4] = {a.x, a.y, a.z, a.w}, b_[4] = {b.x, b.y, b.z, b.w};
	double z[4];
	dtq_proved::fast_add4<double>(a_, b_, z);
	return make_qd(z[0], z[1], z[2], z[3]);
}
__inline__ __host__ __device__
gqd_real fast_sub(const gqd_real &a, const gqd_real &b)
{
	const double a_[4] = {a.x, a.y, a.z, a.w}, b_[4] = {-b.x, -b.y, -b.z, -b.w};
	double z[4];
	dtq_proved::fast_add4<double>(a_, b_, z);
	return make_qd(z[0], z[1], z[2], z[3]);
}

#endif // __GQD_BASIC_CUH__



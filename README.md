================================================
GDTQ Version 0.0.5
Copyright (C) 2026 Tomonori Kouya
based on the GQD library (Mian Lu) and QD library (Yozo Hida, Xiaoye S. Li,
David H. Bailey; LBNL)
================================================

gdtq is an extension of the GQD library that runs multi-precision
floating-point arithmetic inside CUDA kernels. It exposes six
unevaluated-sum types in two families:

  Double-based (each limb is an IEEE-754 double):

  * gdd_real - double-double  (~32 decimal digits, ~106-bit significand)
  * gtd_real - triple-double  (~47 decimal digits, ~156-bit significand)
  * gqd_real - quad-double    (~63 decimal digits, ~212-bit significand)

  Float-based (each limb is an IEEE-754 single, added in 0.0.2):

  * gds_real - double-single  (~14 decimal digits)
  * gts_real - triple-single  (~21 decimal digits)
  * gqs_real - quad-single    (~28 decimal digits)

The gtd_real / gts_real types are new in this package; the other types
follow the original GQD interface so existing GQD-based kernels should
compile unchanged.

A short usage guide is shipped under [docs/](docs/):

  * [docs/GDTQ_QUICKREF.en.md](docs/GDTQ_QUICKREF.en.md) - English
  * [docs/GDTQ_QUICKREF.ja.md](docs/GDTQ_QUICKREF.ja.md) - Japanese


-----------------------------------------------------------------------
Requirements
-----------------------------------------------------------------------
  * CUDA Toolkit (10.x or later; 13.0 has been verified).
  * A C++ compiler that nvcc accepts as the host compiler (GCC, Clang).
  * GNU make.
  * The CPU-side QD library (https://www.davidhbailey.com/dhbsoftware/),
    used by the benchmark for the gold reference.
  * (Optional) A CPU triple-double library such as the dtq package, to
    cross-check the gtd_real path against a true CPU TD reference.
  * (Optional) autoconf / automake, only if you regenerate ./configure
    from configure.ac.


-----------------------------------------------------------------------
Build and install
-----------------------------------------------------------------------
Standard autotools flow:

    ./bootstrap                # first checkout only; runs autoreconf -i
    ./configure --with-cuda=/usr/local/cuda \
                --with-cuda-arch=sm_90 \
                --with-qd=/usr/local
    make
    sudo make install

`make` builds the consolidated library from the two umbrella
translation units `gqd.cu` (DD/TD/QD) and `gqs.cu` (DS/TS/QS),
compiled once as position-independent relocatable device code, into
both a static and a shared form. `make install` then installs:

    $(libdir)/libgqd.a                 static library (device-linkable)
    $(libdir)/libgqd.so                shared library (host API only)
    $(includedir)/gdtq/*.cuh *.cu      headers + sources
    $(libdir)/pkgconfig/gqd.pc         pkg-config: static/device link
    $(libdir)/pkgconfig/gqd-shared.pc  pkg-config: shared/host link

Static vs shared -- which one to use:

  * `libgqd.a` is the one you want for **GPU kernel code**. The static
    archive keeps the relocatable device code intact, so the `__device__`
    operators can be device-linked into your own kernels.
  * `libgqd.so` exports only the **host-callable** API (`GxxStart` /
    `GxxEnd` plus the `__host__ __device__` functions, usable for CPU-side
    DD/TD/QD arithmetic and device initialization). Device code cannot be
    device-linked out of a `.so` -- that is a CUDA limitation, so the
    shared library is not a drop-in replacement for kernel use.

Local (non-root) install -- pick a prefix under your home directory so
no `sudo` is needed:

    ./configure --prefix=$HOME/.local \
                --with-cuda=/usr/local/cuda --with-cuda-arch=sm_90
    make
    make install                       # no sudo

    # let pkg-config and the linker find the local install:
    export PKG_CONFIG_PATH=$HOME/.local/lib/pkgconfig:$PKG_CONFIG_PATH
    export LIBRARY_PATH=$HOME/.local/lib:$LIBRARY_PATH

Useful configure options:

    --prefix=DIR              install under DIR (default /usr/local)
    --with-cuda=PATH          CUDA toolkit prefix
    --with-cuda-arch=ARCH     compute arch, e.g. sm_80, sm_90, sm_121
    --with-nvcc=PROG          override the nvcc path
    --with-nvcc-flags=FLAGS   extra flags forwarded to nvcc
    --with-cuda-sdk=PATH      legacy CUDA Samples common/ path (optional)
    --with-qd=PATH            CPU QD library install prefix
    --with-tdlib=PATH         CPU triple-double library prefix
    --with-tdlib-name=NAME    link library name (default: td -> -ltd)
    --with-tdlib-header=HDR   include header (default: td/td_real.h)
    --with-tdlib-type=NAME    C++ TD scalar type (default: td_real)
    --disable-benchmark       skip building test/benchmark

Notes:

  * `make install` builds and installs the compiled libraries
    `$(libdir)/libgqd.a` and `$(libdir)/libgqd.so`, copies the
    headers/sources under `inc/` to `$(includedir)/gdtq/`, installs
    `gqd.pc` / `gqd-shared.pc` for pkg-config, and copies the markdown
    guides under `docs/` to `$(docdir)`. Three consumption models are
    supported (see "Using the library" below): device-link the static
    `libgqd.a`, dynamically link the host-only `libgqd.so`, or keep the
    original single-translation-unit style of `#include "gqd.cu"`.
  * `make dist` produces a single `.tar.xz` tarball (gzip output is
    disabled by default; use `make dist-gzip` if you need a `.tar.gz`).

If `./configure` does not exist (e.g. fresh checkout) or you modified
`configure.ac`, regenerate it with:

    autoreconf -fi


-----------------------------------------------------------------------
Using the library from C++ (CUDA)
-----------------------------------------------------------------------
There are three ways to consume gdtq.

(A) Device-link the static libgqd.a  (recommended for kernel code)

Your kernels include only the *declaration* headers (`gqd.cuh` and/or
`gqs.cuh`), compile with `-rdc=true`, and device-link against `-lgqd`.
The `__device__` implementations live in `libgqd.a`, so they are
compiled once instead of in every translation unit.

app_kernel.cu:

    #include "cuda_header.cu"
    #include "gqd.cuh"                       // declarations only (DD/TD/QD)
    // ... your __global__ kernels using gdd_real / gtd_real / gqd_real ...

Build with pkg-config (preferred):

    nvcc -arch=sm_90 -rdc=true $(pkg-config --cflags gqd) \
         -c app_kernel.cu -o app_kernel.o
    nvcc -arch=sm_90 app_kernel.o $(pkg-config --libs gqd) \
         -lcudadevrt -o app

or spelling the paths out by hand:

    nvcc -arch=sm_90 -rdc=true -I$PREFIX/include/gdtq \
         -D__NV_NO_VECTOR_DEPRECATION_DIAG -c app_kernel.cu -o app_kernel.o
    nvcc -arch=sm_90 app_kernel.o -L$PREFIX/lib -lgqd -lcudadevrt -o app

Notes:
  * Use the *same* `-arch=sm_XX` you configured the library with --
    relocatable device code in a static archive is architecture-specific.
  * `-rdc=true` is required when compiling your kernels, and the final
    link must go through `nvcc`.
  * Link the **static** archive for kernels. `pkg-config --libs gqd`
    expands to the archive's full path (`$PREFIX/lib/libgqd.a
    -lcudadevrt`) on purpose: a bare `-lgqd` would resolve to
    `libgqd.so` and the device link would fail with "Undefined
    reference to ... in your .o". If you link by hand, pass the archive
    explicitly: `nvcc app.o $PREFIX/lib/libgqd.a -lcudadevrt -o app`.

(B) Link the shared libgqd.so for host-side use

If you only need the host API -- CPU-side DD/TD/QD arithmetic via the
`__host__ __device__` functions, and `GxxStart`/`GxxEnd` to initialise
the device -- you can dynamically link the shared library from ordinary
C++ (no nvcc needed):

    g++ -O2 $(pkg-config --cflags gqd-shared) -I/usr/local/cuda/include \
        host.cpp $(pkg-config --libs gqd-shared) -lcudart -o host

Your own GPU kernels still need model (A) or (C) for their device code.

(C) Single-translation-unit include  (the original 0.0.1 style)

The kernel side is one `.cu` translation unit that includes `gqd.cu`
(the definitions); the host side declares the launcher with
`extern "C"`. No library is linked -- nvcc handles everything in one
translation unit.

example_kernel.cu:

    #define __NV_NO_VECTOR_DEPRECATION_DIAG
    #include "cuda_header.cu"
    #include "gqd.cu"                       // brings in DD/TD/QD

    template <class T>
    __global__ void axpy(const T* a, const T* x, const T* y, T* z, unsigned n) {
        unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) z[i] = (*a) * x[i] + y[i];
    }

    extern "C" void run_dd_axpy(const gdd_real* a, const gdd_real* x,
                                const gdd_real* y, gdd_real* z, unsigned n) {
        dim3 b(128), g((n + 127) / 128);
        axpy<gdd_real><<<g, b>>>(a, x, y, z, n);
        cudaDeviceSynchronize();
    }

example.cpp (host):

    #define __NV_NO_VECTOR_DEPRECATION_DIAG
    #include <cuda.h>
    #include <qd/qd_real.h>
    #include <qd/fpu.h>
    #include "gqd_type.h"

    extern "C" void run_dd_axpy(const gdd_real*, const gdd_real*,
                                const gdd_real*, gdd_real*, unsigned);

    int main() {
        unsigned int cw; fpu_fix_start(&cw);
        GDDStart(0);                        // upload constant tables
        // ... cudaMalloc / cudaMemcpy / launch via run_dd_axpy ...
        GDDEnd();                           // also calls cudaDeviceReset()
        fpu_fix_end(&cw);
    }

Build and link:

    nvcc -arch=sm_90 -I/usr/local/include/gdtq \
         -D__NV_NO_VECTOR_DEPRECATION_DIAG \
         -c example_kernel.cu -o example_kernel.o
    g++ -O2 example.cpp example_kernel.o -lqd -lcudart -o example

Always pass `-D__NV_NO_VECTOR_DEPRECATION_DIAG` *before* any include
under CUDA 13+, otherwise the deprecated `double4` warning floods the
build. See [docs/GDTQ_QUICKREF.en.md](docs/GDTQ_QUICKREF.en.md) for the
full list of operators, math functions, and constants.



-----------------------------------------------------------------------
Machine-proved addition and multiplication (new in 0.0.5)
-----------------------------------------------------------------------
`+`, `-` and `*` of all six classes are branch-free networks whose
error bounds and output non-overlap (|z_{i+1}| <= ulp(z_i)/2) are
machine-proved in Rocq/Flocq; `fast_add(a, b)` / `fast_sub(a, b)` give the
Fast version of the addition.

    a + b, a - b  (Accurate)  DW 20 / TW 63 (add333) / QW 124 (add444) flops,
                              8 u^2 / 48 u^3 / 770 u^4 |a+b|
    fast_add(a, b) (Fast)     DW 11 / TW 45 / QW 100 flops,
                              4 u^2 / 8 u^3 / 25 u^4 (|a|+|b|)
    a * b                     DW 9 / TW 42 / QW 124 flops,
                              9 u^2 / 36 u^3 / 116 u^4 |ab|

The kernels (inc/dtq_proved.h) are generated from the Rocq definitions,
shared with dtq, and protected against nvcc's FMA contraction.
`test/addmul` checks that the GPU results are bitwise identical to the
host.  -DDTQ_LEGACY_ADDMUL restores the 0.0.4 routines.
The proofs and the scripts to re-check them are published separately at
https://github.com/tkouya/dtq-proofs (release dtq-0.0.5).

**Fast or Accurate:** for speed, use `fma(a, b, c)` wherever a product
is added (its error is never worse in order than `a*b + c`), and `fast_add`
where no cancellation can occur.  The
default `+`/`-` stay Accurate, so that differences of nearly equal values keep
their relative accuracy.  `-DDTQ_FAST_ADD` (off by default; define it for
the whole build) makes the DW (gdd_real / gds_real) `+`/`-` Fast;
then a - b has no error bound relative to |a-b| under cancellation.  See NEWS.

-----------------------------------------------------------------------
Fused multiply-add (new in 0.0.3)
-----------------------------------------------------------------------
Every precision class provides a branch-free multi-word fused
multiply-add that computes  a * b + c  as a single device operation:

    gdd_real / gds_real   dw_fma(a, b, c)     (double-word)
    gtd_real / gts_real   tw_fma(a, b, c)     (triple-word)
    gqd_real / gqs_real   qw_fma(a, b, c)     (quad-word)

`fma(a, b, c)` is accepted as a generic spelling for all six types, and
an overload taking the multiplier as a plain double / float is provided
as well.  All of them are `__device__` functions.

The terms of the exact product a*b and the words of c are dropped into a
single straight-line accumulation network -- no branch, and no
renormalization of a*b on its own -- following the branch-free algorithms
already used by bf_add / bf_mul in the gtd and gqd layers.

Division and square root are built on these routines:

  * `operator/` now calls `fma_div`, which runs the same correction
    sequence as the 0.0.2 long division but forms each residual
    r <- r - q*b with one fused operation.  The 0.0.2 routines
    (`sloppy_div` for gdd/gqd/gds/gqs, `standard_div` for gtd/gts) are
    still available, and -DGQD_NO_FMA_DIV restores them as the default.
  * `sqrt` refines 1/sqrt(a) with Newton steps written as pairs of fused
    multiply-adds, and runs each step at the cheapest precision that can
    hold its result (double -> gdd -> gtd -> gqd, and the float
    equivalent).  `sqrt_legacy` keeps the 0.0.2 implementation for
    comparison.

`make bench` in test/ (or ./fmabench) reports old-vs-new timings.  On an
NVIDIA GB10 (sm_121) with CUDA 13.0 the fused paths are:

    a*b + c    gdd x1.20  gtd x1.35  gqd x1.19
               gds x1.16  gts x1.33  gqs x1.20
    a / b      gdd x0.47  gtd x1.40  gqd x0.81
               gds x0.95  gts x2.40  gqs x1.39
    sqrt(a)    gdd x1.61  gtd x1.58  gqd x1.93
               gds x7.44  gts x1.88  gqs x2.18

(The a/b entries below 1x are deliberate: 0.0.3 mirrors dtq 0.0.3 and
forms every division residual with the div/sqrt-safe fused
multiply-add -- three quotients for gdd, five for gqd -- trading the
raw speed of the earlier scalar-residual shortcut for the machine-
proved error bound of the safe residuals.)

Accuracy is unchanged: test/fmatest_kernel.cu checks every routine on the
GPU against an exact expansion-arithmetic reference computed on the host,
and all of them stay within a few units in the last place.  fmatest also
exercises the fused multiply-add under complete cancellation
(c = -(a*b)): the machine-proved formulation keeps its ordinary error
bound |error| <= few * eps * (|a*b| + |c|) in this case, which is what
lets polyeval run on the plain fma next to a root.


-----------------------------------------------------------------------
Elementary functions and polyeval (0.0.3, ported from dtq 0.0.3)
-----------------------------------------------------------------------
The Taylor kernels of exp / expm1 / sin / cos / sincos accumulate each
term with one fused multiply-add, s = fma(p, 1/k!, s), instead of a
separate multiply and add, saving one renormalization per term.  The
convergence test uses the leading-word product, so the term itself is
never materialized.

  * `exp` for gtd_real / gqd_real uses a two-level table-driven
    reduction, a = m log 2 + j1/64 + j2/8192 + r with |r| <= 2^-14,
    so exp(r) needs only a short Taylor series and the ladder of 16
    repeated squarings of the old reduction disappears.  The two exp
    tables live in constant memory next to the sin/cos tables
    (GQDStart() uploads them; GTDStart() truncates them to
    triple-double).
  * `expm1(a)` (exp(a) - 1, accurate for small |a|) is provided for
    all six classes.
  * `log` follows MPFR/IEEE semantics silently: log(0) = -inf,
    log(negative) = nan.  The Newton iteration starts from the
    logarithm of the next-lower class (gdd for gtd/gqd, gds for
    gts/gqs), so a single iteration -- one exp of the own class --
    reaches full precision.
  * `log10(a)` (base-10 logarithm, log(a)/log(10)) is provided for
    all six classes.
  * `polyeval(c, n, x)` evaluates a degree-n polynomial by Horner's
    method with one fused multiply-add per step, for all six classes.
    The machine-proved fma keeps its error bound even when a step
    cancels almost completely (near a root), so no cancellation-safe
    special case is needed.
  * `fma_div` of gdd_real forms its residuals with the div/sqrt-safe
    dw_fma_safe (three-quotient correction), and gqd_real gained a
    fifth correction quotient, mirroring dtq 0.0.3.


-----------------------------------------------------------------------
Elementary functions (new in 0.0.4)
-----------------------------------------------------------------------
The elementary functions of all six classes are now the table-driven
multi-word kernels of the CORE-dtq project (inc/mw/, wrapped by
inc/gqd_elem.cu and inc/gqs_elem.cu):

    exp expm1 log log10 log1p sin cos tan sincos asin acos atan atan2
    sinh cosh tanh sincosh asinh acosh atanh pow(a, b)

for gdd/gtd/gqd (double words) and gds/gts/gqs (float words).  New for
some or all classes: log1p and pow (all), atan2 ... atanh for gtd/gts
and, without ALL_MATH, for gqd/gqs.

  * Argument reduction: two-level tables ((K+1)-word entries), strong
    Cody-Waite reduction with exact k*C_i terms, Payne-Hanek for huge
    sin/cos/tan arguments; mixed-width Horner schemes whose per-stage
    word counts come from an error budget; accurate reconstruction.
  * Accuracy against MPFR (GB10, evaluation domains): max. 4.3 u^2 (DD),
    8.3 u^3 (TD), 11.6 u^4 (QD), 4.4 / 7.7 / 13.7 u^K (DS/TS/QS), where
    0.0.3 reached 10^6-10^13 u^K (sin/cos reduction, log near 1).
    -DMW_CASCADE_GUARD adds a guard word to the accumulators (<= 5.6 u^K,
    1.4-2.3x slower).
  * Speed-up over 0.0.3 (geometric means over the functions 0.0.3 has):
    DD 2.7x, TD 4.0x, QD 4.8x, DS 2.5x, TS 10.7x, QS 9.8x.
  * inc/gdtq_twopass.cuh: array evaluation with the two-pass /
    partitioned schedules (bitwise identical results).
  * sqrt is unchanged (the fused multiply-add Newton iteration of 0.0.3).
  * `configure --enable-legacy-elementary` (-DGDTQ_LEGACY_ELEMENTARY)
    keeps the 0.0.3 implementations of the functions 0.0.3 provided;
    the new ones then still use the kernels.
  * test/elembench covers all functions; test/fmaref checks dw/tw/qw_fma
    and the div/sqrt-safe variants bitwise against the machine-proved
    reference (DW 17 / TW 72 / QW 176 flops, safe 20 / 84 / 206).


-----------------------------------------------------------------------
Using the library from C
-----------------------------------------------------------------------
The gdtq API is built around C++ operator overloads and templates and
cannot be used from plain C directly. The standard approach is to wrap
the GPU entry points in `extern "C"` functions defined in C++:

    /* mylib.h - includable from both C and C++ */
    typedef struct { double x, y; } mylib_dd;     /* layout-compatible
                                                     with gdd_real (double2) */

    void mylib_init(void);
    void mylib_shutdown(void);
    void mylib_dd_axpy(const mylib_dd* a, const mylib_dd* x,
                       const mylib_dd* y, mylib_dd* z, size_t n);

The C wrapper layer can `reinterpret_cast<gdd_real*>` user pointers and
forward to the kernel launcher above. Always link the final binary with
the C++ linker (`g++` or `nvcc`); the plain C linker will not pull in
the libstdc++ symbols required by the kernel translation unit. A full
template (`mylib_kernel.cu` / `mylib_wrap.cpp` / `mylib.h` / `mycode.c`)
is shown in section 7 of
[docs/GDTQ_QUICKREF.en.md](docs/GDTQ_QUICKREF.en.md).


-----------------------------------------------------------------------
Programs in test/
-----------------------------------------------------------------------
  * benchmark   - exercises +, *, /, sqrt, exp, log, sin, tan for every
                  precision (DD/TD/QD/DS/TS/QS), comparing the GPU
                  result against the corresponding CPU reference
  * sqstest     - small standalone test for the float-based gds/gts/gqs
                  layers, with its own main()
  * fmatest     - accuracy of dw_fma / tw_fma / qw_fma and of the
                  division and square root built on them, checked
                  against an exact expansion-arithmetic reference
  * fmabench    - old (0.0.2) vs new (0.0.3) timings for the same
  * elembench   - GPU counterpart of the dtq-0.0.3 elem_bench: accuracy
                  of sqrt and of all elementary functions (exp ... pow)
                  and polyeval against MPFR references, special-value
                  handling, and per-call timings (needs MPFR/GMP)
  * fmaref      - bitwise conformance of dw/tw/qw_fma and the
                  div/sqrt-safe variants with the machine-proved
                  reference formulation (host transcription of fma_ref.c)

Run after `make`:

    cd test
    ./benchmark
    ./sqstest
    make fmacheck      # ./fmatest and ./fmaref
    make bench         # or ./fmabench
    ./elembench        # elementary functions vs MPFR + timings


-----------------------------------------------------------------------
Pitfalls
-----------------------------------------------------------------------
A short summary; see section 8 of the quick reference for more.

  * `GxxEnd()` calls `cudaDeviceReset()`, which wipes the constant
    tables of every precision currently on the device. When mixing
    precisions, call End exactly once at the very end.
  * Build the CPU-side QD / dd_real with `-ffp-contract=off`; otherwise
    FMA fusion silently breaks Two-Sum / Two-Prod and your CPU gold
    reference loses ~12 digits.
  * `ALL_MATH` in `gqd_type.h` only matters for a legacy build
    (`--enable-legacy-elementary`), where it enables the 0.0.3
    asin/acos/atan/sinh/... of gqd/gqs (and disables those of gdd/gds)
    as in 0.0.3; compile time can then stretch into hours.  The default
    0.0.4 build provides all functions for all classes without it.
  * Effective range of the float-based types: a gds/gts/gqs value
    carries its full precision only while its *lowest* limb stays
    inside the normal range of IEEE-754 single precision (>= 2^-126).
    Since the limbs of a value x sit at about |x|, |x|*2^-24,
    |x|*2^-48, |x|*2^-72, precision degrades gracefully (about one bit
    per halving) once

        |x| < 2^-102  (~2.0e-31)  for gds_real,
        |x| < 2^-78   (~3.3e-24)  for gts_real,
        |x| < 2^-54   (~5.5e-17)  for gqs_real,

    independently of the algorithm that produced x -- this is a
    representation limit of the format itself, observable e.g. as
    division results with errors of tens of eps or more when the
    quotient falls below the threshold.  The double-based types are
    unaffected in practice (the corresponding thresholds are
    2^-970 / 2^-918 / 2^-866).


-----------------------------------------------------------------------
Reporting issues
-----------------------------------------------------------------------
Please send bug reports and patches to <tkouya@gmail.com>.

References:

  M. Lu, B. He, Q. Luo, "Supporting extended precision on graphics
  processors", DaMoN '10, 2010 -- the original GQD library.

  Y. Hida, X. S. Li, D. H. Bailey, "Algorithms for Quad-Double
  Precision Floating Point Arithmetic", Proc. 15th IEEE Symposium on
  Computer Arithmetic (ARITH-15), 2001 -- the algorithms used by the
  CPU QD library on which both GQD and gdtq are based.

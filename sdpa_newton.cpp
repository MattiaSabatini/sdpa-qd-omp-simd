/* -------------------------------------------------------------

This file is a component of SDPA
Copyright (C) 2004 SDPA Project

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program; if not, write to the Free Software
Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307 USA

------------------------------------------------------------- */

/* MODIFIED from upstream (GPLv2 2a notice), 2026-07-31: Schur-complement (bMat) construction threaded. See git log. */
/* MODIFIED from upstream (GPLv2 2a notice), 2026-08-04: rename rgemm_owns_block -> prefer_serial_block; remove copied DD timings and the claim that qd's Rgemm threads. See git log. */
/* MODIFIED from upstream (GPLv2 2a notice), 2026-08-05: comments updated for mpack's new threaded Rgemm NN kernel; remaining copied DD timings removed. See git log. */
/* MODIFIED from upstream (GPLv2 2a notice), 2026-08-05: the dense Schur complement bMat is built in its LOWER TRIANGLE ONLY; the strict upper half was accumulated every iteration and never read. See git log. */
/* MODIFIED from upstream (GPLv2 2a notice), 2026-12-02, sdpa-qd-omp-simd: calF3 skips the qd_real product for coefficients +1/-1 with an exact substitute (unitMul). See the comment above calF3 and git log. */
/* MODIFIED from upstream (GPLv2 2a notice), 2026-12-02, sdpa-qd-omp-simd: dense F3 entries computed several at a time with SIMD (sdpa_f3simd.inc), with the same results; SDPA_F3_CHECK=1 verifies them. See compute_bMat_dense_SDP and git log. */
/* MODIFIED from upstream (GPLv2 2a notice), 2026-12-11: group independent SIMD F3 entries by sparse length. */
#include <sdpa_newton.h>
#include <sdpa_parts.h>
#include <algorithm>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <climits>
#include <cstdlib>
#include <iostream>
#include <cstring>
#include "qd_simd.h"

// review2 dimension edge 2: m and SDP_nBlock are each bounded by the reader,
// but their PRODUCT was formed in signed int at the allocation sites below.
// Bounding the factors by file size does not prove the product fits.
// Outside any _OPENMP guard: the call sites are unconditional, and a serial
// or flag-overridden build (CI's sanitizer/warnings jobs) needs this too.
static int checkedProductInt(int a, int b, const char *what) {
    const long long p = static_cast<long long>(a) * static_cast<long long>(b);
    if (a < 0 || b < 0 || p > INT_MAX) {
        std::cerr << "allocation size overflow: " << what << " = " << a << " * " << b << std::endl;
        std::exit(EXIT_FAILURE);
    }
    return static_cast<int>(p);
}


// ---------------------------------------------------------------------------
// Thresholds for threading the Schur-complement (bMat) construction. Override with -D.
// The k1 x k2 loop costs roughly nConstraint^2 * blockDim; below this there is not
// enough work to amortise an OpenMP fork/join.
// ---------------------------------------------------------------------------
#ifndef SDPA_OMP_MIN_CONSTRAINTS
#define SDPA_OMP_MIN_CONSTRAINTS 8
#endif
#ifndef SDPA_OMP_MIN_BMAT_WORK
#define SDPA_OMP_MIN_BMAT_WORK 20000.0
#endif
// Hard ceiling on the extra memory used to privatise work1/work2 across threads.
// Cost is 2 * blockDim^2 * bytes-per-element per extra thread; on a large block that would
// otherwise grow without bound. If the full thread count would exceed this, the thread
// count for the block is reduced rather than the memory.
#ifndef SDPA_OMP_MAX_PRIV_MB
#define SDPA_OMP_MAX_PRIV_MB 256.0
#endif
// Bytes actually occupied by one scalar. qd_real stores its four limbs inline, so sizeof()
// is exact for this backend.
static inline double sdpa_omp_bytes_per_elem() {
    return (double)sizeof(qd_real);
}
// Choosing the parallel axis. For an F1/F2-dominated block the per-constraint setup is a
// blockDim^3 dense gemm, and that gemm is NN (run_k1 -> Lal::let -> Lal::multiply ->
// sdpa_linear.cpp:896).
//
// UPDATED 2026-08-05: as of mpack/Rgemm_NN_omp.cpp this backend DOES have a threaded gemm
// on the NN path, so the dd fork's original justification for this threshold -- "leave k1
// serial and hand the work to Rgemm" -- is now applicable here for the first time. It is
// still not what the value below was derived from, and the value has still never been
// measured on quad-double. The name PREFER_SERIAL_BLOCK remains the accurate description
// of what the flag does; it does not assert who gets the parallelism.
//
// Its measured effect (before the port, i.e. with a fully serial gemm) was approximately
// neutral -- stock versus forced off differs by 0.1% or less on gpp124-1, theta1, truss5
// and theta3, with identical iteration counts and objectives (see the fuller note at the
// decision site). The value is retained only to preserve current behaviour. It must now be
// RE-MEASURED with the threaded NN kernel in place, because the trade it encodes has only
// just become a real trade. The 80^3-100^3 crossover quoted in the dd fork was measured on
// double-double and does not transfer -- a qd multiply-add is 123-160 ns against dd's
// 2.6-4.1 ns.
#ifndef SDPA_OMP_PREFER_SERIAL_BLOCK
#define SDPA_OMP_PREFER_SERIAL_BLOCK 700000.0
#endif

namespace sdpa {

Newton::Newton()
{
  useFormula     = NULL;

  bMat_type = DENSE;

  // Caution: if SDPA doesn't use sparse bMat, 
  //          following variables are indefinite.
  this->SDP_nBlock = -1;
  SDP_number = NULL;  SDP_location_sparse_bMat = NULL;
  SDP_constraint1 = NULL;  SDP_constraint2 = NULL;
  SDP_blockIndex1 = NULL;  SDP_blockIndex2 = NULL;
  this->SOCP_nBlock = -1;
  SOCP_number = NULL;  SOCP_location_sparse_bMat = NULL;
  SOCP_constraint1 = NULL;  SOCP_constraint2 = NULL;
  SOCP_blockIndex1 = NULL;  SOCP_blockIndex2 = NULL;
  this->LP_nBlock = -1;
  LP_number = NULL;  LP_location_sparse_bMat = NULL;
  LP_constraint1 = NULL;  LP_constraint2 = NULL;
  LP_blockIndex1 = NULL;  LP_blockIndex2 = NULL;

  ordering = NULL;
  reverse_ordering = NULL;
  diagonalIndex = NULL;
}

Newton::Newton(int m,
	       int SDP_nBlock, int* SDP_blockStruct,
	       int SOCP_nBlock, int* SOCP_blockStruct,
	       int LP_nBlock)
{
  initialize(m, SDP_nBlock, SDP_blockStruct,
	     SOCP_nBlock, SOCP_blockStruct,
	     LP_nBlock);
}

Newton::~Newton()
{
  terminate();
}

void Newton::initialize(int m, 
			int SDP_nBlock, int* SDP_blockStruct,
			int SOCP_nBlock, int* SOCP_blockStruct,
			int LP_nBlock)
{
  gVec.initialize(m);

  DxMat.initialize(SDP_nBlock,SDP_blockStruct,
		   SOCP_nBlock,SOCP_blockStruct,
		   LP_nBlock);
  DyVec.initialize(m);
  DzMat.initialize(SDP_nBlock,SDP_blockStruct,
		   SOCP_nBlock,SOCP_blockStruct,
		   LP_nBlock);
  r_zinvMat.initialize(SDP_nBlock,SDP_blockStruct,
		      SOCP_nBlock,SOCP_blockStruct,
		      LP_nBlock);
  x_rd_zinvMat.initialize(SDP_nBlock,SDP_blockStruct,
			  SOCP_nBlock,SOCP_blockStruct,
			  LP_nBlock);

  rNewCheck();
  useFormula = new FormulaType[checkedProductInt(m, SDP_nBlock, "useFormula")];
  if (useFormula == NULL) {
    rError("Newton:: memory exhausted ");
  }

  bMat_type = DENSE;

  // Caution: if SDPA doesn't use sparse bMat, 
  //          following variables are indefinite.
  this->SDP_nBlock = -1;
  SDP_number = NULL;  SDP_location_sparse_bMat = NULL;
  SDP_constraint1 = NULL;  SDP_constraint2 = NULL;
  SDP_blockIndex1 = NULL;  SDP_blockIndex2 = NULL;
  this->SOCP_nBlock = -1;
  SOCP_number = NULL;  SOCP_location_sparse_bMat = NULL;
  SOCP_constraint1 = NULL;  SOCP_constraint2 = NULL;
  SOCP_blockIndex1 = NULL;  SOCP_blockIndex2 = NULL;
  this->LP_nBlock = -1;
  LP_number = NULL;  LP_location_sparse_bMat = NULL;
  LP_constraint1 = NULL;  LP_constraint2 = NULL;
  LP_blockIndex1 = NULL;  LP_blockIndex2 = NULL;

  ordering = NULL;
  reverse_ordering = NULL;
  diagonalIndex = NULL;
}

void Newton::terminate()
{

  if (bMat_type == SPARSE){

    if (SDP_location_sparse_bMat && SDP_constraint1 && SDP_constraint2
	&& SDP_blockIndex1 && SDP_blockIndex2) {
      for (int k=0; k<SDP_nBlock; ++k) {
	delete[] SDP_location_sparse_bMat[k];
	delete[] SDP_constraint1[k];    delete[] SDP_constraint2[k];
	delete[] SDP_blockIndex1[k];    delete[] SDP_blockIndex2[k];
	SDP_location_sparse_bMat[k] = NULL;
	SDP_constraint1[k] = NULL;   SDP_constraint2[k] = NULL;
	SDP_blockIndex1[k] = NULL;   SDP_blockIndex2[k] = NULL;
      }
      delete[] SDP_number;  delete[] SDP_location_sparse_bMat;
      delete[] SDP_constraint1;  delete[] SDP_constraint2;
      delete[] SDP_blockIndex1;  delete[] SDP_blockIndex2;
      SDP_number = NULL;  SDP_location_sparse_bMat = NULL;
      SDP_constraint1 = NULL;  SDP_constraint2 = NULL;
      SDP_blockIndex1 = NULL;  SDP_blockIndex2 =NULL;
    }
#if 0
    if (SOCP_location_sparse_bMat && SOCP_constraint1 && SOCP_constraint2
	&& SOCP_blockIndex1 && SOCP_blockIndex2) {
      for (int k=0; k<SOCP_nBlock; ++k) {
	delete[] SOCP_location_sparse_bMat[k];
	delete[] SOCP_constraint1[k];    delete[] SOCP_constraint2[k];
	delete[] SOCP_blockIndex1[k];    delete[] SOCP_blockIndex2[k];
	SOCP_location_sparse_bMat[k] = NULL;
	SOCP_constraint1[k] = NULL;   SOCP_constraint2[k] = NULL;
	SOCP_blockIndex1[k] = NULL;   SOCP_blockIndex2[k] = NULL;
      }
      delete[] SOCP_number;  delete[] SOCP_location_sparse_bMat;
      delete[] SOCP_constraint1;  delete[] SOCP_constraint2;
      delete[] SOCP_blockIndex1;  delete[] SOCP_blockIndex2;
      SOCP_number = NULL;  SOCP_location_sparse_bMat = NULL;
      SOCP_constraint1 = NULL;  SOCP_constraint2 = NULL;
      SOCP_blockIndex1 = NULL;  SOCP_blockIndex2 =NULL;
    }
#endif
    if (LP_location_sparse_bMat && LP_constraint1 && LP_constraint2
	&& LP_blockIndex1 && LP_blockIndex2) {
      for (int k=0; k<LP_nBlock; ++k) {
	delete[] LP_location_sparse_bMat[k];
	delete[] LP_constraint1[k];    delete[] LP_constraint2[k];
	delete[] LP_blockIndex1[k];    delete[] LP_blockIndex2[k];
	LP_location_sparse_bMat[k] = NULL;
	LP_constraint1[k] = NULL;   LP_constraint2[k] = NULL;
	LP_blockIndex1[k] = NULL;   LP_blockIndex2[k] = NULL;
      }
      delete[] LP_number;  delete[] LP_location_sparse_bMat;
      delete[] LP_constraint1;  delete[] LP_constraint2;
      delete[] LP_blockIndex1;  delete[] LP_blockIndex2;
      LP_number = NULL;  LP_location_sparse_bMat = NULL;
      LP_constraint1 = NULL;  LP_constraint2 = NULL;
      LP_blockIndex1 = NULL;  LP_blockIndex2 =NULL;
    }

    if (ordering){
      delete[] ordering;
      ordering = NULL;
    }
    if (reverse_ordering){
      delete[] reverse_ordering;
      reverse_ordering =NULL;
    }
    if (diagonalIndex){
      delete[] diagonalIndex;
      diagonalIndex =NULL;
    }
    sparse_bMat.terminate();

  } else { // bMat_type == DENSE
    bMat.terminate();
  }

  gVec.terminate();
  DxMat.terminate();
  DyVec.terminate();
  DzMat.terminate();
  r_zinvMat.terminate();
  x_rd_zinvMat.terminate();

  if (useFormula!=NULL) {
    delete[] useFormula;
  }
  useFormula = NULL;

}

void Newton::initialize_dense_bMat(int m)
{
  //  bMat_type = DENSE;
  //  printf("DENSE computations\n");
  bMat.initialize(m,m,DenseMatrix::DENSE);
}

  // 2008/03/12 kazuhide nakata
void Newton::initialize_sparse_bMat(int m, IV *newToOldIV, IVL *symbfacIVL)
{

  //  bMat_type = SPARSE;
  //  printf("SPARSE computation\n");

  int i,j,k;
  int* newToOld;

  newToOld = IV_entries(newToOldIV);

  rNewCheck();
  ordering = new int[m];
  if (ordering == NULL) {
    rError("Newton::initialize_sparse_bMat memory exhausted ");
  }
  for (i=0; i<m; i++){
    ordering[i] = newToOld[i];
  }
  
  rNewCheck();
  reverse_ordering = new int[m];
  if (reverse_ordering == NULL) {
    rError("Newton::initialize_sparse_bMat memory exhausted ");
  }
  for (i=0; i<m; i++){
    reverse_ordering[ordering[i]] = i;
  }
  
  // separate front or back node
  int* counter;
  int nClique = IVL_nlist(symbfacIVL);
  int psize;
  int* pivec;
  bool* bnode;
  int* nFront;

  rNewCheck();
  counter = new int[m];
  bnode = new bool[m];
  nFront = new int[nClique];

  if ((counter == NULL)||(bnode == NULL)||(nFront == NULL)) {
    rError("Newton::initialize_sparse_bMat memory exhausted ");
  }

  for (i=0; i<m; i++){
    bnode[i] = false;
    counter[i] = -1;
  }

  // search number of front 
  for (int l=nClique-1; l >= 0; l--){
    IVL_listAndSize(symbfacIVL,l,&psize,&pivec);
    for (i=0; i<psize; i++){
      int ii = reverse_ordering[pivec[i]];
      if (bnode[ii] == false){
        counter[ii] = psize - i;
        bnode[ii] = true;
      } else {
        nFront[l] = i;
        break;
      }
    }
    if (i == psize){
      nFront[l] = psize;
    }
  }

  // error check
  for (i=0; i<m; i++){
    if (counter[i] == -1){ 
      rError("Newton::initialize_sparse_bMat: program bug");
    }
  }

  // make index of diagonal
  rNewCheck();
  diagonalIndex = new int[m+1];
  if (diagonalIndex == NULL) {
    rError("Newton::initialize_sparse_bMat memory exhausted ");
  }

  diagonalIndex[0] = 0;
  for (i=1; i<m+1; i++){
    diagonalIndex[i] = diagonalIndex[i-1] + counter[i-1];
  }
  
  // initialize sparse_bMat
  sparse_bMat.initialize(m,m,SparseMatrix::SPARSE,diagonalIndex[m]);
  
  // initialize index of sparse_bmat
  int nonzeros = 0;
  for (int l=0; l<nClique; l++){
    IVL_listAndSize(symbfacIVL,l,&psize,&pivec);
    for (i=0; i<nFront[l]; i++){
      int ii = reverse_ordering[pivec[i]];
      for (j=i; j<psize; j++){
        int jj = reverse_ordering[pivec[j]];
        int index = diagonalIndex[ii] + j - i;
        sparse_bMat.row_index[index] = ii;
        sparse_bMat.column_index[index] = jj;
        nonzeros++;
      }
    }
  }
  // error check
  if (nonzeros!= sparse_bMat.NonZeroNumber){
    rError("Newton::initialize_sparse_bMat  probram bug");
  }
  sparse_bMat.NonZeroCount = nonzeros;  
  //  sparse_bMat.display();

  delete[] counter;
  delete[] bnode;
  delete[] nFront;
}

  // 2008/03/12 kazuhide nakata
void Newton::initialize_bMat(int m, Chordal& chordal, InputData& inputData,
                             FILE* fpOut)
{
  /* Create clique tree */

  switch (chordal.best) {
  case -1: {
    bMat_type = DENSE;
    printf("DENSE computations\n");
    fprintf(fpOut,"DENSE computation\n");
    initialize_dense_bMat(m);
    break;
  }
  case 0: {
    rError("no support for METIS");
    break;
  }
  case 1: {
    bMat_type = SPARSE;
    printf("SPARSE computation\n");
    fprintf(fpOut,"SPARSE computation\n");
    initialize_sparse_bMat(m, chordal.newToOldIV_MMD, chordal.symbfacIVL_MMD);
    make_aggrigateIndex(inputData);
    break;
  }
  case 2: {
    bMat_type = SPARSE;
    printf("SPARSE computation\n");
    fprintf(fpOut,"SPARSE computation\n");
    initialize_sparse_bMat(m, chordal.newToOldIV_ND, chordal.symbfacIVL_ND);
    make_aggrigateIndex(inputData);
    break;
  }
  case 3: {
    bMat_type = SPARSE;
    printf("SPARSE computation\n");
    fprintf(fpOut,"SPARSE computation\n");
    initialize_sparse_bMat(m, chordal.newToOldIV_MS, chordal.symbfacIVL_MS);
    make_aggrigateIndex(inputData);
    break;
  }
  case 4: {
    bMat_type = SPARSE;
    printf("SPARSE computation\n");
    fprintf(fpOut,"SPARSE computation\n");
    initialize_sparse_bMat(m, chordal.newToOldIV_NDMS, chordal.symbfacIVL_NDMS);
    make_aggrigateIndex(inputData);
    break;
  }
  }

}

void Newton::make_aggrigateIndex_SDP(InputData& inputData)
{
  int t, ii, jj;

  SDP_nBlock = inputData.SDP_nBlock;
  rNewCheck();
  SDP_number = new int[SDP_nBlock];
  if (SDP_number == NULL) {
    rError("Newton::make_aggrigateIndex_SDP memory exhausted ");
  }

  // memory allocate for aggrigateIndex
  rNewCheck();
  SDP_constraint1 = new int*[SDP_nBlock];
  SDP_constraint2 = new int*[SDP_nBlock];
  SDP_blockIndex1 = new int*[SDP_nBlock];
  SDP_blockIndex2 = new int*[SDP_nBlock];
  SDP_location_sparse_bMat = new int*[SDP_nBlock];
  if ((SDP_constraint1 == NULL) || (SDP_constraint2 == NULL)
      ||(SDP_blockIndex1 == NULL) || (SDP_blockIndex2 == NULL)
      || (SDP_location_sparse_bMat == NULL)) {
    rError("Newton::make_aggrigateIndex_SDP memory exhausted ");
  }

  for (int l=0; l<SDP_nBlock; l++){
    int tmp = (inputData.SDP_nConstraint[l] + 1) 
      * inputData.SDP_nConstraint[l] / 2;
    rNewCheck();
    SDP_number[l] = tmp;
    SDP_constraint1[l] = new int[tmp];
    SDP_constraint2[l] = new int[tmp];
    SDP_blockIndex1[l] = new int[tmp];
    SDP_blockIndex2[l] = new int[tmp];
    SDP_location_sparse_bMat[l] = new int[tmp];
    if ((SDP_constraint1[l] == NULL) || (SDP_constraint2[l] == NULL)
	||(SDP_blockIndex1[l] == NULL) || (SDP_blockIndex2[l] == NULL)
	|| (SDP_location_sparse_bMat[l] == NULL)) {
      rError("Newton::make_aggrigateIndex_SDP memory exhausted ");
    }
  }

  for (int l = 0; l<SDP_nBlock; l++){
    int NonZeroCount = 0;

    for (int k1=0; k1<inputData.SDP_nConstraint[l]; k1++){
      int i = inputData.SDP_constraint[l][k1];
      int ib = inputData.SDP_blockIndex[l][k1];
      int inz = inputData.A[i].SDP_sp_block[ib].NonZeroEffect;

      for (int k2=0; k2<inputData.SDP_nConstraint[l]; k2++){
	int j = inputData.SDP_constraint[l][k2];
	int jb = inputData.SDP_blockIndex[l][k2];
	int jnz = inputData.A[j].SDP_sp_block[jb].NonZeroEffect;

	if ((inz < jnz) || ((inz == jnz) && (i < j))){
	  continue;
	}

	// set index which A_i and A_j are not zero matrix
	SDP_constraint1[l][NonZeroCount] = i;
	SDP_constraint2[l][NonZeroCount] = j;
	SDP_blockIndex1[l][NonZeroCount] = ib;
	SDP_blockIndex2[l][NonZeroCount] = jb;
	if (reverse_ordering[i] < reverse_ordering[j]){
	  ii = reverse_ordering[i];
	  jj = reverse_ordering[j];
	} else {
	  jj = reverse_ordering[i];
	  ii = reverse_ordering[j];
	}

	// binary search for index of sparse_bMat 
        t = -1;
        int begin = diagonalIndex[ii]; 
        int end = diagonalIndex[ii+1]-1;
        int target = (begin + end) / 2;
        while (end - begin > 1){
          if (sparse_bMat.column_index[target] < jj){
            begin = target;
            target = (begin + end) / 2;
          } else if (sparse_bMat.column_index[target] > jj){
            end = target;
            target = (begin + end) / 2;
          } else if (sparse_bMat.column_index[target] == jj){
            t = target;
            break;
          }
        }
        if (t == -1){
          if (sparse_bMat.column_index[begin] == jj){
            t = begin;
          } else if (sparse_bMat.column_index[end] == jj){
            t = end;
          } else {
            rError("Newton::make_aggrigateIndex_SDP  program bug");
          }
        } 

	SDP_location_sparse_bMat[l][NonZeroCount] = t;
	NonZeroCount++;
      }
    } // for k1
  } //for k  kth block
}


void Newton::make_aggrigateIndex_SOCP(InputData& inputData)
{
  int t, ii, jj;

  SOCP_nBlock = inputData.SOCP_nBlock;
  rNewCheck();
  SOCP_number = new int[SOCP_nBlock];
  if (SOCP_number == NULL) {
    rError("Newton::make_aggrigateIndex_SOCP memory exhausted ");
  }

  // memory allocate for aggrigateIndex
  rNewCheck();
  SOCP_constraint1 = new int*[SOCP_nBlock];
  SOCP_constraint2 = new int*[SOCP_nBlock];
  SOCP_blockIndex1 = new int*[SOCP_nBlock];
  SOCP_blockIndex2 = new int*[SOCP_nBlock];
  SOCP_location_sparse_bMat = new int*[SOCP_nBlock];
  if ((SOCP_constraint1 == NULL) || (SOCP_constraint2 == NULL)
      ||(SOCP_blockIndex1 == NULL) || (SOCP_blockIndex2 == NULL)
      || (SOCP_location_sparse_bMat == NULL)) {
    rError("Newton::make_aggrigateIndex_SOCP memory exhausted ");
  }

  for (int l=0; l<SOCP_nBlock; l++){
    int tmp = (inputData.SOCP_nConstraint[l] + 1) 
      * inputData.SOCP_nConstraint[l] / 2;
    rNewCheck();
    SOCP_number[l] = tmp;
    SOCP_constraint1[l] = new int[tmp];
    SOCP_constraint2[l] = new int[tmp];
    SOCP_blockIndex1[l] = new int[tmp];
    SOCP_blockIndex2[l] = new int[tmp];
    SOCP_location_sparse_bMat[l] = new int[tmp];
    if ((SOCP_constraint1[l] == NULL) || (SOCP_constraint2[l] == NULL)
	||(SOCP_blockIndex1[l] == NULL) || (SOCP_blockIndex2[l] == NULL)
	|| (SOCP_location_sparse_bMat[l] == NULL)) {
      rError("Newton::make_aggrigateIndex_SOCP memory exhausted ");
    }
  }

  for (int l = 0; l<SOCP_nBlock; l++){
    int NonZeroCount = 0;

    for (int k1=0; k1<inputData.SOCP_nConstraint[l]; k1++){
      int i = inputData.SOCP_constraint[l][k1];
      int ib = inputData.SOCP_blockIndex[l][k1];
      int inz = inputData.A[i].SOCP_sp_block[ib].NonZeroEffect;

      for (int k2=0; k2<inputData.SOCP_nConstraint[l]; k2++){
	int j = inputData.SOCP_constraint[l][k2];
	int jb = inputData.SOCP_blockIndex[l][k2];
	int jnz = inputData.A[j].SOCP_sp_block[jb].NonZeroEffect;

	if ((inz < jnz) || ((inz == jnz) && (i < j))){
	  continue;
	}

	// set index which A_i and A_j are not zero matrix
	SOCP_constraint1[l][NonZeroCount] = i;
	SOCP_constraint2[l][NonZeroCount] = j;
	SOCP_blockIndex1[l][NonZeroCount] = ib;
	SOCP_blockIndex2[l][NonZeroCount] = jb;
	if (reverse_ordering[i] < reverse_ordering[j]){
	  ii = reverse_ordering[i];
	  jj = reverse_ordering[j];
	} else {
	  jj = reverse_ordering[i];
	  ii = reverse_ordering[j];
	}

	// binary search for index of sparse_bMat 
        t = -1;
        int begin = diagonalIndex[ii]; 
        int end = diagonalIndex[ii+1]-1;
        int target = (begin + end) / 2;
        while (end - begin > 1){
          if (sparse_bMat.column_index[target] < jj){
            begin = target;
            target = (begin + end) / 2;
          } else if (sparse_bMat.column_index[target] > jj){
            end = target;
            target = (begin + end) / 2;
          } else if (sparse_bMat.column_index[target] == jj){
            t = target;
            break;
          }
        }
        if (t == -1){
          if (sparse_bMat.column_index[begin] == jj){
            t = begin;
          } else if (sparse_bMat.column_index[end] == jj){
            t = end;
          } else {
            rError("Newton::make_aggrigateIndex_SDP  program bug");
          }
        } 

	SOCP_location_sparse_bMat[l][NonZeroCount] = t;
	NonZeroCount++;
      }
    } // for k1
  } //for k  kth block
}

void Newton::make_aggrigateIndex_LP(InputData& inputData)
{
  int t, ii, jj;

  LP_nBlock = inputData.LP_nBlock;
  rNewCheck();
  LP_number = new int[LP_nBlock];
  if (LP_number == NULL) {
    rError("Newton::make_aggrigateIndex_LP memory exhausted ");
  }

  // memory allocate for aggrigateIndex
  rNewCheck();
  LP_constraint1 = new int*[LP_nBlock];
  LP_constraint2 = new int*[LP_nBlock];
  LP_blockIndex1 = new int*[LP_nBlock];
  LP_blockIndex2 = new int*[LP_nBlock];
  LP_location_sparse_bMat = new int*[LP_nBlock];
  if ((LP_constraint1 == NULL) || (LP_constraint2 == NULL)
      ||(LP_blockIndex1 == NULL) || (LP_blockIndex2 == NULL)
      || (LP_location_sparse_bMat == NULL)) {
    rError("Newton::make_aggrigateIndex_LP memory exhausted ");
  }

  for (int l=0; l<LP_nBlock; l++){
    int tmp = (inputData.LP_nConstraint[l] + 1) 
      * inputData.LP_nConstraint[l] / 2;
    rNewCheck();
    LP_number[l] = tmp;
    LP_constraint1[l] = new int[tmp];
    LP_constraint2[l] = new int[tmp];
    LP_blockIndex1[l] = new int[tmp];
    LP_blockIndex2[l] = new int[tmp];
    LP_location_sparse_bMat[l] = new int[tmp];
    if ((LP_constraint1[l] == NULL) || (LP_constraint2[l] == NULL)
	||(LP_blockIndex1[l] == NULL) || (LP_blockIndex2[l] == NULL)
	|| (LP_location_sparse_bMat[l] == NULL)) {
      rError("Newton::make_aggrigateIndex_LP memory exhausted ");
    }
  }

  for (int l = 0; l<LP_nBlock; l++){
    int NonZeroCount = 0;

    for (int k1=0; k1<inputData.LP_nConstraint[l]; k1++){
      int i = inputData.LP_constraint[l][k1];
      int ib = inputData.LP_blockIndex[l][k1];

      for (int k2=0; k2<inputData.LP_nConstraint[l]; k2++){
	int j = inputData.LP_constraint[l][k2];
	int jb = inputData.LP_blockIndex[l][k2];

	if (i < j){
	  continue;
	}

	// set index which A_i and A_j are not zero matrix
	LP_constraint1[l][NonZeroCount] = i;
	LP_constraint2[l][NonZeroCount] = j;
	LP_blockIndex1[l][NonZeroCount] = ib;
	LP_blockIndex2[l][NonZeroCount] = jb;
	if (reverse_ordering[i] < reverse_ordering[j]){
	  ii = reverse_ordering[i];
	  jj = reverse_ordering[j];
	} else {
	  jj = reverse_ordering[i];
	  ii = reverse_ordering[j];
	}

	// binary search for index of sparse_bMat 
        t = -1;
        int begin = diagonalIndex[ii]; 
        int end = diagonalIndex[ii+1]-1;
        int target = (begin + end) / 2;
        while (end - begin > 1){
          if (sparse_bMat.column_index[target] < jj){
            begin = target;
            target = (begin + end) / 2;
          } else if (sparse_bMat.column_index[target] > jj){
            end = target;
            target = (begin + end) / 2;
          } else if (sparse_bMat.column_index[target] == jj){
            t = target;
            break;
          }
        }
        if (t == -1){
          if (sparse_bMat.column_index[begin] == jj){
            t = begin;
          } else if (sparse_bMat.column_index[end] == jj){
            t = end;
          } else {
            rError("Newton::make_aggrigateIndex_SDP  program bug");
          }
        } 

	LP_location_sparse_bMat[l][NonZeroCount] = t;
	NonZeroCount++;
      }
    } // for k1
  } //for k  kth block
}

void Newton::make_aggrigateIndex(InputData& inputData)
{
  make_aggrigateIndex_SDP(inputData);
  //  make_aggrigateIndex_SOCP(inputData);
  make_aggrigateIndex_LP(inputData);
}

void Newton::computeFormula_SDP(InputData& inputData,
				qd_real DenseRatio, qd_real Kappa)
{
  int m = inputData.b.nDim;
  int SDP_nBlock = inputData.SDP_nBlock;

  int* upNonZeroCount;
  rNewCheck();
  upNonZeroCount = new int[checkedProductInt(m, SDP_nBlock, "upNonZeroCount")];
  if (upNonZeroCount == NULL) {
    rError("Newton:: memory exhausted ");
  }

  // We have no chance to use DenseRatio
  if (upNonZeroCount == NULL || useFormula == NULL) {
    rError("Newton:: failed initialization");
  }

  SparseLinearSpace* A = inputData.A;

  #if 0
  for (int k=0; k<m; ++k) {
    for (int l=0; l<inputData.A[0].nBlock; ++l) {
      rMessage("A[" << k << "].ele[" << l << "] ="
	       << inputData.A[k].ele[l].NonZeroEffect);
    }
  }
  #endif

  // Count sum of number of elements
  // that each number of elements are less than own.

  for (int iter=0; iter < m * SDP_nBlock; iter++){
    upNonZeroCount[iter] = 0;
  }

  for (int l=0; l<SDP_nBlock; ++l) {
    for (int k1=0; k1 < inputData.SDP_nConstraint[l];k1++){
      int i = inputData.SDP_constraint[l][k1];
      int ib = inputData.SDP_blockIndex[l][k1];
      int inz = A[i].SDP_sp_block[ib].NonZeroEffect;
      int up = inz;
      // rMessage("up = " << up);

      for (int k2=0; k2 < inputData.SDP_nConstraint[l];k2++){
	int j = inputData.SDP_constraint[l][k2];
	int jb = inputData.SDP_blockIndex[l][k2];
	int jnz = A[j].SDP_sp_block[jb].NonZeroEffect;
	//	printf("%d %d %d %d %d %d\n",i,ib,inz, j, jb,jnz);
	if (jnz < inz) {
	  up += jnz;
	}
#if 1
	else if ((jnz == inz) && (j<i) ) {
	  up += jnz;
	}
#endif
      }
      upNonZeroCount[i*SDP_nBlock + l] = up;
      // rMessage("up = " << up);
    }
  }

  // Determine which formula
  for (int l=0; l<SDP_nBlock; ++l) {
    int countf1,countf2,countf3;
    countf1 = countf2 = countf3 = 0;
    for (int k=0; k < inputData.SDP_nConstraint[l]; k++){
      int i =  inputData.SDP_constraint[l][k];
      int ib =  inputData.SDP_blockIndex[l][k];
      qd_real inz = inputData.A[i].SDP_sp_block[ib].NonZeroEffect;

      qd_real f1,f2,f3;
      qd_real n       = inputData.A[i].SDP_sp_block[ib].nRow;
      qd_real up      = upNonZeroCount[i*SDP_nBlock + l];

      f1 = Kappa*n*inz + n*n*n + Kappa*up;
      f2 = Kappa*n*inz + Kappa*(n+1)*up;
      #if 1
      f3 = Kappa*(2*Kappa*inz+1)*up/Kappa;
      #else
      f3 = Kappa*(2*Kappa*inz+1)*up;
      #endif
      // rMessage("up = " << up << " nonzero = " << nonzero);
      // rMessage("f1=" << f1 << " f2=" << f2 << " f3=" << f3);
      // printf("%d %d %lf %lf %lf %lf\n",k,l,nonzero,f1,f2,f3);
      if (inputData.A[i].SDP_sp_block[ib].type == SparseMatrix::DENSE) {
	// if DENSE, we use only F1 or F2,
	// that is we don't use F3
	if (f1<f2) {
	  useFormula[i*SDP_nBlock+l] = F1;
	  countf1++;
	} else {
	  useFormula[i*SDP_nBlock+l] = F2;
	  countf2++;
	}
      } else {
	// this case is SPARSE
	if (f1<f2 && f1<f3) {
	  //	   rMessage("line " << k << " is F1");
	  useFormula[i*SDP_nBlock+l] = F1;
	  countf1++;
	} else if (f2<f3) {
	  //	   rMessage("line " << k << " is F2");
	  useFormula[i*SDP_nBlock+l] = F2;
	  countf2++;
	} else {
	  //	   rMessage("line " << k << " is F3");
	  useFormula[i*SDP_nBlock+l] = F3;
	  countf3++;
	}
      }
    }
    // rMessage("Kappa = " << Kappa);
    #if 0
    rMessage("count f1 = " << countf1
	     << ":: count f2 = " << countf2
	     << ":: count f3 = " << countf3);
    #endif
  } // end of 'for (int l)'

  if (upNonZeroCount!=NULL) {
    delete[] upNonZeroCount;
  }
  upNonZeroCount = NULL;

  return;
}

void Newton::compute_rMat(Newton::WHICH_DIRECTION direction,
			  AverageComplementarity& mu,
			  DirectionParameter& beta,
			  Solutions& currentPt,
			  WorkVariables& work)
{

  //     CORRECTOR ::  r_zinv = (-XZ -dXdZ + mu I)Z^{-1}
  // not CORRECTOR ::  r_zinv = (-XZ + mu I)Z^{-1}
  qd_real target = beta.value*mu.current;
  Lal::let(r_zinvMat,'=',currentPt.invzMat,'*',&target);
  Lal::let(r_zinvMat,'=',r_zinvMat,'+',currentPt.xMat,&MMONE);

  if (direction == CORRECTOR) {
    // work.DLS1 = Dx Dz Z^{-1}
    Jal::ns_jordan_triple_product(work.DLS1,DxMat,DzMat,
				  currentPt.invzMat,work.DLS2);
    Lal::let(r_zinvMat,'=',r_zinvMat,'+',work.DLS1,&MMONE);
  }

  //  rMessage("r_zinvMat = ");
  //  r_zinvMat.display();
}

void Newton::Make_gVec(Newton::WHICH_DIRECTION direction,
		       InputData& inputData,
		       Solutions& currentPt,
		       Residuals& currentRes,
		       AverageComplementarity& mu,
		       DirectionParameter& beta,
		       Phase& phase,
		       WorkVariables& work,
		       ComputeTime& com)
{
  TimeStart(START1);
  // rMessage("mu = " << mu.current);
  // rMessage("beta = " << beta.value);
  compute_rMat(direction,mu,beta,currentPt,work);

  TimeEnd(END1);

  com.makerMat += TimeCal(START1,END1);

  TimeStart(START2);
  TimeStart(START_GVEC_MUL);

  // work.DLS1 = R Z^{-1} - X D Z^{-1} = r_zinv - X D Z^{-1}
  if (phase.value == SolveInfo:: pFEAS
      || phase.value == SolveInfo::noINFO) {

    if (direction == CORRECTOR) {
      // x_rd_zinvMat is computed in PREDICTOR step
      Lal::let(work.DLS1,'=',r_zinvMat,'+',x_rd_zinvMat,&MMONE);
    } else {
      // currentPt is infeasilbe, that is the residual
      // dualMat is not 0.
      //      x_rd_zinvMat = X D Z^{-1}
      Jal::ns_jordan_triple_product(x_rd_zinvMat,currentPt.xMat,
				    currentRes.dualMat,currentPt.invzMat,
				    work.DLS2);
      Lal::let(work.DLS1,'=',r_zinvMat,'+',x_rd_zinvMat,&MMONE);
    } // if (direction == CORRECTOR)

  } else {
    // dualMat == 0
    work.DLS1.copyFrom(r_zinvMat);
  }
  
  //  rMessage("work.DLS1");
  //  work.DLS1.display();

  TimeEnd(END_GVEC_MUL);
  com.makegVecMul += TimeCal(START_GVEC_MUL,END_GVEC_MUL);
    
  inputData.multi_InnerProductToA(work.DLS1,gVec);
  Lal::let(gVec,'=',gVec,'*',&MMONE);
  // rMessage("gVec =  ");
  // gVec.display();

  #if 0
  if (phase.value == SolveInfo:: dFEAS
      || phase.value == SolveInfo::noINFO) {
  #endif
    Lal::let(gVec,'=',gVec,'+',currentRes.primalVec);
  #if 0
  }
  #endif
  
  TimeEnd(END2);
  com.makegVec += TimeCal(START2,END2);
}

void Newton::calF1(qd_real& ret, DenseMatrix& G,
		    SparseMatrix& Aj)
{
  Lal::let(ret,'=',Aj,'.',G);
}

void Newton::calF2(qd_real& ret,
		    DenseMatrix& F, DenseMatrix& G,
		    DenseMatrix& X, SparseMatrix& Aj,
		    bool& hasF2Gcal)
{
  int alpha,beta;
  qd_real value1,value2;

  int n    = Aj.nRow;
  // rMessage(" using F2 ");
  switch (Aj.type) {
  case SparseMatrix::SPARSE:
    // rMessage("F2::SPARSE  " << Aj.NonZeroCount);
    ret = 0.0;
    for (int index = 0; index < Aj.NonZeroCount; ++index) {
      alpha  = Aj.row_index[index];
      beta   = Aj.column_index[index];
      value1 = Aj.sp_ele[index];

      // value2 = F77_FUNC (ddot, DDOT)(&n, &X.de_ele[alpha+n*0], &n,
      //	     &F.de_ele[0+n*beta], &IONE);
      value2 = Rdot(n, X.de_ele+alpha, n, F.de_ele+(n*beta), 1);
      ret += value1*value2;
      if (alpha!=beta) {
	//value2 = F77_FUNC (ddot, DDOT)(&n, &X.de_ele[beta+n*0], &n,
	//       &F.de_ele[0+n*alpha], &IONE);
	value2 = Rdot(n, X.de_ele+beta, n, F.de_ele+(n*alpha), 1);
	ret += value1*value2;
      }
    }
    break;
  case SparseMatrix::DENSE:
    // G is temporary matrix
    // rMessage("F2::DENSE");
    if (hasF2Gcal == false) {
      // rMessage(" using F2 changing to F1");
      Lal::let(G,'=',X,'*',F);
      hasF2Gcal = true;
    }
    Lal::let(ret,'=',Aj,'.',G);
    break;
  } // end of switch
}

/* MODIFIED from upstream (GPLv2 2a notice), 2026-12-02, sdpa-qd-omp-simd: exact unit-coefficient shortcut in calF3.

   Moment relaxations have almost exclusively +1/-1 constraint coefficients.  Let
   a = (u, 0, 0, 0) with u = +1 or -1 (the zeros of either sign) and let z have four nonzero
   finite components.  QD's sloppy product a*z (qd_real::sloppy_mul) then evaluates to
   renorm(u*z0, u*z1, u*z2, u*z3, +0) BIT FOR BIT:
     - two_prod(u, z_i) = (u*z_i, +0): multiplying by +-1 is exact, and the error term is an
       exact zero, +0 under round-to-nearest (Dekker's split or an FMA alike);
     - the products with a's zero components are signed zeros, with error +0;
     - in the three_sum / two_sum network every sum is (nonzero) + (zero) or (zero) + (zero),
       which returns the nonzero operand and an error term that is exactly +0 whatever the
       signs of the zeros, so p1 = u*z1, s0 = u*z2, s1 = +0 + (u*z3 + zeros) = u*z3 and s2 = +0;
     - sloppy_mul ends with renorm(p0, p1, s0, s1, s2) = renorm(u*z0, u*z1, u*z2, u*z3, +0).
   unitMul() calls the same qd::renorm on those operands, so it returns the same bits without
   the six two_prods and the accumulation network.  When a component of z is zero or not
   finite, or the coefficient is anything else, it takes the original product.  Checked on
   4e7 random and edge-case z with both two_prod variants, and by SDPA_STATE_DIGEST. */
static inline int unitKind(const qd_real &v) {
    if (v[1] == 0.0 && v[2] == 0.0 && v[3] == 0.0) {
        if (v[0] == 1.0) return 1;
        if (v[0] == -1.0) return -1;
    }
    return 0;
}
static inline qd_real unitMul(int kind, const qd_real &v, const qd_real &z) {
    double c0 = z[0], c1 = z[1], c2 = z[2], c3 = z[3];
    if (kind == 0 || c0 == 0.0 || c1 == 0.0 || c2 == 0.0 || c3 == 0.0
        || !std::isfinite(c0) || !std::isfinite(c1) || !std::isfinite(c2) || !std::isfinite(c3))
        return v * z;
    if (kind < 0) {
        c0 = -c0; c1 = -c1; c2 = -c2; c3 = -c3;
    }
    double c4 = 0.0;
    qd::renorm(c0, c1, c2, c3, c4);
    return qd_real(c0, c1, c2, c3);
}

void Newton::calF3(qd_real& ret,
		    DenseMatrix& F, DenseMatrix& G,
		    DenseMatrix& X, DenseMatrix& invZ,
		    SparseMatrix& Ai, SparseMatrix& Aj)
{
  // Ai and Aj are SPARSE
  ret = 0.0;
  qd_real sum;
  // rMessage("Aj.NonZeroCount = " << Aj.NonZeroCount);
  for (int index1=0; index1<Aj.NonZeroCount; ++index1) {
    int alpha = Aj.row_index[index1];
    int beta  = Aj.column_index[index1];
    qd_real value1 = Aj.sp_ele[index1];
    const int kind1 = unitKind(value1);
    sum = 0.0;
    for (int index2=0; index2<Ai.NonZeroCount; ++index2) {
      int gamma = Ai.row_index[index2];
      int delta  = Ai.column_index[index2];
      qd_real value2 = Ai.sp_ele[index2];
      const int kind2 = unitKind(value2);
      qd_real plu = unitMul(kind2, value2, invZ.de_ele[delta+invZ.nCol*beta])
        * X.de_ele[alpha+X.nCol*gamma];
      sum += plu;
      if (gamma!=delta) {
        qd_real plu2 = unitMul(kind2, value2, invZ.de_ele[gamma+invZ.nCol*beta])
          * X.de_ele[alpha+X.nCol*delta];
        sum += plu2;
      }
    }
    ret += unitMul(kind1, value1, sum);
    if (alpha==beta) {
      continue;
    }
    sum = 0.0;
    for (int index2=0; index2<Ai.NonZeroCount; ++index2) {
      int gamma = Ai.row_index[index2];
      int delta  = Ai.column_index[index2];
      qd_real value2 = Ai.sp_ele[index2];
      const int kind2 = unitKind(value2);
      qd_real plu = unitMul(kind2, value2, invZ.de_ele[delta+invZ.nCol*alpha])
        * X.de_ele[beta+X.nCol*gamma];
      sum += plu;
      if (gamma!=delta) {
        qd_real plu2 = unitMul(kind2, value2, invZ.de_ele[gamma+invZ.nCol*alpha])
          * X.de_ele[beta+X.nCol*delta];
        sum += plu2;
      }
    }
    ret += unitMul(kind1, value1, sum);
  } // end of 'for (index1)'
  return;
}

/* MODIFIED from upstream (GPLv2 2a notice), 2026-12-02, sdpa-qd-omp-simd: F3 entries several
   at a time.  The kernel is written once for any vector width in sdpa_f3simd.inc and compiled
   here for AVX2 (four lanes) and AVX-512F (eight lanes, added 2026-12-02); the run-time
   level of mpack/qd_simd.h selects one. */
#if QD_SIMD_HAVE_AVX2
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#pragma GCC optimize("fp-contract=off")
namespace f3simd {
namespace avx2 {
using namespace qd_simd::avx2;
#include "sdpa_f3simd.inc"
} // namespace avx2
} // namespace f3simd
#pragma GCC pop_options
#pragma GCC push_options
#pragma GCC target("avx512f,avx2,fma")
#pragma GCC optimize("fp-contract=off")
namespace f3simd {
namespace avx512 {
using namespace qd_simd::avx512;
#include "sdpa_f3simd.inc"
} // namespace avx512
} // namespace f3simd
#pragma GCC pop_options
#endif

// SDPA_F3_CHECK=1: verify every SIMD F3 entry against calF3, bit for bit (diagnostic).
// At exit it reports how many entries were verified, so a check that never fired is visible.
static long long f3CheckedEntries = 0;
static void f3CheckReport() {
    fprintf(stderr, "SDPA_F3_CHECK: %lld SIMD F3 entries verified bit for bit against calF3\n", f3CheckedEntries);
}
static bool f3CheckRequested() {
    static int state = -1; // benign race: every thread computes the same value
    if (state < 0) {
        const char *e = getenv("SDPA_F3_CHECK");
        const int s = (e != NULL && e[0] != '\0' && e[0] != '0') ? 1 : 0;
#ifdef _OPENMP
#pragma omp critical(sdpa_f3_check_init)
#endif
        {
            if (state < 0) {
                if (s) atexit(f3CheckReport);
                state = s;
            }
        }
    }
    return state == 1;
}
static void f3CheckCount(int n) {
#ifdef _OPENMP
#pragma omp atomic
#endif
    f3CheckedEntries += n;
}

void Newton::compute_bMat_dense_SDP(InputData &inputData, Solutions &currentPt, WorkVariables &work, ComputeTime &com) {
    int m = currentPt.mDim;
    int SDP_nBlock = inputData.SDP_nBlock;

    for (int l = 0; l < SDP_nBlock; ++l) {
        DenseMatrix &xMat = currentPt.xMat.SDP_block[l];
        DenseMatrix &invzMat = currentPt.invzMat.SDP_block[l];
        DenseMatrix &work1_master = work.DLS1.SDP_block[l];
        DenseMatrix &work2_master = work.DLS2.SDP_block[l];
        const int nConstraint = inputData.SDP_nConstraint[l];

        // ------------------------------------------------------------------
        // Decide whether to run the k1 loop in parallel.
        //
        // Threading is only safe if k1 -> i is injective within this block, because the
        // proof that bMat writes are disjoint relies on each constraint index having a
        // single owner. SDP_constraint[l] is built by appending i once per sub-block of
        // A_i that lands in block l, so a repeat is possible in principle. Check it
        // rather than assume it, and fall back to serial if it does not hold.
        //
        // Also require enough work to be worth a fork/join, in the spirit of SDPB's
        // minimal_split_factor.
        // ------------------------------------------------------------------
        bool injective = true;
#ifdef _OPENMP
        {
            std::vector<char> seen(m, 0);
            for (int k = 0; k < nConstraint; ++k) {
                const int ii = inputData.SDP_constraint[l][k];
                if (ii < 0 || ii >= m || seen[ii]) {
                    injective = false;
                    break;
                }
                seen[ii] = 1;
            }
        }
        bool anyF12 = false;
        for (int k = 0; k < nConstraint; ++k) {
            const FormulaType f = useFormula[inputData.SDP_constraint[l][k] * SDP_nBlock + l];
            if (f == F1 || f == F2) {
                anyF12 = true;
                break;
            }
        }
        // Leave k1 serial on blocks where threading it measurably loses.
        //
        // NOTE (2026-08-04, revised 2026-08-05): the name below and this rule were
        // inherited from the dd fork, where Rgemm IS threaded. Until 2026-08-05 this fork
        // had no threaded gemm at all, so nothing "owned" the parallelism here and the
        // flag meant only "this block is better left serial than k1-threaded". Measured on
        // thanos then, 8 threads, stock gate vs gate forced off: gpp124-1 95.57 vs 95.65 s,
        // theta1 8.17 vs 8.17, truss5 25.71 vs 25.71, theta3 1771.92 vs 1767.81 --
        // identical iterations and objectives throughout. An instrumented build confirms
        // the gate does flip `par` from 0 to 1; the runtime did not move because
        // gpp124-1's bMat cost sits in a few F1 constraints and schedule(dynamic,1) cannot
        // split one constraint's work.
        //
        // mpack/Rgemm_NN_omp.cpp now threads the NN case, and the per-constraint setup
        // gemm is NN, so leaving a block serial here really does hand its work to Rgemm --
        // the condition this gate was written for holds in this fork for the first time.
        // All the numbers above predate that and no longer describe the trade. RE-MEASURE
        // before changing the constant, and re-measure it on qd: the dd values do not
        // transfer.
        // Threading k1 on such a block makes each blockDim^3 gemm serial inside a
        // thread; on this backend that is not obviously worse or better (see below).
        const double setup_gemm =
            (double)xMat.nRow * (double)xMat.nRow * (double)xMat.nRow;
        // Condition (b): is there abundant k1 work relative to the block dimension?
        // This compares constraint count against block dimension and nothing else; it
        // does not total the setup gemms and weigh them against the k1 x k2 pair work,
        // which is what a real cost model would do.
        //
        // MEASURED ON THIS BACKEND (thanos, 8 threads, pinned, median of 3), stock gate
        // versus the gate forced off, i.e. k1 threading allowed everywhere:
        //   gpp124-1  95.57 vs 95.65 s      theta1  8.17 vs 8.17 s
        //   truss5    25.71 vs 25.71 s      theta3  1771.92 vs 1767.81 s
        // Identical iteration counts and objectives throughout. An instrumented build
        // confirms the gate really does flip `par` from 0 to 1 on gpp124-1; the wall
        // time does not move because that problem's bMat cost sits in a few F1
        // constraints and schedule(dynamic,1) cannot split one constraint's work.
        //
        // So on qd this gate is currently INERT. It is retained unchanged only because
        // changing it is equally unmeasurable; it is not evidence that the rule is right.
        // Re-derive it with fresh qd measurements once mpack has a threaded Rgemm --
        // until then there is no parallelism for any block to "own".
        const bool enough_k1_work =
            (double)nConstraint >= 2.0 * (double)xMat.nRow;
        const bool prefer_serial_block = anyF12 && (setup_gemm >= SDPA_OMP_PREFER_SERIAL_BLOCK) &&
                                      !enough_k1_work;
        const bool par = injective && !prefer_serial_block && nConstraint >= SDPA_OMP_MIN_CONSTRAINTS &&
                         (double)nConstraint * (double)nConstraint * (double)xMat.nRow >= SDPA_OMP_MIN_BMAT_WORK;

        // Cap the team by the work actually available. There are exactly nConstraint k1
        // tasks, so a larger team only pays fork/join cost and privatises scratch for
        // workers that will never be handed a task. This is reachable in practice: the
        // work threshold admits blocks with as few as SDPA_OMP_MIN_CONSTRAINTS (8)
        // constraints, which on a 24-core machine would otherwise start 24 threads.
        int max_threads = omp_get_max_threads();
        if (max_threads > nConstraint)
            max_threads = nConstraint < 1 ? 1 : nConstraint;

        // Then cap so privatising work1/work2 cannot exceed the memory budget.
        // Only relevant when the block actually has F1/F2 constraints; F3 needs no scratch.
        if (anyF12 && max_threads > 1) {
            const double per_thread_mb =
                2.0 * (double)work1_master.nRow * (double)work1_master.nCol *
                sdpa_omp_bytes_per_elem() / 1048576.0;
            if (per_thread_mb > 0.0) {
                const int allowed = 1 + (int)(SDPA_OMP_MAX_PRIV_MB / per_thread_mb);
                if (allowed < max_threads)
                    max_threads = allowed < 1 ? 1 : allowed;
            }
        }
#else
        const bool par = false;
        const bool anyF12 = true;
        (void)injective;
#endif

        double acc_pre = 0.0, acc_f1 = 0.0, acc_f2 = 0.0, acc_f3 = 0.0;
#if QD_SIMD_HAVE_AVX2 && defined(_OPENMP)
        // Group independent F3 entries of similar length to reduce masked
        // lanes. Each output entry keeps its original order of summation.
        std::vector<int> byLength;
        if (injective && nConstraint >= 64 && qd_simd::level() >= 2) {
            std::vector<int> lengths(nConstraint);
            for (int k = 0; k < nConstraint; ++k) {
                const int i = inputData.SDP_constraint[l][k];
                lengths[k] = inputData.A[i].SDP_sp_block[inputData.SDP_blockIndex[l][k]].NonZeroCount;
            }
            if (*std::min_element(lengths.begin(), lengths.end()) != *std::max_element(lengths.begin(), lengths.end())) {
                byLength.resize(nConstraint);
                for (int k = 0; k < nConstraint; ++k) byLength[k] = k;
                std::stable_sort(byLength.begin(), byLength.end(), [&](int a, int b) { return lengths[a] < lengths[b]; });
            }
        }
#endif

        // The body is a lambda so that the SERIAL path can run without entering any
        // OpenMP construct at all. This matters: "#pragma omp parallel if(false)" still
        // creates a parallel region (a team of one), which makes every inner Rgemm call
        // *nested* -- and nested parallelism is off by default, so the NN kernel's own
        // threading would be silently disabled.
        //
        // (2026-08-05: the previous version of this comment quoted "7.7x in bMat,
        // 0.035s -> 0.269s on gpp124-1". Those were dd measurements copied wholesale into
        // this fork -- gpp124-1 was never in qd's own corpus, and the surrounding copied
        // triple was already found to be ~25x too fast for quad-double. They are deleted
        // rather than re-derived; the structural argument above stands on its own and did
        // not depend on them. The claim they were attached to has ALSO only just become
        // true here: before mpack/Rgemm_NN_omp.cpp existed there was no Rgemm threading to
        // lose, so the lambda was correct for a different reason than the one stated.)
        auto run_k1 = [&](int k1, DenseMatrix *w1, DenseMatrix *w2,
                          double &a_pre, double &a_f1, double &a_f2, double &a_f3,
                          bool may_need_priv, bool &owns_priv,
                          DenseMatrix &priv1, DenseMatrix &priv2) {
            // Per-thread scratch. Thread 0 (and the serial case) reuses the existing
            // per-block work matrices, so only the extra threads allocate.
                int i = inputData.SDP_constraint[l][k1];
                int ib = inputData.SDP_blockIndex[l][k1];
                int inz = inputData.A[i].SDP_sp_block[ib].NonZeroEffect;
                SparseMatrix &Ai = inputData.A[i].SDP_sp_block[ib];

                FormulaType formula = useFormula[i * SDP_nBlock + l];

                // Plain locals, not TimeStart/TimeEnd: those macros declare `static
                // double`, which would be shared across threads.
                const double t_start1 = Time::rGetUseTime();
                const double t_start2 = t_start1;

                if (may_need_priv && !owns_priv && (formula == F1 || formula == F2)) {
                    priv1.initialize(work1_master.nRow, work1_master.nCol, work1_master.type);
                    priv2.initialize(work2_master.nRow, work2_master.nCol, work2_master.type);
                    owns_priv = true;
                }
                DenseMatrix &work1 = owns_priv ? priv1 : *w1;
                DenseMatrix &work2 = owns_priv ? priv2 : *w2;

                bool hasF2Gcal = false;
                if (formula == F1) {
                    Lal::let(work1, '=', Ai, '*', invzMat);
                    Lal::let(work2, '=', xMat, '*', work1);
                } else if (formula == F2) {
                    Lal::let(work1, '=', Ai, '*', invzMat);
                    hasF2Gcal = false;
                }
                a_pre += Time::rGetUseTime() - t_start2;

#if QD_SIMD_HAVE_AVX2
                // sdpa-qd-omp-simd (GPLv2 2a, 2026-12-02): F3 entries of this row are batched
                // four (AVX2) or eight (AVX-512F) at a time into f3simd::*::calF3xN (same
                // results as calF3; see sdpa_f3simd.inc). Each batched entry still has exactly
                // one owner and is written once, below.
                const int f3level = (formula == F3) ? qd_simd::level() : 0;
                const int f3lanes = (f3level >= 5) ? 8 : (f3level >= 2) ? 4 : 0;
                SparseMatrix *f3A[8] = {NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL};
                int f3row[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                int f3col[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                int f3n = 0;
                auto f3flush = [&]() {
                    if (f3n == 0) return;
                    qd_real v[8];
                    if (f3lanes == 8)
                        f3simd::avx512::calF3xN(v, f3n, xMat, invzMat, Ai, f3A);
                    else
                        f3simd::avx2::calF3xN(v, f3n, xMat, invzMat, Ai, f3A);
                    if (f3CheckRequested()) {
                        for (int t = 0; t < f3n; ++t) {
                            qd_real s;
                            calF3(s, work1, work2, xMat, invzMat, Ai, *f3A[t]);
                            if (memcmp(&s, &v[t], sizeof(qd_real)) != 0) {
                                fprintf(stderr, "SDPA_F3_CHECK: SIMD F3 differs from calF3 at bMat(%d,%d): "
                                        "%a %a %a %a vs %a %a %a %a\n", f3row[t], f3col[t],
                                        v[t][0], v[t][1], v[t][2], v[t][3], s[0], s[1], s[2], s[3]);
                                abort();
                            }
                        }
                        f3CheckCount(f3n);
                    }
                    for (int t = 0; t < f3n; ++t)
                        bMat.de_ele[f3row[t] + m * f3col[t]] += v[t];
                    f3n = 0;
                };
#endif
                for (int slot = 0; slot < nConstraint; ++slot) {
                    int k2 = slot;
#if QD_SIMD_HAVE_AVX2 && defined(_OPENMP)
                    if (f3lanes && !byLength.empty()) k2 = byLength[slot];
#endif
                    int j = inputData.SDP_constraint[l][k2];
                    int jb = inputData.SDP_blockIndex[l][k2];
                    int jnz = inputData.A[j].SDP_sp_block[jb].NonZeroEffect;
                    SparseMatrix &Aj = inputData.A[j].SDP_sp_block[jb];

                    // Select the formula A[i] or the formula A[j].
                    // Use formula that has more NonZeroEffects than others.
                    // We must calculate i==j.
                    // This test is also what makes the bMat writes below disjoint across
                    // k1: it gives each unordered pair {i,j} exactly one owner.
                    if ((inz < jnz) || ((inz == jnz) && (i < j))) {
                        continue;
                    }

#if QD_SIMD_HAVE_AVX2
                    if (f3lanes) {
                        f3A[f3n] = &Aj;
                        f3row[f3n] = (i > j) ? i : j;
                        f3col[f3n] = (i > j) ? j : i;
                        if (++f3n == f3lanes) f3flush();
                        continue;
                    }
#endif
                    qd_real value;
                    switch (formula) {
                    case F1:
                        calF1(value, work2, Aj);
                        break;
                    case F2:
                        calF2(value, work1, work2, xMat, Aj, hasF2Gcal);
                        break;
                    case F3:
                        calF3(value, work1, work2, xMat, invzMat, Ai, Aj);
                        break;
                    } // end of switch
                    // Write the LOWER triangle only (row >= col).
                    //
                    // Every consumer of the dense bMat is Lower-only: Rpotrf("Lower") in
                    // Lal::choleskyFactorWithAdjust, and the two Rtrsv("Lower") in
                    // Lal::solveSystems that the '/' operator dispatches to. The strict
                    // upper half was therefore accumulated on every iteration and never
                    // read. The one routine that would read it, Newton::permuteMat, has
                    // no call sites -- see the note on its definition below.
                    //
                    // Disjointness across k1 is unchanged: the (inz, i) vs (jnz, j) test
                    // above gives each unordered pair {i, j} exactly one owner, and this
                    // writes a strict subset of what that owner wrote before.
                    const int brow = (i > j) ? i : j;
                    const int bcol = (i > j) ? j : i;
                    bMat.de_ele[brow + m * bcol] += value;
                } // end of 'for (int j)'
#if QD_SIMD_HAVE_AVX2
                f3flush(); // the last batched entries of this row, if any
#endif

                const double t = Time::rGetUseTime() - t_start1;
                switch (formula) {
                case F1:
                    a_f1 += t;
                    break;
                case F2:
                    a_f2 += t;
                    break;
                case F3:
                    a_f3 += t;
                    break;
                }
        }; // end of run_k1 lambda

        // Decide AFTER every cap, not before. `par` is computed from the work thresholds,
        // but max_threads is then reduced by the constraint count and the scratch-memory
        // budget, and either can bring it to 1. Entering `omp parallel num_threads(1)`
        // creates a team of one, which is exactly the case the serial path below exists to
        // avoid: it makes any inner Rgemm call nested, and nested parallelism is off by
        // default, so the NN kernel's threading is silently lost. That is most likely to
        // bite large blocks, where the memory cap does reduce the team.
        // (2026-08-05: this used to say "large GMP blocks" -- a stray reference to a
        // different fork, in a file that only ever builds against quad-double.)
        // !omp_in_parallel() additionally keeps this correct if the routine is ever reached
        // from an enclosing parallel region.
        // The WHOLE decision is inside the guard: max_threads exists only when _OPENMP is
        // defined, so referencing it outside fails to compile in a serial build.
#ifdef _OPENMP
        const bool use_parallel = par && max_threads > 1 && !omp_in_parallel();
#else
        const bool use_parallel = false;
#endif

        if (use_parallel) {
#ifdef _OPENMP
#pragma omp parallel num_threads(max_threads) reduction(+ : acc_pre, acc_f1, acc_f2, acc_f3)
#endif
            {
                // Scratch is only needed by threads other than 0, and only for F1/F2, so
                // allocate LAZILY on the first F1/F2 constraint a thread actually reaches.
                // A block may hold a handful of F1 constraints whose cost rounds to zero;
                // allocating eagerly for every thread then wastes 2*blockDim^2*32 bytes
                // each. On theta3 (blockDim 150, 24 threads) that was +15 MB for nothing.
                DenseMatrix *w1 = &work1_master;
                DenseMatrix *w2 = &work2_master;
                DenseMatrix priv1, priv2;
                bool owns_priv = false;
                bool may_need_priv = false;
#ifdef _OPENMP
                may_need_priv = (omp_get_num_threads() > 1 && omp_get_thread_num() > 0);
#endif
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (int k1 = 0; k1 < nConstraint; k1++)
                    run_k1(k1, w1, w2, acc_pre, acc_f1, acc_f2, acc_f3,
                           may_need_priv, owns_priv, priv1, priv2);
                if (owns_priv) {
                    priv1.terminate();
                    priv2.terminate();
                }
            }
        } else {
            // No OpenMP construct at all here, so an inner Rgemm on the NN or NT
            // path keeps its own threading (mpack/Rgemm_NN_omp.cpp and, since
            // 2026-08-08, mpack/Rgemm_NT_omp.cpp). Rdot and Rgemm's TN/TT cases
            // have no threading in this fork -- there is nothing to keep for those.
            DenseMatrix priv1, priv2;
            bool owns_priv = false;
            for (int k1 = 0; k1 < nConstraint; k1++)
                run_k1(k1, &work1_master, &work2_master, acc_pre, acc_f1, acc_f2, acc_f3,
                       false, owns_priv, priv1, priv2);
        }

        com.B_PRE += acc_pre;
        com.B_F1 += acc_f1;
        com.B_F2 += acc_f2;
        com.B_F3 += acc_f3;
    }     // end of 'for (int l)'
}
void Newton::compute_bMat_sparse_SDP(InputData& inputData,
				     Solutions& currentPt,
				     WorkVariables& work,
				     ComputeTime& com)
{
  TimeStart(B_NDIAG_START1);
  TimeStart(B_NDIAG_START2);

  for (int l=0; l<SDP_nBlock; ++l) {
    DenseMatrix& xMat = currentPt.xMat.SDP_block[l];
    DenseMatrix& invzMat = currentPt.invzMat.SDP_block[l];
    DenseMatrix& work1 = work.DLS1.SDP_block[l];
    DenseMatrix& work2 = work.DLS2.SDP_block[l];
    int previous_i = -1;
    
    for (int iter = 0; iter < SDP_number[l]; iter++){
      //      TimeStart(B_NDIAG_START1);
      int i = SDP_constraint1[l][iter];
      int ib = SDP_blockIndex1[l][iter];
      SparseMatrix& Ai = inputData.A[i].SDP_sp_block[ib];
      FormulaType formula = useFormula[i*SDP_nBlock + l];
      bool hasF2Gcal;
      
      if (i != previous_i){
	// ---------------------------------------------------
	// formula = F3; // this is force change
	// ---------------------------------------------------
	TimeStart(B_NDIAG_START2);
	
	hasF2Gcal = false;
	if (formula==F1) {
	  Lal::let(work1,'=',Ai,'*',invzMat);
	  Lal::let(work2,'=',xMat,'*',work1);
	} else if (formula==F2) {
	  Lal::let(work1,'=',Ai,'*',invzMat);
	  hasF2Gcal = false;
	  // Lal::let(gMat.ele[l],'=',xMat.ele[l],'*',fMat.ele[l]);
	}
	TimeEnd(B_NDIAG_END2);
	com.B_PRE += TimeCal(B_NDIAG_START2,B_NDIAG_END2);
      }
      
      int j = SDP_constraint2[l][iter];
      int jb = SDP_blockIndex2[l][iter];
      SparseMatrix& Aj = inputData.A[j].SDP_sp_block[jb];
      
      qd_real value;
      switch (formula) {
      case F1:
	// rMessage("calF1");
	calF1(value,work2,Aj);
	break;
      case F2:
	// rMessage("calF2 ");
	calF2(value,work1,work2,xMat,Aj,hasF2Gcal);
	// calF1(value2,gMat.ele[l],A[j].ele[l]);
	// rMessage("calF2:  " << (value-value2));
	break;
      case F3:
	// rMessage("calF3");
	calF3(value,work1,work2,xMat,invzMat,Ai,Aj);
	break;
      } // end of switch
      sparse_bMat.sp_ele[SDP_location_sparse_bMat[l][iter]] += value;
      previous_i = i;
    } // end of 'for (int index)'
#if 0
    TimeEnd(B_NDIAG_END1);
    qd_real t = TimeCal(B_NDIAG_START1,B_NDIAG_END1);
    switch (formula) {
    case F1: com.B_F1 += t; break;
    case F2: com.B_F2 += t; break;
    case F3: com.B_F3 += t; break;
    }
#endif
  } // end of 'for (int l)'
}

#if 0
void Newton::compute_bMat_dense_SCOP(InputData& inputData,
				     Solutions& currentPt,
				     WorkVariables& work,
				     ComputeTime& com)
{
    rError("current version does not support SOCP");
}

void Newton::compute_bMat_sparse_SOCP(InputData& inputData,
				      Solutions& currentPt,
				      WorkVariables& work,
				      ComputeTime& com)
{
    rError("current version does not support SOCP");
}
#endif

void Newton::compute_bMat_dense_LP(InputData& inputData,
				   Solutions& currentPt,
				   WorkVariables& work,
				   ComputeTime& com)
{
  int m = currentPt.mDim;
  int LP_nBlock = inputData.LP_nBlock;

  TimeEnd(B_DIAG_START1);
  for (int l=0; l<LP_nBlock; ++l) {
    qd_real xMat = currentPt.xMat.LP_block[l];
    qd_real invzMat = currentPt.invzMat.LP_block[l];

      for (int k1=0; k1<inputData.LP_nConstraint[l]; k1++) {
	int i = inputData.LP_constraint[l][k1];
	int ib = inputData.LP_blockIndex[l][k1];
	//	int inz = inputData.A[i].LP_sp_block[ib].NonZeroEffect;
	qd_real Ai = inputData.A[i].LP_sp_block[ib];

	for (int k2=k1; k2<inputData.LP_nConstraint[l]; k2++) {
	  int j = inputData.LP_constraint[l][k2];
	  int jb = inputData.LP_blockIndex[l][k2];
	  //	  int jnz = inputData.A[j].LP_sp_block[jb].NonZeroEffect;
	  qd_real Aj = inputData.A[j].LP_sp_block[jb];

	  qd_real value;
	  value = xMat * invzMat * Ai * Aj;

	  // Lower triangle only -- see compute_bMat_dense_SDP above.
	  const int brow = (i > j) ? i : j;
	  const int bcol = (i > j) ? j : i;
	  bMat.de_ele[brow + m*bcol] += value;
	} // end of 'for (int j)'
      } // end of 'for (int i)'
  } // end of 'for (int l)'
  TimeEnd(B_DIAG_END1);
  com.B_DIAG += TimeCal(B_DIAG_START1,B_DIAG_END1);
}

void Newton::compute_bMat_sparse_LP(InputData& inputData,
				    Solutions& currentPt,
				    WorkVariables& work,
				    ComputeTime& com)
{
  TimeEnd(B_DIAG_START1);
  for (int l=0; l<LP_nBlock; ++l) {
    qd_real xMat = currentPt.xMat.LP_block[l];
    qd_real invzMat = currentPt.invzMat.LP_block[l];
    
    for (int iter = 0; iter < LP_number[l]; iter++){
      int i = LP_constraint1[l][iter];
      int ib = LP_blockIndex1[l][iter];
      qd_real Ai = inputData.A[i].LP_sp_block[ib];

      int j = LP_constraint2[l][iter];
      int jb = LP_blockIndex2[l][iter];
      qd_real Aj = inputData.A[j].LP_sp_block[jb];
      
      qd_real value;
      value = xMat * invzMat * Ai * Aj;
      sparse_bMat.sp_ele[LP_location_sparse_bMat[l][iter]] += value;
    } // end of 'for (int iter)
  } // end of 'for (int l)'
  TimeEnd(B_DIAG_END1);
  com.B_DIAG += TimeCal(B_DIAG_START1,B_DIAG_END1);
}



void Newton::Make_bMat(InputData& inputData,
		       Solutions& currentPt,
		       WorkVariables& work,
		       ComputeTime& com)
{
  TimeStart(START3);
  if (bMat_type == SPARSE){
    // set sparse_bMat zero 
    for (int iter=0 ; iter < sparse_bMat.NonZeroCount;++iter) {
      sparse_bMat.sp_ele[iter] = 0.0;
    }
    compute_bMat_sparse_SDP(inputData,currentPt,work,com);
    //   compute_bMat_sparse_SOCP(inputData,currentPt,work,com);
    compute_bMat_sparse_LP(inputData,currentPt,work,com);
  } else {
    // Keep this a FULL-matrix zero. Only the lower triangle is written below, but
    // leaving the strict upper half uninitialised would put indeterminate values in a
    // live allocation for no measurable gain.
    bMat.setZero();
    compute_bMat_dense_SDP(inputData,currentPt,work,com);
    //    compute_bMat_dense_SOCP(inputData,currentPt,work,com);
    compute_bMat_dense_LP(inputData,currentPt,work,com);
  }
  // rMessage("bMat =  ");
  // bMat.display();
  // sparse_bMat.display();
  TimeEnd(END3);
  com.makebMat += TimeCal(START3,END3);
}

// nakata 2004/12/01 
// WARNING: permuteMat is NOT CALLED anywhere in this tree. A whole-tree grep finds
// only this definition and the declaration in sdpa_newton.h, and the method is not
// virtual, so it cannot be reached indirectly either. It is also the only routine that
// would read the dense bMat's strict UPPER triangle: it copies arbitrary (i, j) chosen
// by ordering[]. Since 2026-08-05 the dense bMat is accumulated in its lower triangle
// only, so the strict upper half holds whatever bMat.setZero() left there, i.e. zero.
// A future caller must either mirror the lower half up first, or index with row >= col.
void Newton::permuteMat(DenseMatrix& bMat, SparseMatrix& sparse_bMat)
{
  int i,j,k;
  int mDIM = bMat.nRow;

  for (k=0; k < sparse_bMat.NonZeroCount; k++){
    i = ordering[sparse_bMat.row_index[k]];
    j = ordering[sparse_bMat.column_index[k]];
    sparse_bMat.sp_ele[k] = bMat.de_ele[i+j*mDIM];
  }
}

// nakata 2004/12/01 
void Newton::permuteVec(Vector& gVec, Vector& gVec2)
{
  int i,k;
  int mDIM = gVec2.nDim;

  for (k=0; k < mDIM; k++){
    i = ordering[k];
    gVec2.ele[k] = gVec.ele[i];
  }

}

// nakata 2004/12/01 
void Newton::reverse_permuteVec(Vector& DyVec2, Vector& DyVec)
{
  int i,k;
  int mDIM = DyVec.nDim;

  for (k=0; k < mDIM; k++){
    i = ordering[k];
    DyVec.ele[i] = DyVec2.ele[k];
  }

}

bool Newton::compute_DyVec(Newton::WHICH_DIRECTION direction,
			   InputData& inputData,
			   Solutions& currentPt,
			   WorkVariables& work,
			   ComputeTime& com)
{
  if (direction == PREDICTOR) {
    TimeStart(START3_2);
    
    if (bMat_type == SPARSE){
      bool ret = Lal::getCholesky(sparse_bMat,diagonalIndex);
      if (ret == FAILURE) {
	return FAILURE;
      }
    } else {
      bool ret = Lal::choleskyFactorWithAdjust(bMat);
      if (ret == FAILURE) {
	return FAILURE;
      }
    }
    // rMessage("Cholesky of bMat =  ");
    // bMat.display();
    // sparse_bMat.display();
    TimeEnd(END3_2);
    com.choleskybMat += TimeCal(START3_2,END3_2);
  }
  // bMat is already cholesky factorized.


  TimeStart(START4);
  if (bMat_type == SPARSE){
    permuteVec(gVec,work.DV1);
    Lal::let(work.DV2,'=',sparse_bMat,'/',work.DV1);
    reverse_permuteVec(work.DV2,DyVec);
  } else {
    Lal::let(DyVec,'=',bMat,'/',gVec);
  }
  TimeEnd(END4);
  com.solve += TimeCal(START4,END4);
  // rMessage("DyVec =  ");
  // DyVec.display();
  return _SUCCESS;
}

void Newton::compute_DzMat(InputData& inputData,
			   Residuals& currentRes,
			   Phase& phase,
			   ComputeTime& com)
{
  TimeStart(START_SUMDZ);
  inputData.multi_plusToA(DyVec, DzMat);
  Lal::let(DzMat,'=',DzMat,'*',&MMONE);
  if (phase.value == SolveInfo:: pFEAS
      || phase.value == SolveInfo::noINFO) {
    Lal::let(DzMat,'=',DzMat,'+',currentRes.dualMat);
  }
  TimeEnd(END_SUMDZ);
  com.sumDz += TimeCal(START_SUMDZ,END_SUMDZ);
}

void Newton::compute_DxMat(Solutions& currentPt,
			   WorkVariables& work,
			   ComputeTime& com)
{
  TimeStart(START_DX);
  // work.DLS1 = dX dZ Z^{-1}
  Jal::ns_jordan_triple_product(work.DLS1,currentPt.xMat,DzMat,
				currentPt.invzMat,work.DLS2);
  // dX = R Z^{-1} - dX dZ Z^{-1}
  Lal::let(DxMat,'=',r_zinvMat,'+',work.DLS1,&MMONE);
  TimeEnd(END_DX);
  TimeStart(START_SYMM);
  Lal::getSymmetrize(DxMat);
  TimeEnd(END_SYMM);
  // rMessage("DxMat =  ");
  // DxMat.display();
  com.makedX += TimeCal(START_DX,END_DX);
  com.symmetriseDx += TimeCal(START_SYMM,END_SYMM);
}


bool Newton::Mehrotra(Newton::WHICH_DIRECTION direction,
		      InputData& inputData,
		      Solutions& currentPt,
		      Residuals& currentRes,
		      AverageComplementarity& mu,
		      DirectionParameter& beta,
		      Switch& reduction,
		      Phase& phase,
		      WorkVariables& work,
		      ComputeTime& com)
{
  //   rMessage("xMat, yVec, zMat =  ");
  //   currentPt.xMat.display();
  //   currentPt.yVec.display();
  //   currentPt.zMat.display();

  Make_gVec(direction, inputData, currentPt, currentRes,
	    mu, beta, phase, work, com);

  if (direction == PREDICTOR) {
    Make_bMat(inputData, currentPt, work, com);
  }

  //rMessage("gVec, bMat =  ");
  //  gVec.display();
  //  bMat.display();
  //  sparse_bMat.display();  // 
  //  display_sparse_bMat();  // with reverse ordering

  bool ret = compute_DyVec(direction, inputData, currentPt, work, com);
  if (ret == FAILURE) {
    return FAILURE;
  }
  //  rMessage("cholesky factorization =  ");
  //  sparse_bMat.display();

  TimeStart(START5);

  compute_DzMat(inputData, currentRes, phase, com);
  compute_DxMat(currentPt, work, com);

  TimeEnd(END5);
  com.makedXdZ += TimeCal(START5,END5);

  // rMessage("DxMat, DyVec, DzMat =  ");
  //   DxMat.display();
  //   DyVec.display();
  //   DzMat.display();

  return true;
}

void Newton::display(FILE* fpout)
{
  if (fpout == NULL) {
    return;
  }

  fprintf(fpout,"rNewton.DxMat = \n");
  DxMat.display(fpout);
  fprintf(fpout,"rNewton.DyVec = \n");
  DyVec.display(fpout);
  fprintf(fpout,"rNewton.DzMat = \n");
  DzMat.display(fpout);
}

void Newton::display_index(FILE* fpout)
{
  if (fpout == NULL) {
    return;
  }
  printf("display_index: %d %d %d\n",SDP_nBlock,SOCP_nBlock,LP_nBlock);

  for (int b=0; b<SDP_nBlock; b++){
    printf("SDP:%dth block\n",b);
    for (int i=0; i<SDP_number[b]; i++){
      printf("cons1:%d const2:%d block1:%d block2:%d sp_bMat:%d \n",
	     SDP_constraint1[b][i],SDP_constraint2[b][i],
	     SDP_blockIndex1[b][i],SDP_blockIndex2[b][i], 
	     SDP_location_sparse_bMat[b][i]);
    }
  }

  for (int b=0; b<SOCP_nBlock; b++){
    printf("SOCP:%dth block\n",b);
    for (int i=0; i<SOCP_number[b]; i++){
      printf("cons1:%d const2:%d block1:%d block2:%d sp_bMat:%d \n",
	     SOCP_constraint1[b][i],SOCP_constraint2[b][i],
	     SOCP_blockIndex1[b][i],SOCP_blockIndex2[b][i], 
	     SOCP_location_sparse_bMat[b][i]);
    }
  }

  for (int b=0; b<LP_nBlock; b++){
    printf("LP:%dth block\n",b);
    for (int i=0; i<LP_number[b]; i++){
      printf("cons1:%d const2:%d block1:%d block2:%d sp_bMat:%d \n",
	     LP_constraint1[b][i],LP_constraint2[b][i],
	     LP_blockIndex1[b][i],LP_blockIndex2[b][i], 
	     LP_location_sparse_bMat[b][i]);
    }

  }

}

void Newton::display_sparse_bMat(FILE* fpout)
{
  if (fpout == NULL) {
    return;
  }
  fprintf(fpout,"{");
  for (int index=0; index<sparse_bMat.NonZeroCount; ++index) {
    int i        = sparse_bMat.row_index[index];
    int j        = sparse_bMat.column_index[index];
    qd_real value = sparse_bMat.sp_ele[index];
    int ii = ordering[i];
    int jj = ordering[j];
    fprintf(fpout,"val[%d,%d] = %e\n", ii,jj,value.x[0]);
  }
  fprintf(fpout,"}\n");
}


}

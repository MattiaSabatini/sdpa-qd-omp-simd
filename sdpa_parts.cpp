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

/* MODIFIED from upstream (GPLv2 2a notice), 2026-07-31: per-formula bMat timers reported as worker-seconds. See git log. */
/* MODIFIED from upstream (GPLv2 2a notice), 2026-08-04: every parameter-file conversion is checked; a malformed entry is diagnosed instead of leaving the default in place. See git log. */
/* MODIFIED from upstream (GPLv2 2a notice), 2026-08-05: MehrotraCorrector computes C.DxMat and b.DyVec once instead of twice. See git log. */
/* MODIFIED from upstream (GPLv2 2a notice), 2026-12-05, sdpa-qd-omp-simd: with OpenMP, StepLength::computeStepLength computes the minimum eigenvalue of each (side, block) pair on its own thread, with the serial operations of Jal::getMinEigen, and takes the minimum in the original block order. See git log. */
#include <sdpa_parts.h>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace sdpa {

ComputeTime::ComputeTime()
{
  Predictor = 0.0;
  Corrector = 0.0;
  
  StepPredictor = 0.0;
  StepCorrector = 0.0;
  
  xMatTime = 0.0;
  zMatTime = 0.0;
  xMatzMatTime = 0.0;
  invzMatTime = 0.0;
  
  EigxMatTime = 0.0;
  EigzMatTime = 0.0;
  EigxMatzMatTime = 0.0;

  makebMat = 0.0;
  B_DIAG   = 0.0;
  B_F1     = 0.0;
  B_F2     = 0.0;
  B_F3     = 0.0;
  B_PRE    = 0.0;

  makegVecMul = 0.0;
  makegVec = 0.0;
  makerMat = 0.0;
  choleskybMat = 0.0;
  
  solve    = 0.0;
  sumDz    = 0.0;
  makedX    = 0.0;
  symmetriseDx = 0.0;
  makedXdZ = 0.0;
  updateRes = 0.0;

  MainLoop  = 0.0;
  FileRead  = 0.0;
  FileCheck = 0.0;
  FileChange= 0.0;
  TotalTime = 0.0;
}

ComputeTime::~ComputeTime()
{
  // Nothing needs.
}


void ComputeTime::display(FILE* fpout)
{
  if (fpout == NULL) {
    return;
  }
  fprintf(fpout,"\n");
  #if 0
  if (TotalTime <= 0.0) {
    return;
  }
  #endif
  fprintf(fpout, "                         Time(sec) ");
  fprintf(fpout," Ratio(%% : MainLoop) \n");
  fprintf(fpout, " Predictor time  =       %f,  %f\n",
	  Predictor, Predictor/MainLoop*100.0);
  fprintf(fpout, " Corrector time  =       %f,  %f\n",
	  Corrector, Corrector/MainLoop*100.0);
  fprintf(fpout, " Make bMat time  =       %f,  %f\n",
	  makebMat, makebMat/MainLoop*100.0);
  fprintf(fpout, " Make bDia time  =       %f,  %f\n",
	  B_DIAG,B_DIAG/MainLoop*100.0);
  fprintf(fpout, " Make bF1  wsec  =       %f   (worker-s, summed over threads)\n", B_F1);
  fprintf(fpout, " Make bF2  wsec  =       %f   (worker-s, summed over threads)\n", B_F2);
  fprintf(fpout, " Make bF3  wsec  =       %f   (worker-s, summed over threads)\n", B_F3);
  fprintf(fpout, " Make bPRE wsec  =       %f   (worker-s, summed over threads)\n", B_PRE);
  fprintf(fpout, " Make rMat time  =       %f,  %f\n",
	  makerMat, makerMat/MainLoop*100.0);
  fprintf(fpout, " Make gVec Mul   =       %f,  %f\n",
	  makegVecMul, makegVecMul/MainLoop*100.0);
  fprintf(fpout, " Make gVec time  =       %f,  %f\n",
	  makegVec, makegVec/MainLoop*100.0);
  fprintf(fpout, " Cholesky bMat   =       %f,  %f\n",
	  choleskybMat, choleskybMat/MainLoop*100.0);
  fprintf(fpout, " Ste Pre time    =       %f,  %f\n",
	  StepPredictor, StepPredictor/MainLoop*100.0);
  fprintf(fpout, " Ste Cor time    =       %f,  %f\n",
	  StepCorrector, StepCorrector/MainLoop*100.0);
  fprintf(fpout, " solve           =       %f,  %f\n",
	  solve, solve/MainLoop*100.0);
  fprintf(fpout, " sumDz           =       %f,  %f\n",
  	  sumDz, sumDz/MainLoop*100.0);
  fprintf(fpout, " makedX          =       %f,  %f\n",
  	  makedX, makedX/MainLoop*100.0);
  fprintf(fpout, " symmetriseDx    =       %f,  %f\n",
  	  symmetriseDx, symmetriseDx/MainLoop*100.0);
  fprintf(fpout, " makedXdZ        =       %f,  %f\n",
	  makedXdZ, makedXdZ/MainLoop*100.0);
  fprintf(fpout, " xMatTime        =       %f,  %f\n",
	  xMatTime, xMatTime/MainLoop*100.0);
  fprintf(fpout, " zMatTime        =       %f,  %f\n",
	  zMatTime, zMatTime/MainLoop*100.0);
  fprintf(fpout, " invzMatTime     =       %f,  %f\n",
  	  invzMatTime, invzMatTime/MainLoop*100.0);
  fprintf(fpout, " xMatzMatTime    =       %f,  %f\n",
	  xMatzMatTime, xMatzMatTime/MainLoop*100.0);
  fprintf(fpout, " EigxMatTime     =       %f,  %f\n",
	  EigxMatTime, EigxMatTime/MainLoop*100.0);
  fprintf(fpout, " EigzMatTime     =       %f,  %f\n",
	  EigzMatTime, EigzMatTime/MainLoop*100.0);
  fprintf(fpout, " EigxMatzMatTime =       %f,  %f\n",
	  EigxMatzMatTime, EigxMatzMatTime/MainLoop*100.0);
  fprintf(fpout, " updateRes       =       %f,  %f\n",
	  updateRes, updateRes/MainLoop*100.0);
  double total_eigen = EigxMatTime + EigzMatTime + EigxMatzMatTime;
  fprintf(fpout, " EigTime         =       %f,  %f\n",
	  total_eigen, total_eigen/MainLoop*100.0);
  double sub_total_bMat = MainLoop - makebMat;
  fprintf(fpout, " sub_total_bMat  =       %f,  %f\n",
	  sub_total_bMat, sub_total_bMat/MainLoop*100.0);
  fprintf(fpout, " Main Loop       =       %f,  %f\n",
	  MainLoop, MainLoop/MainLoop*100.0);
  fprintf(fpout, " File Check      =       %f,  %f\n",
	  FileCheck, FileCheck/MainLoop*100.0);
  fprintf(fpout, " File Change     =       %f,  %f\n",
	  FileChange, FileChange/MainLoop*100.0);
  fprintf(fpout, " File Read       =       %f,  %f\n",
	  FileRead, FileRead/MainLoop*100.0);
  fprintf(fpout, " Total           =       %f,  %f\n",
	  TotalTime, TotalTime/MainLoop*100.0);
  fprintf(fpout, "\n");

  return;
}

//-------------------------------------------------------------

Parameter::Parameter()
{
  // setDefaultParameter();
}
Parameter::Parameter(FILE* parameterFile)
{
  readFile(parameterFile);
}

Parameter::~Parameter()
{
  // Nothings needs.
}

void Parameter::setDefaultParameter(Parameter::parameterType type)
{
  if (type == PARAMETER_STABLE_BUT_SLOW) {
    maxIteration =  1000;
    epsilonStar  =  1.0e-30;
    lambdaStar   =  1.0e+2;
    omegaStar    =  2.0;
    lowerBound   = -1.0e+5;
    upperBound   =  1.0e+5;
    betaStar     =  0.2;
    betaBar      =  0.4;
    gammaStar    =  0.5;
    epsilonDash  =  1.0e-30;
  }
  else if (type == PARAMETER_UNSTABLE_BUT_FAST) {
    maxIteration =  100;
    epsilonStar  =  1.0e-30;
    lambdaStar   =  1.0e+2;
    omegaStar    =  2.0;
    lowerBound   = -1.0e+5;
    upperBound   =  1.0e+5;
    betaStar     =  0.01;
    betaBar      =  0.02;
    gammaStar    =  0.98;
    epsilonDash  =  1.0e-30;
  }
  else {
    maxIteration =  200;
    epsilonStar  =  1.0e-30;
    lambdaStar   =  1.0e+4;
    omegaStar    =  2.0;
    lowerBound   = -1.0e+5;
    upperBound   =  1.0e+5;
    betaStar     =  0.1;
    betaBar      =  0.3;
    gammaStar    =  0.9;
    epsilonDash  =  1.0e-30;
  }    
}
namespace {

// The parameter file is read on top of the defaults set by setDefaultParameter(),
// so an unchecked conversion does not fail -- it silently leaves the default in
// place and the run proceeds with parameters the user never asked for. Every
// conversion is therefore checked, and the offending entry is named.
void requireParameter(int status, const char* name, int lineNumber)
{
  if (status <= 0) {
    fprintf(stderr, "SDPA parameter file: entry %d (%s) is missing or is not a number\n", lineNumber, name);
    rError("Parameter::readFile invalid entry in parameter file");
  }
}

} // namespace

void Parameter::readFile(FILE* parameterFile)
{
  requireParameter(fscanf(parameterFile,"%d%*[^\n]",&maxIteration), "maxIteration", 1);
  requireParameter(fscanf(parameterFile,"%lf%*[^\n]",&epsilonStar), "epsilonStar", 2);
  requireParameter(fscanf(parameterFile,"%lf%*[^\n]",&lambdaStar), "lambdaStar", 3);
  requireParameter(fscanf(parameterFile,"%lf%*[^\n]",&omegaStar), "omegaStar", 4);
  requireParameter(fscanf(parameterFile,"%lf%*[^\n]",&lowerBound), "lowerBound", 5);
  requireParameter(fscanf(parameterFile,"%lf%*[^\n]",&upperBound), "upperBound", 6);
  requireParameter(fscanf(parameterFile,"%lf%*[^\n]",&betaStar), "betaStar", 7);
  requireParameter(fscanf(parameterFile,"%lf%*[^\n]",&betaBar), "betaBar", 8);
  requireParameter(fscanf(parameterFile,"%lf%*[^\n]",&gammaStar), "gammaStar", 9);
  requireParameter(fscanf(parameterFile,"%lf%*[^\n]",&epsilonDash), "epsilonDash", 10);
}

void Parameter::display(FILE* fpout)
{
  if (fpout == NULL) {
    return;
  }

  fprintf(fpout, "maxIteration =    %d\n",maxIteration);
  fprintf(fpout, "epsilonStar  = %8.3e\n",epsilonStar );
  fprintf(fpout, "lambdaStar   = %8.3e\n",lambdaStar  );
  fprintf(fpout, "omegaStar    = %8.3e\n",omegaStar   );
  fprintf(fpout, "lowerBound   = %8.3e\n",lowerBound  );
  fprintf(fpout, "upperBound   = %8.3e\n",upperBound  );
  fprintf(fpout, "betaStar     = %8.3e\n",betaStar    );
  fprintf(fpout, "betaBar      = %8.3e\n",betaBar     );
  fprintf(fpout, "gammaStar    = %8.3e\n",gammaStar   );
  fprintf(fpout, "epsilonDash  = %8.3e\n",epsilonDash );
  return;
}

//----------------------------------------------------------

StepLength::StepLength()
{
  primal = 0.0;
  dual   = 0.0;

}

StepLength::~StepLength()
{
  terminate();
}


void StepLength::initialize(qd_real alphaP, qd_real alphaD)
{
  primal = alphaP;
  dual   = alphaD;
}

void StepLength::terminate()
{
  // Nothing needs.
}

qd_real StepLength::minBlockVector(BlockVector& aVec)
{
  int nBlock = aVec.nBlock;
  qd_real ret = aVec.ele[0].ele[0];
  qd_real tmp;
  int size = aVec.ele[0].nDim;
  for (int j=1; j<size; ++j) {
    tmp = aVec.ele[0].ele[j];
    if (tmp < ret) {
      ret = tmp;
    }
  }
  for (int k=1; k<nBlock; ++k) {
    size = aVec.ele[k].nDim;
    for (int j=0; j<size; ++j) {
      tmp = aVec.ele[k].ele[j];
      if (tmp < ret) {
	ret = tmp;
      }
    }
  }
  return ret;
}

#ifdef _OPENMP
namespace {

// The minimum eigenvalue of one block, exactly as the SDP loop of Jal::getMinEigen computes it
// (sdpa_jordan.cpp): Lanczos above 20 rows, otherwise L*D*L**T formed in w2/w1 and Rsyev.
// v[0..8] are the nine Lanczos vectors (out, b, r, q, qold, w, tmp, diagVec, diagVec2) and v2
// the Rsteqr/Rsyev workspace. Nothing here reads a value left in the workspaces by an earlier
// call: the Lanczos routine initialises its vectors and Rsteqr("I...") sets Q to the identity,
// and the QR branch overwrites w2, w1 and v[0] before reading them.
void stepMinEigenBlock(qd_real &value, DenseMatrix &lMat, DenseMatrix &dMat, DenseMatrix &w1, DenseMatrix &w2, Vector *v[9], Vector &v2) {
    if (dMat.nRow > 20) {
        value = Lal::getMinEigen(lMat, dMat, w1, *v[0], *v[1], *v[2], *v[3], *v[4], *v[5], *v[6], *v[7], *v[8], v2);
    } else {
        Lal::let(w2, '=', dMat, 'T', lMat);
        Lal::let(w1, '=', lMat, '*', w2);
        Lal::getMinEigenValue(w1, *v[0], v2);
        value = v[0]->ele[0];
    }
}

// What the rest of Jal::getMinEigen does with the block values: the same minimum, in the same
// order, then the LP blocks.
qd_real stepMinOverBlocks(DenseLinearSpace &lMat, DenseLinearSpace &xMat, const qd_real *sdp, int stride) {
    qd_real min = 1.0E50;
    qd_real value;
    for (int l = 0; l < xMat.SDP_nBlock; ++l) {
        value = sdp[l * stride];
        if (value < min) {
            min = value;
        }
    }
    for (int l = 0; l < xMat.SOCP_nBlock; ++l) {
        rError("getMinEigen:: current version does not support SOCP");
    }
    for (int l = 0; l < xMat.LP_nBlock; ++l) {
        value = xMat.LP_block[l] * lMat.LP_block[l] * lMat.LP_block[l];
        if (value < min) {
            min = value;
        }
    }
    return min;
}

// Workspaces for the dual side, so that it can run next to the primal side, which keeps using
// `work`. A Lanczos block of the dual side takes work.DLS2's block as its Q (the primal side
// uses work.DLS1's and never touches DLS2 on that path), so only the vectors and the matrices
// of the blocks of at most 20 rows are new: O(n) per block, plus 2*20*20 elements at most.
struct DualEigScratch {
    int nBlock;
    int *size;
    BlockVector bv[9];
    BlockVector bv2;
    DenseMatrix *w1;
    DenseMatrix *w2;
    explicit DualEigScratch(DenseLinearSpace &x) : nBlock(x.SDP_nBlock), size(new int[x.SDP_nBlock]), w1(new DenseMatrix[x.SDP_nBlock]), w2(new DenseMatrix[x.SDP_nBlock]) {
        int *ws = new int[nBlock];
        for (int l = 0; l < nBlock; ++l) {
            size[l] = x.SDP_block[l].nRow;
            ws[l] = 3 * size[l] - 1 > 1 ? 3 * size[l] - 1 : 1; // as SDP2_BV1 in WorkVariables::initialize
        }
        for (int i = 0; i < 9; ++i) {
            bv[i].initialize(nBlock, size);
        }
        bv2.initialize(nBlock, ws);
        delete[] ws;
        for (int l = 0; l < nBlock; ++l) {
            if (size[l] <= 20) {
                w1[l].initialize(size[l], size[l], DenseMatrix::DENSE);
                w2[l].initialize(size[l], size[l], DenseMatrix::DENSE);
            }
        }
    }
    ~DualEigScratch() {
        delete[] w1;
        delete[] w2;
        delete[] size;
    }
    bool fits(DenseLinearSpace &x) const {
        if (x.SDP_nBlock != nBlock) {
            return false;
        }
        for (int l = 0; l < nBlock; ++l) {
            if (x.SDP_block[l].nRow != size[l]) {
                return false;
            }
        }
        return true;
    }
};

// Returns false, having done nothing, when the serial code should run instead.
bool computeStepLengthThreaded(StepLength &step, Solutions &currentPt, Newton &newton, WorkVariables &work, ComputeTime &com) {
    DenseLinearSpace &lX = currentPt.invCholeskyX, &dX = newton.DxMat;
    DenseLinearSpace &lZ = currentPt.invCholeskyZ, &dZ = newton.DzMat;
    const int nB = dX.SDP_nBlock;
    const int nthreads = omp_get_max_threads();
    if (nB < 1 || nthreads < 2 || omp_in_parallel() || dZ.SDP_nBlock != nB) {
        return false;
    }
    static DualEigScratch *dual = NULL;
    if (dual == NULL || !dual->fits(dX)) {
        delete dual;
        dual = new DualEigScratch(dX);
    }

    const double t0 = Time::rGetUseTime();
    // vals[2*l] and vals[2*l+1]: the primal and dual value of block l.
    const int items = 2 * nB;
    qd_real *vals = new qd_real[items];
    double tx = 0.0, tz = 0.0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads < items ? nthreads : items) reduction(+ : tx, tz)
    for (int k = 0; k < items; ++k) {
        const int l = k / 2;
        const double ts = Time::rGetUseTime();
        if (k % 2 == 0) {
            Vector *v[9] = {&work.SDP_BV1.ele[l], &work.SDP_BV2.ele[l], &work.SDP_BV3.ele[l], &work.SDP_BV4.ele[l], &work.SDP_BV5.ele[l], &work.SDP_BV6.ele[l], &work.SDP_BV7.ele[l], &work.SDP_BV8.ele[l], &work.SDP_BV9.ele[l]};
            stepMinEigenBlock(vals[k], lX.SDP_block[l], dX.SDP_block[l], work.DLS1.SDP_block[l], work.DLS2.SDP_block[l], v, work.SDP2_BV1.ele[l]);
            tx += Time::rGetUseTime() - ts;
        } else {
            Vector *v[9];
            for (int i = 0; i < 9; ++i) {
                v[i] = &dual->bv[i].ele[l];
            }
            DenseMatrix &w1 = dZ.SDP_block[l].nRow > 20 ? work.DLS2.SDP_block[l] : dual->w1[l];
            stepMinEigenBlock(vals[k], lZ.SDP_block[l], dZ.SDP_block[l], w1, dual->w2[l], v, dual->bv2.ele[l]);
            tz += Time::rGetUseTime() - ts;
        }
    }

    // The rest of StepLength::computeStepLength, unchanged.
    qd_real alphaBD = 100.0;
    qd_real minxInvDxEigenValue;
    minxInvDxEigenValue = stepMinOverBlocks(lX, dX, vals, 2);
    if (-minxInvDxEigenValue > 1.0 / alphaBD) {
        step.primal = -1.0 / minxInvDxEigenValue;
        // the limint of primal steplength
    } else {
        step.primal = alphaBD;
    }
    qd_real minzInvDzEigenValue;
    minzInvDzEigenValue = stepMinOverBlocks(lZ, dZ, vals + 1, 2);
    if (-minzInvDzEigenValue > 1.0 / alphaBD) {
        step.dual = -1.0 / minzInvDzEigenValue;
        // the limint of dual steplength
    } else {
        step.dual = alphaBD;
    }
    delete[] vals;

    // The two sides overlap, so their wall time is shared out in proportion to their work.
    const double wall = Time::rGetUseTime() - t0;
    const double fx = tx + tz > 0.0 ? tx / (tx + tz) : 0.5;
    com.EigxMatTime += wall * fx;
    com.EigzMatTime += wall * (1.0 - fx);
    return true;
}

} // namespace
#endif // _OPENMP

void StepLength::computeStepLength(Solutions& currentPt,
				   Newton& newton,
				   WorkVariables& work,
				   ComputeTime& com)
{
#ifdef _OPENMP
    // The primal and dual sides and the blocks are independent: one thread per (side, block),
    // each with the serial operations of Jal::getMinEigen, then the minimum in block order.
    if (computeStepLengthThreaded(*this, currentPt, newton, work, com)) {
        return;
    }
#endif
  qd_real alphaBD = 100.0;
  // calculate  eigenvalues of X^{-1} dX
  TimeStart(START1);
  // rMessage("invCholeskyX=");
  // currentPt.invCholeskyX.display();
  // rMessage("Dx=");
  // newton.DxMat.display();
  qd_real minxInvDxEigenValue;
  #define ALL_EIGEN 0
  #if ALL_EIGEN
  Lal::let(work.DLS2,'=',newton.DxMat,'T',currentPt.invCholeskyX);
  Lal::let(work.DLS1,'=',currentPt.invCholeskyX,'*',work.DLS2);
  // rMessage("LDxLT=");
  // workMat1.display();
  // rMessage("eigen test");
  Lal::getMinEigenValue(work.DLS1,xInvDxEigenValues,workVec);
  minxInvDxEigenValue = minBlockVector(xInvDxEigenValues);
  // rMessage("minxInvDxEigenValue = " << minxInvDxEigenValue);
  #else
  minxInvDxEigenValue
    = Jal::getMinEigen(currentPt.invCholeskyX,newton.DxMat,work);
  // rMessage("minxInvDxEigenValue = " << minxInvDxEigenValue);
  #endif
  if (-minxInvDxEigenValue > 1.0 /alphaBD) {
    primal = - 1.0/minxInvDxEigenValue;
    // the limint of primal steplength
  } else {
    primal = alphaBD;
  }
  TimeEnd(END1);
  com.EigxMatTime += TimeCal(START1,END1);

  // calculate  eigenvalues of Z^{-1} dZ
  TimeStart(START2);
  // rMessage("invCholeskyZ=");
  // currentPt.invCholeskyZ.display();
  // rMessage("Dz=");
  // newton.DzMat.display();

  qd_real minzInvDzEigenValue;
  #if ALL_EIGEN
  Lal::let(work.DLS2,'=',newton.DzMat,'T',currentPt.invCholeskyZ);
  Lal::let(work.DLS1,'=',currentPt.invCholeskyZ,'*',work.DLS2);
  // rMessage("LDzLT=");
  // workMat1.display();
  // rMessage("eigen test");
  Lal::getMinEigenValue(work.DLS1,zInvDzEigenValues,workVec);
  minzInvDzEigenValue = minBlockVector(zInvDzEigenValues);
  // rMessage("minzInvDzEigenValue = " << minzInvDzEigenValue);
  #else
  minzInvDzEigenValue
    = Jal::getMinEigen(currentPt.invCholeskyZ,newton.DzMat,work);
  // rMessage("minzInvDzEigenValue = " << minzInvDzEigenValue);
  #endif
  if (-minzInvDzEigenValue > 1.0 /alphaBD) {
    dual = - 1.0/minzInvDzEigenValue;
    // the limint of dual steplength
  } else {
    dual = alphaBD;
  }
  TimeEnd(END2);
  com.EigzMatTime += TimeCal(START2,END2);
}


void StepLength::MehrotraPredictor(InputData& inputData,
				   Solutions& currentPt,
				   Phase& phase,
				   Newton& newton,
				   WorkVariables& work,
				   ComputeTime& com)
{
  #if 1
  primal = dual = 0.9;
  #else
  computeStepLength(currentPt, newton, work, com);
  #endif
  Vector& b = inputData.b;
  SparseLinearSpace& C = inputData.C;

  if (phase.value==SolveInfo::noINFO
      || phase.value==SolveInfo::dFEAS) {
    // primal is infeasible
    if (primal>1.0) {
      primal = 1.0;
    }
  } else {
    // when primal is feasible,
    // check stepP1 is effective or not.
    qd_real incPrimalObj;
    Lal::let(incPrimalObj,'=',C,'.',newton.DxMat);
    if (incPrimalObj>0.0) {
      if (primal>dual) {
	primal = dual;
      }
      if (primal>1.0) {
	primal = 1.0;
      }
    }
  }
  if (phase.value==SolveInfo::noINFO
      || phase.value==SolveInfo::pFEAS) {
    // dual is infeasible
    if (dual>1.0) {
      dual = 1.0;
    }
  } else {
    // when dual is feasible
    // check stepD1 is effective or not.
    qd_real incDualObj;
    Lal::let(incDualObj,'=',b,'.',newton.DyVec);
    if(incDualObj<0.0) {
      if (dual>primal) {
	dual = primal;
      }
      if (dual>1.0) {
	dual = 1.0;
      }
    }
  }
}

void StepLength::MehrotraCorrector(InputData& inputData,
				   Solutions& currentPt,
				   Phase& phase,
				   Switch& reduction,
				   Newton& newton,
				   AverageComplementarity& mu,
				   RatioInitResCurrentRes& theta,
				   WorkVariables& work,
				   Parameter& param,
				   ComputeTime& com)
{

  qd_real xi      = 3.0;
  
  Vector& b = inputData.b;
  SparseLinearSpace& C = inputData.C;
  int nDim = currentPt.nDim;

  // 2026-08-05 ("C9"): compute C.DxMat and b.DyVec once instead of twice.
  //
  // Upstream declared incPrimalObj / incDualObj inside the two else-branches below, let
  // them die there, and then redeclared and RECOMPUTED both inside the pdFEAS block at
  // the end of this function. Under phase == pdFEAS both else-branches run, so both dot
  // products were evaluated twice per corrector step. Hoisting the declarations here is
  // what makes the second evaluation removable at all -- deleting the recomputation
  // without hoisting would not compile.
  //
  // Reuse is bit-safe: nothing between the first evaluation and the pdFEAS block writes
  // to newton.DxMat, newton.DyVec, inputData.C or inputData.b (computeStepLength runs
  // before all of it, and Lal::getInnerProduct is read-only on its operands), so the
  // same operands are re-read and the same value is produced. Under any phase other than
  // pdFEAS the trailing block never runs and there was no duplication to remove.
  //
  // Zero-initialised deliberately. They are only READ under pdFEAS, where both branches
  // above are guaranteed to have assigned them, but this project has already been bitten
  // by uninitialised stack reads and an unwritten qd_real here would be one.
  qd_real incPrimalObj = 0.0;
  qd_real incDualObj   = 0.0;

  computeStepLength(currentPt, newton, work, com);
  // adjust steplength with param.gammaStar
  // param.gammaStar = 0.5;
  primal = param.gammaStar * primal;
  dual   = param.gammaStar * dual;
  // rMessage("primal = " << primal);
  // rMessage("dual = " << dual);
  // rMessage("phase = ");
  // phase.display();
  
  if (phase.value==SolveInfo::noINFO
      || phase.value==SolveInfo::dFEAS) {
    // primal is infeasible.
    if (primal>1.0) {
      primal = 1.0;
    }
  } else {
    Lal::let(incPrimalObj,'=',C,'.',newton.DxMat);
    if(incPrimalObj>0.0) {
      // when primal is feasible
      // check stepD1 is effective or not.
      if (primal>dual) {
	primal = dual;
      }
      if (primal>1.0) {
	primal = 1.0;
      }
    }
  }
  if (phase.value==SolveInfo::noINFO
      || phase.value==SolveInfo::pFEAS) {
    // dual is infeasible
    if (dual>1.0) {
      dual = 1.0;
    }
  } else {
    // when dual is feasible
    // check stepD1 is effective or not.
    Lal::let(incDualObj,'=',b,'.',newton.DyVec);
    if(incDualObj<0.0) {
      if (dual>primal) {
	// change because noneffective
	dual = primal;
      }
      if (dual>1.0) {
	dual = 1.0;
      }
    }
  }
#if 1
  // attain feasibility before mu reduction
  if (reduction.switchType==Switch::ON
      && (phase.value == SolveInfo::noINFO
	  || phase.value == SolveInfo::pFEAS
	  || phase.value == SolveInfo::dFEAS) ) {
    qd_real xMatvMat;
    Lal::let(xMatvMat,'=',currentPt.xMat,'.',newton.DzMat);
    qd_real uMatzMat;
    Lal::let(uMatzMat,'=',newton.DxMat,'.',currentPt.zMat);
    qd_real uMatvMat;
    Lal::let(uMatvMat,'=',newton.DxMat,'.',newton.DzMat);

    qd_real thetaMax = max((1.0-primal)*theta.primal,
			  (1.0-dual  )*theta.dual);
    qd_real muNew = mu.current
      + (primal*uMatzMat + dual*xMatvMat
	 + primal*dual*uMatvMat) / nDim;
    qd_real alphaMax;
    //   memo by kazuhide nakata
    //   thetaMax*mu.initial -> thetamax*thetaMax*mu.initial ???
	//    while (thetaMax*mu.initial > xi*muNew) {
	while (thetaMax*thetaMax*mu.initial > xi*muNew) {
      alphaMax = 0.95 * max(primal,dual);
      primal = min(primal,alphaMax);
      dual   = min(dual  ,alphaMax);
      thetaMax = max((1.0-primal)*theta.primal,
		     (1.0-dual  )*theta.dual);
      muNew = mu.current + (primal*uMatzMat + dual*xMatvMat
			    + primal*dual*uMatvMat) / nDim;
      // if "too short step", then break down the algorithm.
      if (primal < 1.0e-6 && dual < 1.0e-6) {
	break;
      }
    }
  }
#endif

  // 2007/09/18 kazuhide nakata
  // keep primal objective value >= dual objective value
  if (phase.value == SolveInfo::pdFEAS){
	// if (mu.current < 1.0){
	
	qd_real objValDual,objValPrimal,maxRatio;

	Lal::let(objValDual,'=',inputData.b,'.',currentPt.yVec);
	Lal::let(objValPrimal,'=',inputData.C,'.',currentPt.xMat);
	// incDualObj / incPrimalObj were already computed above from exactly these
	// operands (see the C9 note at the top of this function) -- reused, not recomputed.
	incDualObj *= dual;
	incPrimalObj *= primal;
	maxRatio = (objValDual - objValPrimal) / (incPrimalObj - incDualObj);

	if ((maxRatio > 0.0) && (maxRatio < 1.0)){
	  primal *= maxRatio;
	  dual *= maxRatio;
#if 0
	  printf("max stepsise ratio: %9.1e\n",maxRatio.x[0]);
	  printf("new stepsize  primal:%9.1e, dual:%9.1e\n",primal.x[0],dual.x[0]);
#endif
	}
  }
}

void StepLength::display(FILE* fpout)
{
  if (fpout == NULL) {
    return;
  }

  fprintf(fpout,"alpha.primal = %8.3e\n",primal.x[0]);
  fprintf(fpout,"alpha.dual   = %8.3e\n",dual.x[0]);
}

//-------------------------------------------------
DirectionParameter::DirectionParameter(qd_real betaStar)
{
  initialize(betaStar);
}

DirectionParameter::~DirectionParameter()
{
  // Nothing needs.
}

void DirectionParameter::initialize(qd_real betaStar)
{
  value = betaStar;
}

void DirectionParameter::MehrotraPredictor(Phase& phase,
					   Switch& reduction,
					   Parameter& param)
{
  const qd_real nu = 2.0;
  if (phase.value == SolveInfo::pdFEAS) {
    value = 0.0;
  } else {
    value = param.betaBar;
    if (reduction.switchType==Switch::OFF) {
      value = nu;
    }
  }
}

void DirectionParameter::
MehrotraCorrector(Phase& phase,StepLength& alpha,
		  Solutions& currentPt,Newton& newton,
		  AverageComplementarity& mu,Parameter& param)
{
  int nDim = currentPt.nDim;

  qd_real xMatvMat;
  Lal::let(xMatvMat,'=',currentPt.xMat,'.',newton.DzMat);
  qd_real uMatzMat;
  Lal::let(uMatzMat,'=',newton.DxMat,'.',currentPt.zMat);
  qd_real uMatvMat;
  Lal::let(uMatvMat,'=',newton.DxMat,'.',newton.DzMat);

  qd_real muTarget = mu.current
    + (alpha.primal*uMatzMat + alpha.dual*xMatvMat
       + alpha.primal*alpha.dual*uMatvMat) / nDim;
  // rMessage("muTarget : " << muTarget);
  value = muTarget/mu.current;
  // rMessage("muValue : " << value);
  if (value < 1.0) {
    value = value*value;
  }
  if (phase.value==SolveInfo::pdFEAS) {
    // rMessage("MehrotraCorrector : pdFEAS" << value);
    if (value < param.betaStar) {
      value = param.betaStar;
    }
    if (value > 1.0) {
      value = 1.0;
    }
  } else {
    if (value < param.betaBar) {
      value = param.betaBar;
    }
  }
  // rMessage("MehrotraCorrector : " << value);
}

void DirectionParameter::display(FILE* fpout)
{
  if (fpout == NULL) {
    return;
  }
  fprintf(fpout,"beta.value = %8.3e\n",value.x[0]);
}

//---------------------------------------------------

Switch::Switch(SwitchType switchType)
{
  initialize(switchType);
}

Switch::~Switch()
{
  // Nothing needs.
}

void Switch::initialize(SwitchType switchType)
{
  this->switchType = switchType;
}

void Switch::MehrotraPredictor(Phase& phase)
{
  if (phase.value==SolveInfo::noINFO
      || phase.value==SolveInfo::pFEAS
      || phase.value==SolveInfo::dFEAS) {
    // At least one of primal or dual is infeasible.
    switchType = ON;
  } else {
    switchType = OFF;
  }
}

void Switch::display(FILE* fpout)
{
  if (fpout == NULL) {
    return;
  }

  if (switchType == ON) {
    fprintf(fpout,"reduction.switchType == ON\n");
  } else {
    fprintf(fpout,"reduction.switchType == OFF\n");
  }
}

// ----------------------------------------

AverageComplementarity::AverageComplementarity(qd_real lambdaStar)
{
  initialize(lambdaStar);
}

AverageComplementarity::~AverageComplementarity()
{
  // Nothing needs.
}

void AverageComplementarity::initialize(qd_real lambdaStar)
{
  initial = lambdaStar*lambdaStar;
  current = initial;
  // rMessage("initial average = " << initial);
}

void AverageComplementarity::initialize(Solutions& initPt)
{
  int nDim = initPt.nDim;
  Lal::let(initial,'=',initPt.xMat,'.',initPt.zMat);
  initial /= nDim;
  current = initial;
}

void AverageComplementarity::update(Solutions& currentPt)
{
  int nDim = currentPt.nDim;
  Lal::let(current,'=',currentPt.xMat,'.',currentPt.zMat);
  current /= nDim;
}

void AverageComplementarity::display(FILE* fpout)
{
  if (fpout == NULL) {
    return;
  }

  fprintf(fpout,"mu0 = %8.3e\n",initial.x[0]);
  fprintf(fpout,"mu  = %8.3e\n",current.x[0]);
}

//--------------------------------------------------


RatioInitResCurrentRes::RatioInitResCurrentRes()
{
  primal = 0.0;
  dual   = 0.0;
}

RatioInitResCurrentRes::~RatioInitResCurrentRes()
{
  // Nothing needs.
}

RatioInitResCurrentRes::RatioInitResCurrentRes(Parameter& param,
					       Residuals& initRes)
{
  initialize(param,initRes);
}

void RatioInitResCurrentRes::initialize(Parameter& param,
					Residuals& initRes)
{
  qd_real accuracy = param.epsilonDash;
  if (initRes.normPrimalVec < accuracy) {
    primal = 0.0;
  } else {
    primal = 1.0;
  }
  if (initRes.normDualMat < accuracy) {
    dual = 0.0;
  } else {
    dual = 1.0;
  }
}

void RatioInitResCurrentRes::update(Switch& reduction,
				    StepLength& alpha)
{
  if (reduction.switchType==Switch::ON) {
    // At least one of primal or dual is infeasible
    primal = abs((1.0-alpha.primal)*primal);
    dual   = abs((1.0-alpha.dual  )*dual  );
  }
}

void RatioInitResCurrentRes::update_exact(Residuals& initRes,
					  Residuals& currentRes)
{
  if (initRes.normPrimalVec > 1.0e-10) {
    primal = currentRes.normPrimalVec / initRes.normPrimalVec;
  }
  else {
    primal = 0.0;
  }
  if (initRes.normDualMat > 1.0e-10) {
    dual = currentRes.normDualMat / initRes.normDualMat;
  }
  else {
    dual = 0.0;
  }
}

void RatioInitResCurrentRes::display(FILE* fpout)
{
  if (fpout == NULL) {
    return;
  }

  fprintf(fpout,"theta.primal = %8.3e\n",primal.x[0]);
  fprintf(fpout,"theta.dual   = %8.3e\n",dual.x[0]);
}

//---------------------------------------------------

SolveInfo::SolveInfo()
{
  rho = 0.0;
  etaPrimal = 0.0;
  etaDual   = 0.0;
  objValPrimal = 0.0;
  objValDual   = 0.0;
}

SolveInfo::SolveInfo(InputData& inputData, Solutions& currentPt, 
		     qd_real mu0, qd_real omegaStar)
{
  initialize(inputData,currentPt,mu0,omegaStar);
}

SolveInfo::~SolveInfo()
{
  // Nothing needs.
}

void SolveInfo::initialize(InputData& inputData, Solutions& currentPt, 
			   qd_real mu0, qd_real omegaStar)
{
  int nDim = currentPt.nDim;
  Vector& b = inputData.b;
  SparseLinearSpace& C = inputData.C;

  rho = 1.0;
  etaPrimal = omegaStar * nDim * mu0;
  etaDual   = omegaStar * nDim * mu0;
  Lal::let(objValPrimal,'=',C,'.',currentPt.xMat);
  Lal::let(objValDual  ,'=',b,'.',currentPt.yVec);
}

void SolveInfo::update(InputData& inputData,
		       DenseLinearSpace& initPt_xMat, 
		       DenseLinearSpace& initPt_zMat, 
		       Solutions& currentPt,
		       Residuals& currentRes,
		       AverageComplementarity& mu,
		       RatioInitResCurrentRes& theta,
		       Parameter& param)
{
  int nDim = currentPt.nDim;
  Vector& b = inputData.b;
  SparseLinearSpace& C = inputData.C;

  Lal::let(objValPrimal,'=',C,'.',currentPt.xMat);
  Lal::let(objValDual  ,'=',b,'.',currentPt.yVec);
  qd_real primal = theta.primal;
  qd_real dual   = theta.dual;
  qd_real omega  = param.omegaStar;
  rho = 0.0;
  qd_real x0z0     = nDim*mu.initial;
  qd_real xMatzMat = nDim*mu.current;
  qd_real x0zMat   = 0.0;
  qd_real xMatz0   = 0.0;
  Lal::let(x0zMat,'=',initPt_xMat,'.',currentPt.zMat);
  Lal::let(xMatz0,'=',currentPt.xMat,'.',initPt_zMat);

  qd_real accuracy = param.epsilonDash;

  if (currentRes.normPrimalVec <= accuracy) {
    // rMessage("primal accuracy");
    if (xMatz0 < etaPrimal) {
      etaPrimal = xMatz0;
    }
  }
  if (currentRes.normDualMat <= accuracy) {
    // rMessage("dual accuracy");
    if (x0zMat < etaDual) {
      etaDual = x0zMat;
    }
  }

  // primal is infeasible and dual is feasible
  if (currentRes.normPrimalVec > accuracy
      && currentRes.normDualMat <= accuracy) {
    rho = primal*x0zMat
      / ((primal+(1.0-primal)*omega)*etaDual + xMatzMat);
  }

  // primal is feasible and dual is infeasible
  if (currentRes.normPrimalVec <= accuracy
      && currentRes.normDualMat > accuracy) {
    rho = dual*xMatz0
      / ((dual+(1.0-dual)*omega)* etaPrimal + xMatzMat);
  }
  
  // primal and dual are infeasible
  if (currentRes.normPrimalVec > accuracy
      && currentRes.normDualMat > accuracy) {
    rho = (dual*xMatz0+primal*x0zMat)
      / ((primal*dual
	  + omega *(primal*(1.0-dual) + (1.0-primal)*dual))* x0z0
	 + xMatzMat);
  }
  // rMessage("eta Primal = " << etaPrimal);
  // rMessage("eta Dual = " << etaDual);
}


void SolveInfo::update(double& lambda, 
		       InputData& inputData,
		       Solutions& currentPt,
		       Residuals& currentRes,
		       AverageComplementarity& mu,
		       RatioInitResCurrentRes& theta,
		       Parameter& param)
{
  int nDim = currentPt.nDim;
  Vector& b = inputData.b;
  SparseLinearSpace& C = inputData.C;

  Lal::let(objValPrimal,'=',C,'.',currentPt.xMat);
  Lal::let(objValDual  ,'=',b,'.',currentPt.yVec);
  qd_real primal = theta.primal;
  qd_real dual   = theta.dual;
  qd_real omega  = param.omegaStar;
  rho = 0.0;
  qd_real x0z0     = nDim*mu.initial;
  qd_real xMatzMat = nDim*mu.current;
  qd_real x0zMat   = 0.0;
  qd_real xMatz0   = 0.0;

  for (int b=0; b<currentPt.xMat.SDP_nBlock; b++){
    int dim = currentPt.xMat.SDP_block[b].nRow; 
    for (int i=0; i<dim; i++){
      x0zMat += lambda * currentPt.zMat.SDP_block[b].de_ele[i*dim+i];
      xMatz0 += lambda * currentPt.xMat.SDP_block[b].de_ele[i*dim+i];
    }
  }
  for (int b=0; b<currentPt.xMat.SOCP_nBlock; b++){
    rError("no support for SOCP");
  }
  for (int b=0; b<currentPt.xMat.LP_nBlock; b++){
    x0zMat += lambda * currentPt.zMat.LP_block[b];
    xMatz0 += lambda * currentPt.xMat.LP_block[b];
  }


  qd_real accuracy = param.epsilonDash;

  if (currentRes.normPrimalVec <= accuracy) {
    // rMessage("primal accuracy");
    if (xMatz0 < etaPrimal) {
      etaPrimal = xMatz0;
    }
  }
  if (currentRes.normDualMat <= accuracy) {
    // rMessage("dual accuracy");
    if (x0zMat < etaDual) {
      etaDual = x0zMat;
    }
  }

  // primal is infeasible and dual is feasible
  if (currentRes.normPrimalVec > accuracy
      && currentRes.normDualMat <= accuracy) {
    rho = primal*x0zMat
      / ((primal+(1.0-primal)*omega)*etaDual + xMatzMat);
  }

  // primal is feasible and dual is infeasible
  if (currentRes.normPrimalVec <= accuracy
      && currentRes.normDualMat > accuracy) {
    rho = dual*xMatz0
      / ((dual+(1.0-dual)*omega)* etaPrimal + xMatzMat);
  }
  
  // primal and dual are infeasible
  if (currentRes.normPrimalVec > accuracy
      && currentRes.normDualMat > accuracy) {
    rho = (dual*xMatz0+primal*x0zMat)
      / ((primal*dual
	  + omega *(primal*(1.0-dual) + (1.0-primal)*dual))* x0z0
	 + xMatzMat);
  }
  // rMessage("eta Primal = " << etaPrimal);
  // rMessage("eta Dual = " << etaDual);
}

// 2007/09/13 kazuhide nakata  
// print information of ObjVal, residual, gap, complementarity
//   b^T y       + R \bullet X =  value,    norm(r),   norm(Z)
//   C \bullet X + r^T y       =  value,    norm(R),   norm(X)
//     gap                         gap,     mu * nDim    
void SolveInfo::check(InputData& inputData,
					  Solutions& currentPt,
					  Residuals& currentRes,
					  AverageComplementarity& mu,
					  RatioInitResCurrentRes& theta,
					  Parameter& param)
{
  qd_real tmp,tmp1p,tmp1d,tmp2p,tmp2d,tmp3p,tmp3d,tmp4,tmp5p,tmp5d;

  Lal::let(tmp,'=',inputData.b,'.',currentPt.yVec);
  tmp1p = - tmp;
  printf("Primal: %9.1e",tmp1p.x[0]);
  Lal::let(tmp,'=',currentRes.dualMat,'.',currentPt.xMat);
  tmp2p = -tmp;
  printf(" + %9.1e",tmp2p.x[0]);
  tmp3p = tmp1p + tmp2p;
  printf(" = %9.1e",tmp3p.x[0]);
  printf(",   residual:%-9.1e",currentRes.normDualMat.x[0]);
  tmp5p = currentRes.computeMaxNorm(currentPt.zMat);
  printf(" norm:%-9.1e\n",tmp5p.x[0]);

  Lal::let(tmp,'=',inputData.C,'.',currentPt.xMat);
  tmp1d = - tmp;
  printf("Dual:   %9.1e",tmp1d.x[0]);
  Lal::let(tmp,'=',currentRes.primalVec,'.',currentPt.yVec);
  tmp2d = -tmp;
  printf(" + %9.1e",tmp2d.x[0]);
  tmp3d = tmp1d + tmp2d;
  printf(" = %9.1e",tmp3d.x[0]);
  printf(",   residual:%-9.1e", currentRes.normPrimalVec.x[0]);
  tmp5d = currentRes.computeMaxNorm(currentPt.xMat);
  printf(" norm:%-9.1e\n",tmp5d.x[0]);

  tmp4 = tmp1p - tmp1d;
  printf("P-D:    %9.1e",tmp4.x[0]);
  tmp4 = tmp3p - tmp3d;
  printf("               %9.1e",tmp4.x[0]);
  tmp4 = mu.current * currentPt.nDim;
  printf(",    mu * n:%-9.1e\n",tmp4.x[0]);

}


void SolveInfo::display(FILE* fpout)
{
  if (fpout == NULL) {
    return;
  }

  fprintf(fpout,"rSolveInfo.rho          = %8.3e\n",rho.x[0]);
  fprintf(fpout,"rSolveInfo.etaPrimal    = %8.3e\n",etaPrimal.x[0]);
  fprintf(fpout,"rSolveInfo.etaDual      = %8.3e\n",etaDual.x[0]);
  fprintf(fpout,"rSolveInfo.objValPrimal = %8.3e\n",objValPrimal.x[0]);
  fprintf(fpout,"rSolveInfo.objValDual   = %8.3e\n",objValDual.x[0]);
}

// ----------------------------------------------------

Phase::Phase()
{
  nDim = 0;
  value = SolveInfo::noINFO;
}

Phase::Phase(Residuals& initRes, SolveInfo& solveInfo,
	       Parameter& param, int nDim)
{
  initialize(initRes,solveInfo,param,nDim);
}

Phase::~Phase()
{
  // Nothing needs.
}

bool Phase::initialize(Residuals& initRes,
			SolveInfo& solveInfo,
			Parameter& param, int nDim)
{
  this->nDim = nDim;
  return updateCheck(initRes,solveInfo,param);
}

bool Phase::updateCheck(Residuals& currentRes,
			  SolveInfo& solveInfo,
			  Parameter& param)
{
  const qd_real NONZERO = 1.0e-6;
  qd_real accuracy = param.epsilonDash;
  value = SolveInfo::noINFO;

  if (currentRes.normPrimalVec <= accuracy) {
    if (currentRes.normDualMat <= accuracy) {
      value = SolveInfo::pdFEAS;
    } else {
      value = SolveInfo::pFEAS;
    }
  }
  if (value==SolveInfo::noINFO
      && currentRes.normDualMat <= accuracy) {
    value = SolveInfo::dFEAS;
  }
  if (value==SolveInfo::pdFEAS) {
    qd_real mean = (abs(solveInfo.objValPrimal)+
		   abs(solveInfo.objValDual)) / 2.0;
    qd_real PDgap = abs(solveInfo.objValPrimal
			- solveInfo.objValDual);

    qd_real dominator;
    if (mean < 1.0) {
      dominator = 1.0;
    } else {
      dominator = mean;
    }
    #if 0
    rMessage("PDgap = " << PDgap);
    rMessage("dominator = " << dominator);
    rMessage("PDgap/dominator = " << PDgap/dominator);
    #endif
    if (PDgap/dominator <= param.epsilonStar) {
      value = SolveInfo::pdOPT;
      return false;
    }
  }
  if (value == SolveInfo::noINFO
      && solveInfo.rho > 1.0+NONZERO) {
    value = SolveInfo::pdINF;
    return false;
  }
  if (value == SolveInfo::pFEAS) {
    #if REVERSE_PRIMAL_DUAL
    if (solveInfo.objValPrimal<=-param.upperBound) {
      value = SolveInfo::pUNBD;
      return false;
    }
    #else
    if (solveInfo.objValPrimal<=param.lowerBound) {
      value = SolveInfo::pUNBD;
      return false;
    }
    #endif
    if (solveInfo.rho > 1.0+NONZERO) {
      value = SolveInfo::pFEAS_dINF;
      return false;
    }
  }

  if (value == SolveInfo::dFEAS) {
    #if REVERSE_PRIMAL_DUAL
    if (solveInfo.objValDual>=-param.lowerBound) {
      value = SolveInfo::dUNBD;
      return false;
    }
    #else
    if (solveInfo.objValDual>=param.upperBound) {
      value = SolveInfo::dUNBD;
      return false;
    }
    #endif
    if (solveInfo.rho > 1.0+NONZERO) {
      value = SolveInfo::pINF_dFEAS;
      return false;
    }
  }
  #if 0
  rMessage("phase =");
  display();
  #endif
  return true;
}

void Phase::reverse()
{
  #if REVERSE_PRIMAL_DUAL
  switch (value) {
  case SolveInfo::noINFO    :                              ; break;
  case SolveInfo::pFEAS     : value = SolveInfo::dFEAS     ; break;
  case SolveInfo::dFEAS     : value = SolveInfo::pFEAS     ; break;
  case SolveInfo::pdFEAS    :                              ; break;
  case SolveInfo::pdINF     :                              ; break;
  case SolveInfo::pFEAS_dINF: value = SolveInfo::pINF_dFEAS; break;
  case SolveInfo::pINF_dFEAS: value = SolveInfo::pFEAS_dINF; break;
  case SolveInfo::pdOPT     :                              ; break;
  case SolveInfo::pUNBD     : value = SolveInfo::dUNBD     ; break;
  case SolveInfo::dUNBD     : value = SolveInfo::pUNBD     ; break;
  default: break;
  }
  #else
  // do nothing
  #endif
}


void Phase::display(FILE* fpout)
{
  if (fpout == NULL) {
    return;
  }
  char* str;
  switch (value) {
  case SolveInfo::noINFO    : str = (char *)"noINFO    "; break;
  case SolveInfo::pFEAS     : str = (char *)"pFEAS     "; break;
  case SolveInfo::dFEAS     : str = (char *)"dFEAS     "; break;
  case SolveInfo::pdFEAS    : str = (char *)"pdFEAS    "; break;
  case SolveInfo::pdINF     : str = (char *)"pdINF     "; break;
  case SolveInfo::pFEAS_dINF: str = (char *)"pFEAS_dINF"; break;
  case SolveInfo::pINF_dFEAS: str = (char *)"pINF_dFEAS"; break;
  case SolveInfo::pdOPT     : str = (char *)"pdOPT     "; break;
  case SolveInfo::pUNBD     : str = (char *)"pUNBD     "; break;
  case SolveInfo::dUNBD     : str = (char *)"dUNBD     "; break;
  default:
    str = (char *)"phase error";
    rMessage("rPhase:: phase error");
    break;
  }
  fprintf(fpout,"phase.value = %s\n",str);
}




}

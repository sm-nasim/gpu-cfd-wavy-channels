"""Persistent cuSPARSE triangular analysis for immutable CuPy SuperLU factors."""
import cupy as cp
import numpy as np
from cupy.cuda import device
from cupy._core import _dtype
from cupy_backends.cuda.libs import cusparse as api
from cupyx import cusparse

NON_TRANSPOSE = api.CUSPARSE_OPERATION_NON_TRANSPOSE
ALGORITHM = api.CUSPARSE_SPSM_ALG_DEFAULT


class TriangularAnalysis:
    def __init__(self, matrix, rhs, solution, lower):
        self.handle = device.get_cusparse_handle()
        self.matrix = cusparse.SpMatDescriptor.create(matrix)
        self.rhs = cusparse.DnMatDescriptor.create(rhs)
        self.solution = cusparse.DnMatDescriptor.create(solution)
        self.alpha = np.array(1, dtype=np.float32)
        self.dtype = _dtype.to_cuda_dtype(matrix.dtype)
        self.matrix.set_attribute(
            api.CUSPARSE_SPMAT_FILL_MODE,
            api.CUSPARSE_FILL_MODE_LOWER if lower else api.CUSPARSE_FILL_MODE_UPPER,
        )
        # CuPy SuperLU exposes the explicit diagonal of both factors.
        self.matrix.set_attribute(api.CUSPARSE_SPMAT_DIAG_TYPE, api.CUSPARSE_DIAG_TYPE_NON_UNIT)
        self.descriptor = api.spSM_createDescr()
        try:
            size = api.spSM_bufferSize(*self.arguments())
            self.workspace = cp.empty(size, dtype=cp.int8)
            api.spSM_analysis(*self.arguments(), self.workspace.data.ptr)
        except BaseException:
            cp.cuda.get_current_stream().synchronize()
            self.close()
            raise

    def arguments(self):
        return (self.handle, NON_TRANSPOSE, NON_TRANSPOSE, self.alpha.ctypes.data,
                self.matrix.desc, self.rhs.desc, self.solution.desc, self.dtype,
                ALGORITHM, self.descriptor)

    def solve(self):
        api.spSM_solve(*self.arguments(), self.workspace.data.ptr)

    def close(self):
        api.spSM_destroyDescr(self.descriptor)


class CachedILU:
    """Analyze L and U once. Use on the creating stream with FP32 vector inputs."""

    def __init__(self, factor):
        self.factor = factor
        self.rhs = cp.empty((factor.shape[0], 1), dtype=cp.float32)
        self.intermediate = cp.zeros_like(self.rhs)
        self.solution = cp.zeros_like(self.rhs)
        self.rows = cp.argsort(factor.perm_r)
        self.columns = factor.perm_c
        self.lower = TriangularAnalysis(factor.L, self.rhs, self.intermediate, lower=True)
        try:
            self.upper = TriangularAnalysis(factor.U, self.intermediate, self.solution, lower=False)
        except BaseException:
            cp.cuda.get_current_stream().synchronize()
            self.lower.close()
            raise

    def solve(self, rhs):
        self.rhs[:, 0] = rhs[self.rows]
        self.intermediate.fill(0)
        self.solution.fill(0)
        self.lower.solve()
        self.upper.solve()
        return self.solution[:, 0][self.columns]

    def close(self):
        cp.cuda.get_current_stream().synchronize()
        self.upper.close()
        self.lower.close()

# ============================================================
# ANJAY EXTREME COMPUTE ENGINE
# MODULE 1 — EXTREME NUMERICAL CORE
# ============================================================

import math
import time
import os
import sys
import traceback
from decimal import Decimal, getcontext
from fractions import Fraction

import numpy as np

try:
    import mpmath as mp
    MPMATH_AVAILABLE = True
except ImportError:
    MPMATH_AVAILABLE = False

try:
    import scipy
    import scipy.linalg
    import scipy.integrate
    import scipy.optimize
    import scipy.sparse
    import scipy.sparse.linalg
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


# ============================================================
# CONFIGURATION
# ============================================================

class ExtremeComputeConfig:

    DEFAULT_PRECISION = 80

    MAX_PRECISION = 100000

    MATRIX_DTYPE = np.float64

    ENABLE_NUMPY = True
    ENABLE_SCIPY = SCIPY_AVAILABLE
    ENABLE_MPMATH = MPMATH_AVAILABLE

    ENABLE_RESOURCE_ESTIMATION = True

    ENABLE_BENCHMARKS = True

    MAX_SAFE_MATRIX_ELEMENTS = 100_000_000

    CHUNK_SIZE = 1_000_000


# ============================================================
# PRECISION MANAGER
# ============================================================

class PrecisionManager:

    def __init__(self, digits=80):

        self.digits = max(
            16,
            min(
                digits,
                ExtremeComputeConfig.MAX_PRECISION
            )
        )

        self.apply()

    def apply(self):

        getcontext().prec = self.digits

        if MPMATH_AVAILABLE:
            mp.mp.dps = self.digits

    def set_precision(self, digits):

        self.digits = max(
            16,
            min(
                int(digits),
                ExtremeComputeConfig.MAX_PRECISION
            )
        )

        self.apply()

    def get_precision(self):

        return self.digits


precision_manager = PrecisionManager()


# ============================================================
# EXTREME NUMBER ENGINE
# ============================================================

class ExtremeNumberEngine:

    @staticmethod
    def integer_power(base, exponent):

        base = int(base)
        exponent = int(exponent)

        if exponent < 0:
            return Fraction(1, base ** abs(exponent))

        return base ** exponent

    @staticmethod
    def huge_integer(value):

        return int(value)

    @staticmethod
    def high_precision(value):

        if MPMATH_AVAILABLE:
            return mp.mpf(str(value))

        return Decimal(str(value))

    @staticmethod
    def factorial(n):

        n = int(n)

        if n < 0:
            raise ValueError("Factorial requires n >= 0")

        return math.factorial(n)

    @staticmethod
    def combination(n, k):

        n = int(n)
        k = int(k)

        if k < 0 or k > n:
            return 0

        return math.comb(n, k)

    @staticmethod
    def logarithm_of_huge_integer(n, base=10):

        n = int(n)

        if n <= 0:
            raise ValueError("n must be positive")

        if MPMATH_AVAILABLE:
            return mp.log(n, base)

        return math.log(n, base)

    @staticmethod
    def scientific_form(value):

        if MPMATH_AVAILABLE:

            value = mp.mpf(value)

            if value == 0:
                return "0"

            exponent = int(
                mp.floor(
                    mp.log10(abs(value))
                )
            )

            mantissa = value / (
                mp.mpf(10) ** exponent
            )

            return f"{float(mantissa):.12g}e{exponent:+d}"

        value = float(value)

        if value == 0:
            return "0"

        return f"{value:.12e}"

    @staticmethod
    def power_of_ten(exponent):

        exponent = int(exponent)

        if MPMATH_AVAILABLE:

            return mp.power(
                10,
                exponent
            )

        return Decimal(10) ** exponent


# ============================================================
# MATRIX ENGINE
# ============================================================

class ExtremeMatrixEngine:

    @staticmethod
    def create(data):

        return np.asarray(
            data,
            dtype=ExtremeComputeConfig.MATRIX_DTYPE
        )

    @staticmethod
    def shape(matrix):

        matrix = np.asarray(matrix)

        return matrix.shape

    @staticmethod
    def rank(matrix):

        matrix = np.asarray(matrix)

        return np.linalg.matrix_rank(matrix)

    @staticmethod
    def determinant(matrix):

        matrix = np.asarray(matrix)

        return np.linalg.det(matrix)

    @staticmethod
    def trace(matrix):

        matrix = np.asarray(matrix)

        return np.trace(matrix)

    @staticmethod
    def transpose(matrix):

        return np.asarray(matrix).T

    @staticmethod
    def inverse(matrix):

        return np.linalg.inv(
            np.asarray(matrix)
        )

    @staticmethod
    def eigenvalues(matrix):

        return np.linalg.eigvals(
            np.asarray(matrix)
        )

    @staticmethod
    def eigenvectors(matrix):

        return np.linalg.eig(
            np.asarray(matrix)
        )

    @staticmethod
    def svd(matrix):

        return np.linalg.svd(
            np.asarray(matrix),
            full_matrices=False
        )

    @staticmethod
    def multiply(A, B):

        return np.matmul(A, B)

    @staticmethod
    def power(matrix, exponent):

        return np.linalg.matrix_power(
            np.asarray(matrix),
            int(exponent)
        )

    @staticmethod
    def norm(matrix, ord=None):

        return np.linalg.norm(
            np.asarray(matrix),
            ord=ord
        )

    @staticmethod
    def condition_number(matrix):

        return np.linalg.cond(
            np.asarray(matrix)
        )

    @staticmethod
    def characteristic_polynomial(matrix):

        matrix = np.asarray(matrix)

        eigenvalues = np.linalg.eigvals(
            matrix
        )

        return np.poly(eigenvalues)

    @staticmethod
    def estimate_memory(rows, columns, dtype=np.float64):

        rows = int(rows)
        columns = int(columns)

        bytes_per_element = np.dtype(dtype).itemsize

        total_bytes = (
            rows
            * columns
            * bytes_per_element
        )

        return {
            "elements": rows * columns,
            "bytes": total_bytes,
            "KB": total_bytes / 1024,
            "MB": total_bytes / 1024**2,
            "GB": total_bytes / 1024**3,
            "TB": total_bytes / 1024**4,
            "PB": total_bytes / 1024**5,
            "EB": total_bytes / 1024**6
        }

    @staticmethod
    def is_feasible_dense(
        rows,
        columns,
        available_memory_gb
    ):

        estimate = (
            ExtremeMatrixEngine
            .estimate_memory(rows, columns)
        )

        return (
            estimate["GB"]
            <= available_memory_gb
        )


# ============================================================
# SPARSE MATRIX ENGINE
# ============================================================

class SparseMatrixEngine:

    @staticmethod
    def available():

        return SCIPY_AVAILABLE

    @staticmethod
    def create(data):

        if not SCIPY_AVAILABLE:
            raise RuntimeError(
                "SciPy is required for sparse matrices."
            )

        return scipy.sparse.csr_matrix(data)

    @staticmethod
    def multiply(A, B):

        return A @ B

    @staticmethod
    def eigenvalues(matrix, k=6):

        if not SCIPY_AVAILABLE:
            raise RuntimeError(
                "SciPy unavailable."
            )

        return scipy.sparse.linalg.eigs(
            matrix,
            k=k
        )

    @staticmethod
    def memory_estimate(matrix):

        if not SCIPY_AVAILABLE:
            raise RuntimeError(
                "SciPy unavailable."
            )

        matrix = scipy.sparse.csr_matrix(
            matrix
        )

        memory = (
            matrix.data.nbytes
            + matrix.indices.nbytes
            + matrix.indptr.nbytes
        )

        return {
            "bytes": memory,
            "MB": memory / 1024**2,
            "GB": memory / 1024**3,
            "nonzero": matrix.nnz
        }


# ============================================================
# NUMERICAL CALCULUS ENGINE
# ============================================================

class NumericalCalculusEngine:

    @staticmethod
    def derivative(function, x, dx=1e-7):

        return (
            function(x + dx)
            - function(x - dx)
        ) / (2.0 * dx)

    @staticmethod
    def second_derivative(
        function,
        x,
        dx=1e-5
    ):

        return (
            function(x + dx)
            - 2 * function(x)
            + function(x - dx)
        ) / dx**2

    @staticmethod
    def integrate(
        function,
        a,
        b
    ):

        if SCIPY_AVAILABLE:

            result, error = (
                scipy.integrate.quad(
                    function,
                    a,
                    b
                )
            )

            return {
                "result": result,
                "error_estimate": error
            }

        # Fallback numerical integration
        x = np.linspace(
            a,
            b,
            100000
        )

        y = np.array(
            [function(v) for v in x]
        )

        return {
            "result": np.trapezoid(y, x),
            "error_estimate": None
        }

    @staticmethod
    def solve_root(
        function,
        initial_guess
    ):

        if SCIPY_AVAILABLE:

            result = scipy.optimize.root_scalar(
                function,
                x0=initial_guess,
                x1=initial_guess * 1.01 + 1e-9
            )

            return result.root

        raise RuntimeError(
            "SciPy is required for root solving."
        )


# ============================================================
# DIFFERENTIAL EQUATION ENGINE
# ============================================================

class DifferentialEquationEngine:

    @staticmethod
    def solve_ode(
        function,
        t_span,
        y0,
        points=1000
    ):

        if not SCIPY_AVAILABLE:

            raise RuntimeError(
                "SciPy is required for ODE solving."
            )

        t_eval = np.linspace(
            t_span[0],
            t_span[1],
            points
        )

        result = scipy.integrate.solve_ivp(
            function,
            t_span,
            y0,
            t_eval=t_eval,
            method="DOP853",
            rtol=1e-10,
            atol=1e-12
        )

        return result


# ============================================================
# STATISTICAL / MONTE CARLO ENGINE
# ============================================================

class MonteCarloEngine:

    @staticmethod
    def mean(data):

        return float(
            np.mean(data)
        )

    @staticmethod
    def variance(data):

        return float(
            np.var(data)
        )

    @staticmethod
    def standard_deviation(data):

        return float(
            np.std(data)
        )

    @staticmethod
    def estimate_pi(samples=1_000_000):

        samples = int(samples)

        points = np.random.random(
            (samples, 2)
        )

        inside = (
            points[:, 0] ** 2
            + points[:, 1] ** 2
            <= 1.0
        )

        return (
            4.0
            * np.mean(inside)
        )

    @staticmethod
    def integrate(
        function,
        lower,
        upper,
        samples=1_000_000
    ):

        x = np.random.uniform(
            lower,
            upper,
            samples
        )

        values = function(x)

        return (
            (upper - lower)
            * np.mean(values)
        )


# ============================================================
# RESOURCE ANALYZER
# ============================================================

class ResourceAnalyzer:

    @staticmethod
    def system_memory():

        try:

            import psutil

            memory = psutil.virtual_memory()

            return {
                "total_gb":
                    memory.total / 1024**3,

                "available_gb":
                    memory.available / 1024**3,

                "used_gb":
                    memory.used / 1024**3,

                "percent":
                    memory.percent
            }

        except ImportError:

            return {
                "error":
                    "Install psutil for RAM information."
            }

    @staticmethod
    def cpu_count():

        return os.cpu_count()

    @staticmethod
    def describe():

        return {
            "cpu_threads":
                os.cpu_count(),

            "python":
                sys.version,

            "numpy":
                np.__version__,

            "scipy":
                scipy.__version__
                if SCIPY_AVAILABLE
                else None,

            "mpmath":
                mp.__version__
                if MPMATH_AVAILABLE
                else None
        }


# ============================================================
# BENCHMARK ENGINE
# ============================================================

class ExtremeBenchmark:

    @staticmethod
    def matrix_multiplication(
        size=1000
    ):

        A = np.random.random(
            (size, size)
        )

        B = np.random.random(
            (size, size)
        )

        start = time.perf_counter()

        C = A @ B

        elapsed = (
            time.perf_counter()
            - start
        )

        operations = (
            2
            * size**3
        )

        operations_per_second = (
            operations / elapsed
        )

        return {
            "matrix_size": size,
            "seconds": elapsed,
            "estimated_operations": operations,
            "operations_per_second":
                operations_per_second,
            "result_shape": C.shape
        }

    @staticmethod
    def run():

        print()
        print("=" * 60)
        print("ANJAY EXTREME COMPUTE BENCHMARK")
        print("=" * 60)

        for size in (
            100,
            250,
            500
        ):

            try:

                result = (
                    ExtremeBenchmark
                    .matrix_multiplication(size)
                )

                print(
                    f"{size}x{size}: "
                    f"{result['seconds']:.4f}s | "
                    f"{result['operations_per_second']:.3e} ops/s"
                )

            except Exception as error:

                print(
                    f"{size}x{size}: FAILED — {error}"
                )

        print("=" * 60)


# ============================================================
# UNIFIED EXTREME ENGINE
# ============================================================

class AnjayExtremeEngine:

    def __init__(self):

        self.precision = (
            precision_manager
        )

        self.number = (
            ExtremeNumberEngine
        )

        self.matrix = (
            ExtremeMatrixEngine
        )

        self.sparse = (
            SparseMatrixEngine
        )

        self.calculus = (
            NumericalCalculusEngine
        )

        self.ode = (
            DifferentialEquationEngine
        )

        self.monte_carlo = (
            MonteCarloEngine
        )

        self.resources = (
            ResourceAnalyzer
        )

        self.benchmark = (
            ExtremeBenchmark
        )

    def system_report(self):

        return {
            "precision":
                self.precision.get_precision(),

            "resources":
                self.resources.describe(),

            "sparse_available":
                self.sparse.available(),

            "scipy_available":
                SCIPY_AVAILABLE,

            "mpmath_available":
                MPMATH_AVAILABLE
        }


# ============================================================
# GLOBAL ENGINE INSTANCE
# ============================================================

ANJAY_EXTREME = AnjayExtremeEngine()


# ============================================================
# SELF TEST
# ============================================================

def run_extreme_engine_self_test():

    print()
    print("=" * 60)
    print("ANJAY EXTREME ENGINE — SELF TEST")
    print("=" * 60)

    # Huge integer
    value = (
        ANJAY_EXTREME.number
        .integer_power(10, 1000)
    )

    print(
        "[OK] 10^1000 generated"
    )

    # Matrix
    A = np.array([
        [2.0, 1.0],
        [1.0, 3.0]
    ])

    determinant = (
        ANJAY_EXTREME.matrix
        .determinant(A)
    )

    print(
        f"[OK] Matrix determinant = {determinant}"
    )

    # Integration
    integral = (
        ANJAY_EXTREME.calculus
        .integrate(
            lambda x: x**2,
            0,
            1
        )
    )

    print(
        f"[OK] Integral x² [0,1] = "
        f"{integral['result']}"
    )

    # ODE
    ode = (
        ANJAY_EXTREME.ode
        .solve_ode(
            lambda t, y: [-y[0]],
            (0, 10),
            [1.0],
            100
        )
    )

    print(
        f"[OK] ODE solved: "
        f"{len(ode.t)} points"
    )

    # Resource report
    print(
        "[OK] CPU threads:",
        os.cpu_count()
    )

    print("=" * 60)
    print("EXTREME ENGINE READY")
    print("=" * 60)
    print()


if __name__ == "__main__":

    run_extreme_engine_self_test()

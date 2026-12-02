"""
aloo
"""
# ============================================================
# ANJAY EXTREME COMPUTE ENGINE
# MODULE 2 — GPU + PARALLEL COMPUTE ENGINE
# ============================================================

import os
import time
import math
import multiprocessing as mp
from concurrent.futures import (
    ThreadPoolExecutor,
    ProcessPoolExecutor,
    as_completed
)

import numpy as np


# ============================================================
# OPTIONAL GPU BACKENDS
# ============================================================

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


try:
    import numba
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False


# ============================================================
# GPU INFORMATION
# ============================================================

class GPUManager:

    @staticmethod
    def available():

        if not TORCH_AVAILABLE:
            return False

        return torch.cuda.is_available()

    @staticmethod
    def device_count():

        if not GPUManager.available():
            return 0

        return torch.cuda.device_count()

    @staticmethod
    def devices():

        devices = []

        if not GPUManager.available():
            return devices

        for i in range(
            torch.cuda.device_count()
        ):

            props = (
                torch.cuda
                .get_device_properties(i)
            )

            devices.append({

                "index": i,

                "name":
                    props.name,

                "total_memory_gb":
                    props.total_memory
                    / 1024**3,

                "compute_capability":
                    (
                        props.major,
                        props.minor
                    ),

                "multiprocessors":
                    props.multi_processor_count
            })

        return devices

    @staticmethod
    def current_device():

        if not GPUManager.available():
            return None

        return torch.cuda.current_device()

    @staticmethod
    def memory():

        if not GPUManager.available():
            return {
                "available": False
            }

        device = (
            GPUManager.current_device()
        )

        free, total = (
            torch.cuda
            .mem_get_info(device)
        )

        return {

            "available": True,

            "free_gb":
                free / 1024**3,

            "total_gb":
                total / 1024**3,

            "used_gb":
                (total - free)
                / 1024**3
        }

    @staticmethod
    def synchronize():

        if GPUManager.available():
            torch.cuda.synchronize()


# ============================================================
# CPU INFORMATION
# ============================================================

class CPUManager:

    @staticmethod
    def logical_threads():

        return os.cpu_count() or 1

    @staticmethod
    def physical_cores():

        try:

            import psutil

            return psutil.cpu_count(
                logical=False
            )

        except Exception:

            return os.cpu_count() or 1

    @staticmethod
    def information():

        info = {

            "logical_threads":
                CPUManager.logical_threads(),

            "physical_cores":
                CPUManager.physical_cores()
        }

        try:

            import psutil

            info.update({

                "frequency_mhz":
                    psutil.cpu_freq().current,

                "usage_percent":
                    psutil.cpu_percent(
                        interval=0.1
                    )
            })

        except Exception:
            pass

        return info


# ============================================================
# BACKEND SELECTOR
# ============================================================

class ComputeBackendSelector:

    CPU = "cpu"
    GPU = "gpu"
    NUMBA = "numba"

    @staticmethod
    def best_backend(
        workload="auto",
        matrix_size=None
    ):

        workload = str(
            workload
        ).lower()

        # Explicit GPU request
        if workload == "gpu":

            if GPUManager.available():
                return (
                    ComputeBackendSelector.GPU
                )

            return (
                ComputeBackendSelector.CPU
            )

        # Explicit CPU request
        if workload == "cpu":
            return (
                ComputeBackendSelector.CPU
            )

        # Numba for numerical loops
        if workload == "numba":

            if NUMBA_AVAILABLE:
                return (
                    ComputeBackendSelector.NUMBA
                )

            return (
                ComputeBackendSelector.CPU
            )

        # Automatic selection
        if (
            matrix_size is not None
            and matrix_size >= 1500
            and GPUManager.available()
        ):

            return (
                ComputeBackendSelector.GPU
            )

        if NUMBA_AVAILABLE:

            return (
                ComputeBackendSelector.NUMBA
            )

        return (
            ComputeBackendSelector.CPU
        )


# ============================================================
# GPU MATRIX ENGINE
# ============================================================

class GPUMatrixEngine:

    @staticmethod
    def _check():

        if not TORCH_AVAILABLE:
            raise RuntimeError(
                "PyTorch is not installed."
            )

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA GPU is not available."
            )

    @staticmethod
    def to_gpu(matrix):

        GPUMatrixEngine._check()

        return torch.as_tensor(
            matrix,
            dtype=torch.float64,
            device="cuda"
        )

    @staticmethod
    def to_cpu(matrix):

        if torch.is_tensor(matrix):

            return matrix.detach().cpu().numpy()

        return np.asarray(matrix)

    @staticmethod
    def multiply(A, B):

        GPUMatrixEngine._check()

        A_gpu = (
            GPUMatrixEngine
            .to_gpu(A)
        )

        B_gpu = (
            GPUMatrixEngine
            .to_gpu(B)
        )

        GPUManager.synchronize()

        start = time.perf_counter()

        C_gpu = torch.matmul(
            A_gpu,
            B_gpu
        )

        GPUManager.synchronize()

        elapsed = (
            time.perf_counter()
            - start
        )

        return {
            "result":
                GPUMatrixEngine
                .to_cpu(C_gpu),

            "seconds":
                elapsed,

            "backend":
                "CUDA GPU"
        }

    @staticmethod
    def power(matrix, exponent):

        GPUMatrixEngine._check()

        A = (
            GPUMatrixEngine
            .to_gpu(matrix)
        )

        GPUManager.synchronize()

        start = time.perf_counter()

        result = torch.linalg.matrix_power(
            A,
            int(exponent)
        )

        GPUManager.synchronize()

        elapsed = (
            time.perf_counter()
            - start
        )

        return {
            "result":
                GPUMatrixEngine
                .to_cpu(result),

            "seconds":
                elapsed,

            "backend":
                "CUDA GPU"
        }

    @staticmethod
    def elementwise_power(
        matrix,
        exponent
    ):

        GPUMatrixEngine._check()

        A = (
            GPUMatrixEngine
            .to_gpu(matrix)
        )

        result = torch.pow(
            A,
            exponent
        )

        return (
            GPUMatrixEngine
            .to_cpu(result)
        )


# ============================================================
# NUMBA PARALLEL ENGINE
# ============================================================

if NUMBA_AVAILABLE:

    @njit(parallel=True, fastmath=True)
    def _parallel_square(values):

        output = np.empty_like(
            values
        )

        for i in prange(
            values.size
        ):

            output[i] = (
                values[i]
                * values[i]
            )

        return output

else:

    def _parallel_square(values):

        return values * values


class NumbaComputeEngine:

    @staticmethod
    def square(values):

        values = np.asarray(
            values,
            dtype=np.float64
        )

        return _parallel_square(
            values
        )

    @staticmethod
    def available():

        return NUMBA_AVAILABLE


# ============================================================
# THREAD ENGINE
# ============================================================

class ParallelThreadEngine:

    @staticmethod
    def map(
        function,
        values,
        workers=None
    ):

        if workers is None:

            workers = min(
                32,
                (
                    os.cpu_count()
                    or 1
                )
            )

        with ThreadPoolExecutor(
            max_workers=workers
        ) as executor:

            results = list(
                executor.map(
                    function,
                    values
                )
            )

        return results


# ============================================================
# PROCESS ENGINE
# ============================================================

class ParallelProcessEngine:

    @staticmethod
    def map(
        function,
        values,
        workers=None
    ):

        if workers is None:

            workers = (
                os.cpu_count()
                or 1
            )

        workers = max(
            1,
            workers
        )

        with ProcessPoolExecutor(
            max_workers=workers
        ) as executor:

            results = list(
                executor.map(
                    function,
                    values
                )
            )

        return results


# ============================================================
# CHUNKED COMPUTATION ENGINE
# ============================================================

class ChunkComputeEngine:

    @staticmethod
    def chunk_ranges(
        total,
        chunk_size
    ):

        total = int(total)
        chunk_size = max(
            1,
            int(chunk_size)
        )

        ranges = []

        start = 0

        while start < total:

            end = min(
                start + chunk_size,
                total
            )

            ranges.append(
                (start, end)
            )

            start = end

        return ranges

    @staticmethod
    def process_array(
        array,
        function,
        chunk_size=1_000_000
    ):

        array = np.asarray(
            array
        )

        outputs = []

        for start, end in (
            ChunkComputeEngine
            .chunk_ranges(
                array.size,
                chunk_size
            )
        ):

            chunk = array[
                start:end
            ]

            outputs.append(
                function(chunk)
            )

        return np.concatenate(
            outputs
        )


# ============================================================
# LARGE ARRAY OPERATIONS
# ============================================================

class LargeArrayEngine:

    @staticmethod
    def sum(
        array,
        chunk_size=1_000_000
    ):

        array = np.asarray(
            array
        )

        total = 0.0

        for start, end in (
            ChunkComputeEngine
            .chunk_ranges(
                array.size,
                chunk_size
            )
        ):

            total += np.sum(
                array[start:end]
            )

        return total

    @staticmethod
    def mean(
        array,
        chunk_size=1_000_000
    ):

        array = np.asarray(
            array
        )

        total = (
            LargeArrayEngine.sum(
                array,
                chunk_size
            )
        )

        return (
            total / array.size
        )

    @staticmethod
    def dot(
        A,
        B,
        chunk_size=1_000_000
    ):

        A = np.asarray(A)
        B = np.asarray(B)

        if A.size != B.size:

            raise ValueError(
                "Arrays must have equal size."
            )

        result = 0.0

        for start, end in (
            ChunkComputeEngine
            .chunk_ranges(
                A.size,
                chunk_size
            )
        ):

            result += np.dot(
                A[start:end],
                B[start:end]
            )

        return result


# ============================================================
# AUTO COMPUTE ENGINE
# ============================================================

class AutoComputeEngine:

    def __init__(self):

        self.gpu = GPUMatrixEngine
        self.cpu = CPUManager
        self.gpu_manager = GPUManager

    def matrix_multiply(
        self,
        A,
        B,
        backend="auto"
    ):

        A = np.asarray(A)
        B = np.asarray(B)

        if (
            A.ndim != 2
            or B.ndim != 2
        ):

            raise ValueError(
                "Matrix multiplication requires 2D matrices."
            )

        if A.shape[1] != B.shape[0]:

            raise ValueError(
                f"Incompatible shapes: "
                f"{A.shape} × {B.shape}"
            )

        size = max(
            A.shape[0],
            A.shape[1],
            B.shape[0],
            B.shape[1]
        )

        if backend == "auto":

            backend = (
                ComputeBackendSelector
                .best_backend(
                    workload="auto",
                    matrix_size=size
                )
            )

        if (
            backend == "gpu"
            and GPUManager.available()
        ):

            return (
                self.gpu
                .multiply(A, B)
            )

        start = time.perf_counter()

        result = np.matmul(
            A,
            B
        )

        elapsed = (
            time.perf_counter()
            - start
        )

        return {
            "result": result,
            "seconds": elapsed,
            "backend": "CPU"
        }

    def system_report(self):

        return {

            "cpu":
                CPUManager.information(),

            "gpu":
                GPUManager.devices(),

            "gpu_memory":
                GPUManager.memory(),

            "numba_available":
                NUMBA_AVAILABLE,

            "torch_available":
                TORCH_AVAILABLE
        }


# ============================================================
# GLOBAL MODULE INSTANCE
# ============================================================

ANJAY_PARALLEL = AutoComputeEngine()


# ============================================================
# SELF TEST
# ============================================================

def run_module_2_self_test():

    print()
    print("=" * 70)
    print(" ANJAY EXTREME COMPUTE ENGINE — MODULE 2")
    print(" GPU + PARALLEL COMPUTATION")
    print("=" * 70)

    print()
    print("CPU:")
    print(
        CPUManager.information()
    )

    print()
    print("GPU:")

    devices = (
        GPUManager.devices()
    )

    if devices:

        for device in devices:

            print(
                f"  GPU {device['index']}: "
                f"{device['name']} | "
                f"{device['total_memory_gb']:.2f} GB"
            )

    else:

        print(
            "  No CUDA GPU detected."
        )

    print()
    print("GPU memory:")
    print(
        GPUManager.memory()
    )

    # Small matrix test
    A = np.random.random(
        (500, 500)
    )

    B = np.random.random(
        (500, 500)
    )

    result = (
        ANJAY_PARALLEL
        .matrix_multiply(
            A,
            B
        )
    )

    print()
    print(
        "Matrix backend:",
        result["backend"]
    )

    print(
        "Matrix time:",
        f"{result['seconds']:.6f}s"
    )

    # Numba test
    values = np.arange(
        1_000_000,
        dtype=np.float64
    )

    start = time.perf_counter()

    squared = (
        NumbaComputeEngine
        .square(values)
    )

    elapsed = (
        time.perf_counter()
        - start
    )

    print()
    print(
        "Parallel array calculation:",
        f"{elapsed:.6f}s"
    )

    print(
        "Array result checksum:",
        float(np.sum(squared))
    )

    print()
    print("=" * 70)
    print(" MODULE 2 READY")
    print("=" * 70)


if __name__ == "__main__":

    # Required for multiprocessing on Windows.
    mp.freeze_support()

    run_module_2_self_test()

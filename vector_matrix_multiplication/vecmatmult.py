from collections import defaultdict
import math
import time

import numpy as np


def vec3d_times_matrix_naive(vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Multiplies an (n, 3) vector list by a (3, 3) matrix using pure Python loops."""
    # Convert numpy arrays to nested lists for pure Python operation
    # In Blender this is equivalent to (note the order of the operands):
    # [ v @ matrix for v in vec_list ]
    # This is the way you would transform a vector from object space to world space,
    # if you would use the object's matrix_world attribute (and take just the 3x3 part)

    vec_list = vector.tolist()
    mat_list = matrix.tolist()

    result = []
    for vec in vec_list:
        new_vec = []
        for row in range(3):
            # Compute dot product of vector and row j of the matrix
            val = sum(vec[i] * mat_list[row][i] for i in range(3))
            new_vec.append(val)
        result.append(new_vec)

    return np.array(result)


def list_vecs_times_matrix_numpy_matmul(
    vector: np.ndarray, matrix: np.ndarray
) -> np.ndarray:
    """Efficiently multiplies an (n, 3) array by a (3, 3) matrix using standard NumPy dot product / matrix multiplication."""
    return (matrix @ vector.T).T


def list_vecs_times_matrix_numpy(
    vector: np.ndarray, matrix: np.ndarray
) -> np.ndarray:
    """Efficiently multiplies an (n, 3) array by a (3, 3) matrix using standard NumPy dot product / matrix multiplication."""
    return np.dot(matrix, vector.T).T


def list_vecs_times_matrix_einsum(
    vector: np.ndarray, matrix: np.ndarray
) -> np.ndarray:
    """Multiplies an (n, 3) array by a (3, 3) matrix using np.einsum."""
    return np.einsum("ni,ji->nj", vector, matrix)

def list_vecs_times_matrix_einsum_in_place(
    vector: np.ndarray, matrix: np.ndarray
) -> np.ndarray:
    """Multiplies an (n, 3) array by a (3, 3) matrix using np.einsum."""
    np.einsum("ni,ji->nj", vector, matrix, out=vector)
    return vector

def vec4d_times_matrix_naive(vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Multiplies an (n, 4) vector list by a (4, 4) matrix using pure Python loops."""
    # Convert numpy arrays to nested lists for pure Python operation
    # In Blender this is equivalent to (note the order of the operands):
    # [ v @ matrix for v in vec_list ]
    # This is the way you would transform a vector from object space to world space,
    # if you would use the object's matrix_world attribute
    # Because this is a 4x4 operation,, translations would have effect too (if the .w component of the vectors was 1)

    vec_list = vector.tolist()
    mat_list = matrix.tolist()

    result = []
    for vec in vec_list:
        new_vec = []
        for row in range(4):
            # Compute dot product of vector and row j of the matrix
            val = sum(vec[i] * mat_list[row][i] for i in range(4))
            new_vec.append(val)
        result.append(new_vec)

    return np.array(result)


def benchmark_vector_matrix_multiplication_3d(
    maxt=1,
    maxn=100_000_000,
    seed: int = 42,
):
    """Time the naive, NumPy dot, NumPy matmul, and einsum implementations over a range of vector sizes."""
    matrix = np.random.default_rng(seed).standard_normal((3, 3))
    results = {}

    # we start with a list of 100 vectors and will resize it by a factor 10 until tests take too long or we reach a hard limit
    n = 100
    t = 0
    funcs = {"naive": vec3d_times_matrix_naive,
             "dot": list_vecs_times_matrix_numpy,
             "matmul": list_vecs_times_matrix_numpy_matmul,
             "einsum": list_vecs_times_matrix_einsum}

    while t < maxt and n <= maxn:
        vectors = np.random.default_rng(seed + n).standard_normal((n, 3))
        timings = defaultdict(lambda: math.inf)

        # we determine all timings for all functions still in play
        fastest = maxt
        remove = []
        for name, func in funcs.items():
            start = time.perf_counter()
            _ = func(vectors, matrix)
            dt = time.perf_counter() - start
            timings[name] = dt
            # a function that takes too long will be removed (but not right away because we shouldn´t modify a dict that is iterated over)
            if dt >= maxt:
                remove.append(name)
            # as long as there is still a function that is faster thab the limit, we keep on timing
            if dt < fastest:
                fastest = dt

        results[n] = timings
        for name in remove:
            del funcs[name]

        t = fastest
        n *= 10

    return results


def benchmark_vector_matrix_multiplication_4d(
    maxt=2,
    maxn=1000_000_000,
    seed: int = 42,
):
    """Time the naive, NumPy dot, NumPy matmul, and einsum implementations over a range of vector sizes."""
    matrix = np.random.default_rng(seed).standard_normal((4, 4))
    results = {}

    # we start with a list of 16k vectors and will resize it by a factor 2 until tests take too long or we reach a hard limit
    n = 2**14
    t = 0
    funcs = {"naive": vec4d_times_matrix_naive,
             "dot": list_vecs_times_matrix_numpy,
             "matmul": list_vecs_times_matrix_numpy_matmul,
             "einsum": list_vecs_times_matrix_einsum,
             #"einsum ip": list_vecs_times_matrix_einsum_in_place,
             }

    roll = 0

    while t < maxt and n <= maxn:

        vectors = np.random.default_rng(seed + n).standard_normal((n, 4))
        timings = defaultdict(lambda: math.inf)

        # we determine all timings for all functions still in play
        fastest = maxt
        remove = []
        for name, func in funcs.items():
            dt = 0
            N = 3
            for _ in range(N):
                print(f"\r{'/-\\|'[roll]}", end='')
                roll = (roll + 1) %4

                start = time.perf_counter()
                _ = func(vectors, matrix)
                dt += time.perf_counter() - start
            dt /= N
            timings[name] = dt
            # a function that takes too long will be removed (but not right away because we shouldn´t modify a dict that is iterated over)
            if dt >= maxt:
                remove.append(name)
            # as long as there is still a function that is faster thab the limit, we keep on timing
            if dt < fastest:
                fastest = dt

        results[n] = timings
        for name in remove:
            del funcs[name]

        t = fastest
        n *= 2

    print('\r ', end='')
    return results

def print_benchmark_results_3d(results):
    """Print timing results for all vector sizes and implementations."""

    lowest = sorted(results.keys())[0]
    names = list(results[lowest].keys())

    labels = " ".join(f"{name + ' (s)':>14}" for name in names)
    headers = f"{'n vectors':>12} {labels}"
    width = len(headers)

    print("Vector x Matrix multiplication timings")
    print("=" * width)
    print(headers)
    print("-" * width)

    for n in results.keys():
        timings = results[n]
        values = ",".join(f"{timings[name]:>14.8f}" for name in names)
        print(f"{n:>12_d},{values}")

    print("=" * width)




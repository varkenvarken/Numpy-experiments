import numpy as np

from vector_matrix_multiplication.vecmatmult import (
    list_vecs_times_matrix_einsum,
    list_vecs_times_matrix_einsum_in_place,
    vec3d_times_matrix_naive,
    list_vecs_times_matrix_numpy,
    list_vecs_times_matrix_numpy_matmul,
    vec4d_times_matrix_naive
)


def test_vec3d_times_matrix_naive():
    # unit vector X, Y, and Z
    test_vectors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    # 45 degrees clockwise rotation around the z-axis (looking down along the z-axis)
    test_matrix = np.array(((0.7071067690849304, -0.7071067690849304, 0.0),
                            (0.7071067690849304, 0.7071067690849304, 0.0),
                            (0.0, 0.0, 1.0)))
    # expected results
    R = 0.7071067690849304
    exp_vectors = np.array(
        [[R, R, 0], [-R, R, 0], [0, 0, 1], [0, 1.41421354, 1.]])

    res_naive = vec3d_times_matrix_naive(test_vectors, test_matrix)

    assert res_naive.shape == test_vectors.shape
    np.testing.assert_allclose(
        res_naive,
        exp_vectors,
        rtol=1e-5,
        atol=1e-8,
        err_msg="Naive output does match not expected output",
    )


def test_vec4d_times_matrix_naive():
    # unit vector X, Y, and Z, all with w = 1
    test_vectors = np.array(
        [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 1]])
    # 45 degrees clockwise rotation around the z-axis (looking down along the z-axis)
    # while translating 1 unit in the z-direction at the same time
    test_matrix = np.array(((0.7071067690849304, -0.7071067690849304, 0.0, 0.0),
                            (0.7071067690849304, 0.7071067690849304, 0.0, 0.0),
                            (0.0, 0.0, 1.0, 1.0),
                            (0.0, 0.0, 0.0, 1.0)))
    # expected results
    R = 0.7071067690849304
    exp_vectors = np.array(
        [[R, R, 1, 1], [-R, R, 1, 1], [0, 0, 2, 1], [0, 1.41421354, 2, 1]])

    res_naive = vec4d_times_matrix_naive(test_vectors, test_matrix)

    assert res_naive.shape == test_vectors.shape
    np.testing.assert_allclose(
        res_naive,
        exp_vectors,
        rtol=1e-5,
        atol=1e-8,
        err_msg="Naive output does match not expected output",
    )


def test_vec3d_times_matrix_numpy():
    # unit vector X, Y, and Z
    test_vectors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    # 45 degrees clockwise rotation around the z-axis (looking down along the z-axis)
    test_matrix = np.array(((0.7071067690849304, -0.7071067690849304, 0.0),
                            (0.7071067690849304, 0.7071067690849304, 0.0),
                            (0.0, 0.0, 1.0)))
    # expected results
    R = 0.7071067690849304
    exp_vectors = np.array(
        [[R, R, 0], [-R, R, 0], [0, 0, 1], [0, 1.41421354, 1.]])

    res_naive = list_vecs_times_matrix_numpy(test_vectors, test_matrix)

    assert res_naive.shape == test_vectors.shape
    np.testing.assert_allclose(
        res_naive,
        exp_vectors,
        rtol=1e-5,
        atol=1e-8,
        err_msg="Numpy output does not match expected output",
    )


def test_vec3d_times_matrix_numpy_matmul():
    # unit vector X, Y, and Z
    test_vectors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    # 45 degrees clockwise rotation around the z-axis (looking down along the z-axis)
    test_matrix = np.array(((0.7071067690849304, -0.7071067690849304, 0.0),
                            (0.7071067690849304, 0.7071067690849304, 0.0),
                            (0.0, 0.0, 1.0)))
    # expected results
    R = 0.7071067690849304
    exp_vectors = np.array(
        [[R, R, 0], [-R, R, 0], [0, 0, 1], [0, 1.41421354, 1.]])

    res_naive = list_vecs_times_matrix_numpy_matmul(test_vectors, test_matrix)

    assert res_naive.shape == test_vectors.shape
    np.testing.assert_allclose(
        res_naive,
        exp_vectors,
        rtol=1e-5,
        atol=1e-8,
        err_msg="Numpy output does not match expected output",
    )


def test_vec3d_times_matrix_einsum():
    # unit vector X, Y, and Z
    test_vectors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    # 45 degrees clockwise rotation around the z-axis (looking down along the z-axis)
    test_matrix = np.array(((0.7071067690849304, -0.7071067690849304, 0.0),
                            (0.7071067690849304, 0.7071067690849304, 0.0),
                            (0.0, 0.0, 1.0)))
    # expected results
    R = 0.7071067690849304
    exp_vectors = np.array(
        [[R, R, 0], [-R, R, 0], [0, 0, 1], [0, 1.41421354, 1.]])

    res_naive = list_vecs_times_matrix_einsum(test_vectors, test_matrix)

    assert res_naive.shape == test_vectors.shape
    np.testing.assert_allclose(
        res_naive,
        exp_vectors,
        rtol=1e-5,
        atol=1e-8,
        err_msg="Einsum output does not match expected output",
    )


def test_vec4d_times_matrix_numpy():
    # unit vector X, Y, and Z, all with w = 1
    test_vectors = np.array(
        [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 1]])
    # 45 degrees clockwise rotation around the z-axis (looking down along the z-axis)
    # while translating 1 unit in the z-direction at the same time
    test_matrix = np.array(((0.7071067690849304, -0.7071067690849304, 0.0, 0.0),
                            (0.7071067690849304, 0.7071067690849304, 0.0, 0.0),
                            (0.0, 0.0, 1.0, 1.0),
                            (0.0, 0.0, 0.0, 1.0)))
    # expected results
    R = 0.7071067690849304
    exp_vectors = np.array(
        [[R, R, 1, 1], [-R, R, 1, 1], [0, 0, 2, 1], [0, 1.41421354, 2, 1]])

    res_naive = list_vecs_times_matrix_numpy(test_vectors, test_matrix)

    assert res_naive.shape == test_vectors.shape
    np.testing.assert_allclose(
        res_naive,
        exp_vectors,
        rtol=1e-5,
        atol=1e-8,
        err_msg="Numpy output does not match expected output",
    )


def test_vec4d_times_matrix_numpy_matmul():
    # unit vector X, Y, and Z, all with w = 1
    test_vectors = np.array(
        [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 1]])
    # 45 degrees clockwise rotation around the z-axis (looking down along the z-axis)
    # while translating 1 unit in the z-direction at the same time
    test_matrix = np.array(((0.7071067690849304, -0.7071067690849304, 0.0, 0.0),
                            (0.7071067690849304, 0.7071067690849304, 0.0, 0.0),
                            (0.0, 0.0, 1.0, 1.0),
                            (0.0, 0.0, 0.0, 1.0)))
    # expected results
    R = 0.7071067690849304
    exp_vectors = np.array(
        [[R, R, 1, 1], [-R, R, 1, 1], [0, 0, 2, 1], [0, 1.41421354, 2, 1]])

    res_naive = list_vecs_times_matrix_numpy_matmul(test_vectors, test_matrix)

    assert res_naive.shape == test_vectors.shape
    np.testing.assert_allclose(
        res_naive,
        exp_vectors,
        rtol=1e-5,
        atol=1e-8,
        err_msg="Numpy output does not match expected output",
    )


def test_vec4d_times_matrix_einsum():
    # unit vector X, Y, and Z, all with w = 1
    test_vectors = np.array(
        [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 1]])
    # 45 degrees clockwise rotation around the z-axis (looking down along the z-axis)
    # while translating 1 unit in the z-direction at the same time
    test_matrix = np.array(((0.7071067690849304, -0.7071067690849304, 0.0, 0.0),
                            (0.7071067690849304, 0.7071067690849304, 0.0, 0.0),
                            (0.0, 0.0, 1.0, 1.0),
                            (0.0, 0.0, 0.0, 1.0)))
    # expected results
    R = 0.7071067690849304
    exp_vectors = np.array(
        [[R, R, 1, 1], [-R, R, 1, 1], [0, 0, 2, 1], [0, 1.41421354, 2, 1]])

    res_naive = list_vecs_times_matrix_einsum(test_vectors, test_matrix)

    assert res_naive.shape == test_vectors.shape
    np.testing.assert_allclose(
        res_naive,
        exp_vectors,
        rtol=1e-5,
        atol=1e-8,
        err_msg="Einsum output does not match expected output",
    )

def test_list_vecs_times_matrix_einsum_in_place():
    # unit vector X, Y, and Z, all with w = 1
    test_vectors = np.array(
        [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 1]], dtype=np.float64)
    # 45 degrees clockwise rotation around the z-axis (looking down along the z-axis)
    # while translating 1 unit in the z-direction at the same time
    test_matrix = np.array(((0.7071067690849304, -0.7071067690849304, 0.0, 0.0),
                            (0.7071067690849304, 0.7071067690849304, 0.0, 0.0),
                            (0.0, 0.0, 1.0, 1.0),
                            (0.0, 0.0, 0.0, 1.0)))
    # expected results
    R = 0.7071067690849304
    exp_vectors = np.array(
        [[R, R, 1, 1], [-R, R, 1, 1], [0, 0, 2, 1], [0, 1.41421354, 2, 1]])

    res_naive = list_vecs_times_matrix_einsum_in_place(test_vectors, test_matrix)

    assert res_naive.shape == test_vectors.shape
    np.testing.assert_allclose(
        res_naive,
        exp_vectors,
        rtol=1e-5,
        atol=1e-8,
        err_msg="Einsum output does not match expected output",
    )

def test_vector_matrix_multiplication():
    # compare the different implementations
    n = 100
    np.random.seed(42)

    test_vectors = np.random.randn(n, 3)
    test_matrix = np.random.randn(3, 3)

    res_naive = vec3d_times_matrix_naive(test_vectors, test_matrix)
    res_numpy = list_vecs_times_matrix_numpy(test_vectors, test_matrix)
    res_einsum = list_vecs_times_matrix_einsum(test_vectors, test_matrix)
    res_matmul = list_vecs_times_matrix_numpy_matmul(test_vectors, test_matrix)
    assert res_naive.shape == (
        n, 3), f"Expected shape ({n}, 3), got {res_naive.shape}"
    assert res_numpy.shape == (
        n, 3), f"Expected shape ({n}, 3), got {res_numpy.shape}"
    assert res_einsum.shape == (
        n, 3), f"Expected shape ({n}, 3), got {res_einsum.shape}"
    assert res_matmul.shape == (
        n, 3), f"Expected shape ({n}, 3), got {res_matmul.shape}"

    np.testing.assert_allclose(
        res_naive,
        res_numpy,
        rtol=1e-5,
        atol=1e-8,
        err_msg="Naive output does not match NumPy output",
    )
    np.testing.assert_allclose(
        res_einsum,
        res_numpy,
        rtol=1e-5,
        atol=1e-8,
        err_msg="Einsum output does not match NumPy output",
    )
    np.testing.assert_allclose(
        res_matmul,
        res_numpy,
        rtol=1e-5,
        atol=1e-8,
        err_msg="Matmul output does not match NumPy output",
    )

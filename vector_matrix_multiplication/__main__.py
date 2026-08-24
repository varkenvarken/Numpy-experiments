from .vecmatmult import benchmark_vector_matrix_multiplication_3d, benchmark_vector_matrix_multiplication_4d, print_benchmark_results_3d


if __name__ == "__main__":
    # print("3d: n x (9 multiplications + 6 additions)\n")
    # print_benchmark_results_3d(benchmark_vector_matrix_multiplication_3d())
    print("\n4d: n x (16 multiplications + 12 additions)\n")
    print_benchmark_results_3d(benchmark_vector_matrix_multiplication_4d())

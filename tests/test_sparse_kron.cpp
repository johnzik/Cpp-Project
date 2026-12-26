#include <iostream>
#include <vector>
#include "../inc/sparse.hpp"

using namespace sparse;

int main()
{
    std::cout << "=== Testing Sparse Kron operator ===\n\n";

    // --- Test 1: Same 2x2 x 2x3 case as dense kron ---
    // A = [1 2; 3 0]
    std::vector<float>   A_vals = {1, 2, 3};
    std::vector<MKL_INT> A_cols = {0, 1, 0};
    std::vector<MKL_INT> A_rows = {0, 2, 3};
    matrix<float> A(A_vals, A_cols, A_rows, 2, 2);

    // B = [10 20 30; 40 50 60]
    std::vector<float>   B_vals = {10, 20, 30, 40, 50, 60};
    std::vector<MKL_INT> B_cols = {0, 1, 2, 0, 1, 2};
    std::vector<MKL_INT> B_rows = {0, 3, 6};
    matrix<float> B(B_vals, B_cols, B_rows, 2, 3);

    std::vector<float> E1_vals = {10, 20, 30, 20, 40, 60,
                                  40, 50, 60, 80, 100, 120,
                                  30, 60, 90,
                                  120, 150, 180};
    std::vector<MKL_INT> E1_cols = {0, 1, 2, 3, 4, 5,
                                    0, 1, 2, 3, 4, 5,
                                    0, 1, 2,
                                    0, 1, 2};
    std::vector<MKL_INT> E1_rows = {0, 6, 12, 15, 18};
    matrix<float> expected1(E1_vals, E1_cols, E1_rows, 4, 6);

    matrix<float> C1 = kron(A, B);
    std::cout << "Test 1 (2x2 kron 2x3):\n";
    C1.print2D();
    std::cout << "Match expected: " << (C1 == expected1 ? "PASS" : "FAIL") << "\n\n";

    // --- Test 2: Truly sparse with empty rows in both A and B ---
    // A2 (3x2) = [0 2; 0 0; 5 0]
    matrix<float> A2({2, 5}, std::vector<MKL_INT>{1, 0}, std::vector<MKL_INT>{0, 1, 1, 2}, 3, 2);
    // B2 (2x3) = [3 0 4; 0 0 0]
    matrix<float> B2({3, 4}, std::vector<MKL_INT>{0, 2}, std::vector<MKL_INT>{0, 2, 2}, 2, 3);

    matrix<float> expected2(
        {6, 8, 15, 20},
        std::vector<MKL_INT>{3, 5, 0, 2},
        std::vector<MKL_INT>{0, 2, 2, 2, 2, 4, 4},
        6, 6
    );

    matrix<float> C2 = kron(A2, B2);
    std::cout << "Test 2 (empty rows & gaps): "
              << (C2 == expected2 ? "PASS" : "FAIL") << "\n\n";

    // --- Test 3: Identity property kron(I(2), I(3)) == I(6) ---
    matrix<double> C3 = kron(matrix<double>::I(2), matrix<double>::I(3));
    matrix<double> expected3 = matrix<double>::I(6);
    std::cout << "Test 3 (I(2) kron I(3) == I(6)): "
              << (C3 == expected3 ? "PASS" : "FAIL") << "\n";

    return 0;
}
#include <iostream>
#include <cassert>
#include <stdexcept>
#include "../inc/matrix.hpp"

using namespace dense;

int main()
{
    std::cout << "Testing dense const operator()..." << std::endl;

    // 1. 2D matrix test:
    // [1, 2, 3;
    //  4, 5, 6]
    matrix<double> M(2, 3);
    M.set_values(1.0, 2.0, 3.0,
                 4.0, 5.0, 6.0);

    // Const reference guarantees the const overload is called
    const matrix<double>& cM = M;

    std::cout << "Expected 2D values: 1 3 5 6" << std::endl;
    std::cout << "Actual   2D values: "
              << cM(0, 0) << ' ' << cM(0, 2) << ' '
              << cM(1, 1) << ' ' << cM(1, 2) << std::endl;

    assert(cM(0, 0) == 1.0);
    assert(cM(0, 2) == 3.0);
    assert(cM(1, 1) == 5.0);
    assert(cM(1, 2) == 6.0);

    // Uncommenting the line below should fail to compile (read-only check):
    // cM(0, 0) = 99.0;

    // 2. 3D tensor test (2 x 2 x 2, row-major values 0..7)
    matrix<double> T(2, 2, 2);
    T.set_values(0.0, 1.0, 2.0, 3.0,
                 4.0, 5.0, 6.0, 7.0);

    const matrix<double>& cT = T;

    std::cout << "Expected 3D values: 0 3 5 7" << std::endl;
    std::cout << "Actual   3D values: "
              << cT(0, 0, 0) << ' ' << cT(0, 1, 1) << ' '
              << cT(1, 0, 1) << ' ' << cT(1, 1, 1) << std::endl;

    assert(cT(0, 0, 0) == 0.0);
    assert(cT(0, 1, 1) == 3.0);
    assert(cT(1, 0, 1) == 5.0);
    assert(cT(1, 1, 1) == 7.0);

    // 3. Out-of-bounds & wrong dimension count checks
    bool caught_oob = false;
    try {
        (void)cM(2, 0); // row 2 is out of bounds for 2x3
    } catch (const std::out_of_range&) {
        caught_oob = true;
    }
    assert(caught_oob);

    bool caught_wrong_dims = false;
    try {
        (void)cM(0, 0, 0); // 3 indices for a 2D matrix
    } catch (const std::out_of_range&) {
        caught_wrong_dims = true;
    }
    assert(caught_wrong_dims);

    std::cout << "All const operator() tests passed!" << std::endl;
    return 0;
}
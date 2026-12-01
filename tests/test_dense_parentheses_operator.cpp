#include <iostream>
#include <cassert>
#include <stdexcept>
#include <utility>
#include "../inc/dense.hpp"

using namespace dense;

int main()
{
    std::cout << "Testing dense non-const operator()..." << std::endl;

    // 1. 2D matrix writes and in-place modification
    matrix<double> M(2, 3);
    M(0, 0) = 1.0;
    M(0, 1) = 2.0;
    M(0, 2) = 3.0;
    M(1, 0) = 4.0;
    M(1, 1) = 5.0;
    M(1, 2) = 6.0;

    // In-place update through returned reference
    M(1, 2) += 10.0; // becomes 16.0

    std::cout << "Expected 2D matrix:\n[1, 2, 3; 4, 5, 16]\nActual:" << std::endl;
    M.print2D();

    assert(M.get_value_at(0) == 1.0);
    assert(M.get_value_at(2) == 3.0);
    assert(M.get_value_at(4) == 5.0);
    assert(M.get_value_at(5) == 16.0);
    assert(M(1, 2) == 16.0);

    // 2. 3D tensor writes (2 x 2 x 2)
    matrix<double> T(2, 2, 2);
    T(0, 0, 0) = 10.0;
    T(0, 1, 1) = 20.0; // flat index: 0*4 + 1*2 + 1*1 = 3
    T(1, 0, 1) = 30.0; // flat index: 1*4 + 0*2 + 1*1 = 5
    T(1, 1, 1) = 40.0; // flat index: 1*4 + 1*2 + 1*1 = 7

    assert(T.get_value_at(0) == 10.0);
    assert(T.get_value_at(3) == 20.0);
    assert(T.get_value_at(5) == 30.0);
    assert(T.get_value_at(7) == 40.0);

    // 3. Out-of-bounds & wrong dimension count checks
    bool caught_oob = false;
    try {
        M(0, 3) = 99.0; // col 3 is out of bounds for 2x3
    } catch (const std::out_of_range&) {
        caught_oob = true;
    }
    assert(caught_oob);

    bool caught_wrong_dims = false;
    try {
        M(0) = 99.0; // 1 index for a 2D matrix
    } catch (const std::out_of_range&) {
        caught_wrong_dims = true;
    }
    assert(caught_wrong_dims);

    // 4. Move semantics check: accessing moved-from matrix safely throws
    matrix<double> moved = std::move(M);
    assert(moved(1, 2) == 16.0);

    bool caught_moved_from = false;
    try {
        M(0, 0) = 1.0; // M is now empty after std::move
    } catch (const std::out_of_range&) {
        caught_moved_from = true;
    }
    assert(caught_moved_from);

    // If you added ref-qualifiers (&, const&, &&), uncommenting this should fail to compile:
    // (moved + moved)(0, 0) = 5.0;

    std::cout << "All non-const operator() tests passed!" << std::endl;
    return 0;
}
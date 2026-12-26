#include <iostream>
#include "../inc/dense.hpp"

using namespace dense;

int main()
{
    std::cout << "=== Testing Dense Kron operator... ===\n" << std::endl;

    matrix<float> A(2,2);
    A.set_values(1,2,3,0);
    std::cout << "A values: ";
    A.print2D();

    matrix<float> B(2,3);
    B.set_values(10,20,30,40,50,60);
    std::cout << "B values: ";
    B.print2D();

    std::cout << "Expected result:\n" << "C: [10, 20, 30, 20, 40, 60; 40, 50, 60, 80, 100, 120; 30, 60, 90, 0, 0, 0; 120, 150, 180, 0, 0, 0]\n" << std::endl;

    matrix<float> C(4,6);
    C = kron(A,B);
    std::cout << "Operation result: \nC: ";
    C.print2D();
}
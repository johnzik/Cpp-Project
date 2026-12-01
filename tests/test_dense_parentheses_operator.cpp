#include "../inc/matrix.hpp"
using namespace dense;

int main()
{
    matrix<float> A = {2,2,2};
    A(0,0,0) = 1;
    A(1,1,0) = 2;
    A(0,0,1) = 3;

    float x = A(0,0,0);
    float y = A(1,1,0);
    float z = A(0,0,1);

    std::cout << "=== Testing operator() overload ===\n" << std::endl;
    std::cout << "Expected value of A(0,0,0) = 1, A(1,1,0) = 2, A(0,0,1) = 3, A(0,1,1) = 0\n" << std::endl;
    std::cout << "Value of A(0,0,0) = " << x << ", A(1,1,0) = " << y << ", A(0,0,1) = " << z << ", A(0,1,1) = " << A(0,1,1) << std::endl;
}
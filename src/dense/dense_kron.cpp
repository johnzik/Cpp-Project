#include "../inc/dense.hpp"

namespace dense {
    
template<typename T>
matrix<T> kron(const matrix<T>& A, const matrix<T>& B) {
    if (A.get_nod() != 2 || B.get_nod() != 2) {
        throw std::invalid_argument("kron requires two 2D matrices.");
    }

    const size_t m = A.get_dim_size(0);
    const size_t n = A.get_dim_size(1);
    const size_t p = B.get_dim_size(0);
    const size_t q = B.get_dim_size(1);

    matrix<T> C(m * p, n * q);
    if (m == 0 || n == 0 || p == 0 || q == 0) {
        return C;
    }

    const T* a_data = A.get_const_values_data();
    const T* b_data = B.get_const_values_data();
    T* __restrict c_data = C.get_values_data(); // only C needs __restrict

    const size_t c_cols = n * q;

    for (size_t i = 0; i < m; ++i) {
        const T* a_row = a_data + i * n;
        for (size_t k = 0; k < p; ++k) {
            const T* b_row = b_data + k * q;
            T* __restrict c_row = c_data + (i * p + k) * c_cols;
            for (size_t j = 0; j < n; ++j) {
                const T a_ij = a_row[j];
                if (a_ij == T{0}) continue;
                T* __restrict c_block = c_row + j * q;
                for (size_t l = 0; l < q; ++l) {
                    c_block[l] = a_ij * b_row[l];
                }
            }
        }
    }
    return C;
}

template matrix<float> kron(const matrix<float>&, const matrix<float>&);
template matrix<double> kron(const matrix<double>&, const matrix<double>&);
template matrix<std::complex<float>> kron(const matrix<std::complex<float>>&, const matrix<std::complex<float>>&);
template matrix<std::complex<double>> kron(const matrix<std::complex<double>>&, const matrix<std::complex<double>>&);
}
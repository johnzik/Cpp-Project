#include "../../inc/sparse.hpp"

namespace sparse{

template<typename T>
matrix<T> kron(const matrix<T>& A, const matrix<T>& B)
{
    const std::pair<size_t, size_t> shapeA = A.shape();
    const std::pair<size_t, size_t> shapeB = B.shape();

    const size_t mA = shapeA.first;
    const size_t nA = shapeA.second;
    const size_t mB = shapeB.first;
    const size_t nB = shapeB.second;

    const std::vector<T>& a_vals = A.get_values_data_const();
    const std::vector<MKL_INT>& a_cols = A.get_col_idx_const();
    const std::vector<MKL_INT>& a_rows = A.get_row_idx_const();

    const std::vector<T>& b_vals = B.get_values_data_const();
    const std::vector<MKL_INT>& b_cols = B.get_col_idx_const();
    const std::vector<MKL_INT>& b_rows = B.get_row_idx_const();

    const size_t mC = mA * mB;
    const size_t nC = nA * nB;
    const size_t nnzC = a_vals.size() * b_vals.size();

    std::vector<T> valC;
    std::vector<MKL_INT> colC;
    std::vector<MKL_INT> rowC(mC + 1, 0);

    if (mC == 0 || nC == 0 || nnzC == 0) {
        return matrix<T>(valC, colC, rowC, mC, nC);
    }

    valC.reserve(nnzC);
    colC.reserve(nnzC);
    
    for (size_t iA = 0; iA < mA; ++iA) {
        for (size_t iB = 0; iB < mB; ++iB) {
            for (MKL_INT idxA = a_rows[iA]; idxA < a_rows[iA + 1]; ++idxA) {
                const T valA = a_vals[idxA];
                const MKL_INT jA = a_cols[idxA];

                for (MKL_INT idxB = b_rows[iB]; idxB < b_rows[iB + 1]; ++idxB) {
                    const T valB = b_vals[idxB];
                    const MKL_INT jB = b_cols[idxB];

                    const MKL_INT jC = jA * static_cast<MKL_INT>(nB) + jB;
                    valC.push_back(valA * valB);
                    colC.push_back(jC);
                }
            }

            const size_t iC = iA * mB + iB;
            rowC[iC + 1] = static_cast<MKL_INT>(valC.size());
        }
    }

    return matrix<T>(valC, colC, rowC, mC, nC);
}

template matrix<float> kron(const matrix<float>&, const matrix<float>&);
template matrix<double> kron(const matrix<double>&, const matrix<double>&);
template matrix<std::complex<float>> kron(const matrix<std::complex<float>>&, const matrix<std::complex<float>>&);
template matrix<std::complex<double>> kron(const matrix<std::complex<double>>&, const matrix<std::complex<double>>&);
}
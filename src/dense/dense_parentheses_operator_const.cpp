#include "../inc/dense.hpp"
#include <array>
#include <type_traits>
using namespace dense;

template<typename T>
template<typename... Indices>
const T& matrix<T>::operator()(Indices... indices) const {
    static_assert(sizeof...(Indices) > 0, "At least one index must be provided.");
    static_assert((std::is_integral_v<Indices> && ...), "Matrix indices must be integral types.");

    if (sizeof...(Indices) != dim_size.size()) {
        throw std::out_of_range("Number of indices does not match matrix dimensions.");
    }

    const std::array<size_t, sizeof...(Indices)> coords = {
        static_cast<size_t>(indices)...
    };

    size_t flat_index = 0;
    for (size_t i = 0; i < sizeof...(Indices); ++i) {
        if (coords[i] >= dim_size[i]) {
            throw std::out_of_range("Matrix index out of bounds.");
        }
        flat_index += coords[i] * static_cast<size_t>(precomputed_strides[i]);
    }

    return values[flat_index];
}

// Explicit instantiations for 1D, 2D, 3D and 4D indexing (size_t and int)
#define INSTANTIATE_DENSE_OP_CALL_CONST(T) \
    template const T& dense::matrix<T>::operator()<size_t>(size_t) const; \
    template const T& dense::matrix<T>::operator()<size_t, size_t>(size_t, size_t) const; \
    template const T& dense::matrix<T>::operator()<size_t, size_t, size_t>(size_t, size_t, size_t) const; \
    template const T& dense::matrix<T>::operator()<size_t, size_t, size_t, size_t>(size_t, size_t, size_t, size_t) const; \
    template const T& dense::matrix<T>::operator()<int>(int) const; \
    template const T& dense::matrix<T>::operator()<int, int>(int, int) const; \
    template const T& dense::matrix<T>::operator()<int, int, int>(int, int, int) const; \
    template const T& dense::matrix<T>::operator()<int, int, int, int>(int, int, int, int) const;

INSTANTIATE_DENSE_OP_CALL_CONST(float)
INSTANTIATE_DENSE_OP_CALL_CONST(double)
INSTANTIATE_DENSE_OP_CALL_CONST(std::complex<float>)
INSTANTIATE_DENSE_OP_CALL_CONST(std::complex<double>)
#undef INSTANTIATE_DENSE_OP_CALL_CONST
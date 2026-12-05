// Instantiate the copy used for the row-major work matrix in a wide singular-value decomposition.
#include <uni20/linalg/async/cuda/matrix_work.hpp>
#include <uni20/tensor/tensor.hpp>

namespace uni20::linalg::detail
{
template async::AsyncTask co_copy_cuda_matrix(async::shared_storage<CudaTensor<double, 2, RowMajor>>&,
                                              CudaTensor<double, 2> const&);
}

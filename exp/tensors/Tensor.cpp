#include "Tensor.h"

std::generator<std::span<float>> Tensor::nextEmbedding()
{
     const uint32_t stride = rowStride();
     for (size_t pos = 0; pos + stride <= flatTensor.size(); pos += stride)
     {
         co_yield std::span(flatTensor).subspan(pos, stride);
     }
}
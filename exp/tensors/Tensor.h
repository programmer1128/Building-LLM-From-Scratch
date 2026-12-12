#pragma once
#include <cstdint>
#include <ostream>
#include <vector>
#include <generator>
#include <span>

struct Tensor
{
     uint32_t rows;
     uint32_t tokenSlots;
     uint32_t dimensions;
     std::vector<float> flatTensor;
    
     uint32_t rowStride() const noexcept 
     { 
         return dimensions * tokenSlots; 
     }

     std::generator<std::span<float>> nextEmbedding();

     friend std::ostream& operator<< (std::ostream& out, const Tensor& tensor)
     {
         out<<"[\n";
         uint32_t d=0;
         for(float val:tensor.flatTensor)
         {
             if(d==0)
             {
                 out<<"[ ";
             }
             out<<val<<" ";
             if(d!=tensor.dimensions-1)
             {
                 out<<",";
             }
             else 
             {
                 d=0;
                 out<<" ]\n";
                 continue;
             }
             d++;
         }
         out<<"]\n";
         return out;
     }
};
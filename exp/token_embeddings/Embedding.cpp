#include "Embedding.h"
#include <random>
#include <stdexcept>

void Embedding::buildTokenEmbeddingTable(std::mt19937& rng)
{
     // for building the token embedding table, we need to represent every token id with a 
     // d dimensional vector, of values taken  from the normal distribution based on
     // the mean and standard deviation as per provided by the user or falling back to
     // default values

     //setting up the normal distribution generator
     std::normal_distribution<float> dist(this->mean, this->std);

     tokenEmbeddingTable.reserve(dimensionsSize*maxTokenID);

     //now we set up the n-d vectors for all the token ids we have
     for(uint32_t id=0;id<this->maxTokenID;id++)
     {
         //for every token id we have to build up the n-d vector
         for(uint32_t d=0;d<dimensionsSize;d++)
         {
             tokenEmbeddingTable.emplace_back(dist(rng));
         }
         //std::cout<<"token size = "<<positionEmbeddingTable[id].size()<<"\n";
     }
}

void Embedding::buildPositionEmbeddingTable(std::mt19937& rng)
{
     //for building the position embedding table, we have to represent evefry position of the 
     //token ids in the batch with a n-d embedding vector

     //we use the same normal distribution for the positional embedding as well
     //there will be max batch.sequencelength-1 positions for every batch
     //setting up the normal distribution generator
     std::normal_distribution<float> dist(this->mean, this->std);

     positionEmbeddingTable.reserve(dimensionsSize*maxPosition);

     for(uint32_t pos=0;pos<maxPosition;pos++)
     {
         for(uint32_t d=0;d<dimensionsSize;d++)
         {
             positionEmbeddingTable.emplace_back(dist(rng));
         }
         //std::cout<<"pos size = "<<positionEmbeddingTable[pos].size()<<"\n";
     }
}

void Embedding::buildEmbeddingTable()
{
     std::mt19937 rng(123);
     buildTokenEmbeddingTable(rng);
     buildPositionEmbeddingTable(rng);
}


Tensor Embedding::buildTensor(Batch &batch) const
{
     if (batch.sequenceLength > maxPosition)
     {
         throw std::out_of_range("Batch sequenceLength exceeds maxPosition");
     }
     //visually the tensor is a matrix, where every row is of tokenIDs and every token
     //id is again represented by a n-d vector
     /*
     |[[a1, a2, a3], [b1, b2, b3], [c1, c2, c3]]
     |[[d1, d2, d3], [e1, e2, e3], [f1, f2, f3]]
     |......
     
     the tensor will be like this. But a normal representation of the tensor in s
     std::vector<std::vector<std::vector<float>>> causes heavy heap allocations, CPU cache misses
     hence reducing performance. so we flat out the entire tensor table like this

     [[a1, a2, a3], [b1, b2, b3], [c1, c2, c3]], [[d1, d2, d3], [e1, e2, e3], [f1, f2, f3]]...
     |_________________________________________|
     This is a single row of the tensor matrix of size dimensionSize*tokenSlots
     so the total size of this vector will be dimensionSize*tokenSlots*batchSize
     batchSize is the number of rows
     */
     //std::cout<<"Declaring tensor\n";
     Tensor tensor;

     //initialise parameters of the tensor
     tensor.rows = batch.batchSize;
     tensor.dimensions= this->dimensionsSize;
     tensor.tokenSlots= batch.sequenceLength;

     const uint64_t size= static_cast<uint64_t>(dimensionsSize)*batch.sequenceLength*batch.batchSize;
     tensor.flatTensor.resize(size);
     
     //we have the token embedding corresponding to the tokenID in the embedding table
     //and the batch also contains a flat vector of the tokenIDs, so for every token
     //id we take the embedding vector and the positional vector for that position
     //sum them up and get our final embedding for a particular tokenID at a particular position

     //for a batch, there are max sequencelength-1 positions in a row. so we keep a track of the positions
     //as soon as it reaches sequencelength, we set it back to zero
     
     //std::cout<<"token id size = "<<tokenIDS.size()<<"\n";
     
     for (uint32_t row = 0; row < batch.batchSize; ++row)
     {
         for (uint32_t pos = 0; pos < batch.sequenceLength; ++pos)
         {
             const uint32_t id = batch.input[row * batch.sequenceLength + pos];
             if (id >= maxTokenID)
             {
                 throw std::out_of_range("Token ID exceeds maxTokenID");
             }

             //tokVec points to the memory location of a flattened vector
             // by offset of id*dimension size since we
             //have the token embedding table now flattened into a 1d vector
             //same happens for the position vector as well and then we access the elements

             //at the positions for a length of dimension d as per the embedding dimension
             const float* tokVec = &tokenEmbeddingTable[static_cast<size_t>(id) * dimensionsSize];
             const float* posVec = &positionEmbeddingTable[static_cast<size_t>(pos) * dimensionsSize];

             //since the tensor is also flattened, we access the memory location of the tensor by
             //the same rule of pointer access on the flattened memory
             float* outVec = 
             &tensor.flatTensor[(static_cast<size_t>(row) * batch.sequenceLength + pos) * dimensionsSize];

             for (uint32_t k = 0; k < dimensionsSize; ++k)
             {
                 outVec[k] = tokVec[k] + posVec[k];
             }
         }
     }
     return tensor;
}
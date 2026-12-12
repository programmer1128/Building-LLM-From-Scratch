#pragma once
#include "../tensors/Tensor.h"
#include "../../DataLoaders/Batch.h"
#include <random>

class Embedding
{
     private:
     
     //dimension Size represents how many numbers define a particular token id
     //it is basically a vector of n values representing the token id so a n-dimensional vector
     uint32_t dimensionsSize=3;

     //the mean and standard deviation parameters define the parameter range for the initial setup
     //of the embedding table. We use the normal distribution for generating the parameters initially
     //with the default values as given or take the user defined values if provided in constructor
     float mean=0.0;
     float std=0.02f;

     uint32_t maxTokenID;
     uint32_t maxPosition;

     //std::flat_map<uint32_t,std::vector<float>> tokenEmbeddingTable;
     //std::flat_map<uint32_t,std::vector<float>> positionEmbeddingTable;

     std::vector<float> tokenEmbeddingTable;
     std::vector<float> positionEmbeddingTable;

     void buildTokenEmbeddingTable(std::mt19937& rng);

     void buildPositionEmbeddingTable(std::mt19937& rng);

     void buildEmbeddingTable();

     public:
 
     Embedding(uint32_t d=3,uint32_t maxTokenID=256, uint32_t maxPosition=256, 
         float mean=0.0, float std=0.02f)
     {
         this->dimensionsSize=d;
         this->mean=mean;
         this->std=std;
         this->maxTokenID=maxTokenID;
         this->maxPosition=maxPosition;
         buildEmbeddingTable();
     }

     Tensor buildTensor(Batch &batch) const;
};
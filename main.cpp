#include "exp/tokenizers/BPE_Tokenizer.h"
#include "DataLoaders/DataLoader.h"
#include "DataLoaders/DataLoaderConfig.h"
#include "DataLoaders/Batch.h"
#include "exp/token_embeddings/Embedding.h"
#include "exp/tensors/Tensor.h"
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace
{
     std::filesystem::path resolveConfigPath(int argc, char* argv[])
     {
          if (argc > 1)
          {
               return argv[1];
          }
          const std::filesystem::path localPath = "configs/DataConfigs/Data_Loader_Config.toml";
          if (std::filesystem::exists(localPath))
          {
               return localPath;
          }
#ifdef GPT_PROJECT_ROOT
          const std::filesystem::path rootPath = std::filesystem::path(GPT_PROJECT_ROOT) / localPath;
          if (std::filesystem::exists(rootPath))
          {
               return rootPath;
          }
#endif
          return localPath;
     }
}

int main(int argc, char* argv[])
{
     const std::filesystem::path configPath = resolveConfigPath(argc, argv);
     const DataLoaderConfig dataConfig = DataLoaderConfig::fromTomlFile(configPath);

     if (dataConfig.sequenceLength > std::numeric_limits<uint32_t>::max())
     {
          throw std::overflow_error("sequenceLength exceeds Embedding uint32_t maxPosition");
     }

     std::cout << "Loaded DataLoaderConfig from " << configPath << ":\n"
               << "  sequence_length=" << dataConfig.sequenceLength
               << ", stride=" << dataConfig.stride
               << ", batch_size=" << dataConfig.batchSize
               << ", shuffle=" << (dataConfig.shuffle ? "true" : "false")
               << ", drop_last=" << (dataConfig.dropLast ? "true" : "false")
               << ", seed=" << dataConfig.seed << "\n\n";

     BPETokenizer tokenizer;
     std::string data="low low low lower lowest";

     tokenizer.init(data);
     tokenizer.display();
     std::cout<<"Enter the string\n";
     std::string str;
     std::getline(std::cin,str);
     std::vector<uint32_t>tokenIDs=tokenizer.encode(str);

     uint32_t max=0;
     for(const uint32_t& id:tokenIDs)
     {
         std::cout<<id<<" ";
         max=std::max(max,id);
     }
     std::cout<<"\n\n";

     std::cout<<tokenizer.decode(tokenIDs)<<"\n";

     DataLoader dataLoader(tokenIDs, dataConfig);
     if (dataLoader.numSamples() == 0)
     {
          std::cout << "No batches produced: need at least "
                    << (dataConfig.sequenceLength + 1)
                    << " tokens for sequence_length=" << dataConfig.sequenceLength
                    << ", got " << tokenIDs.size() << ".\n";
          return 0;
     }

     //simple training loop for 2 epochs
     Embedding emb(3, static_cast<uint32_t>(tokenizer.vocabSize()),
                   static_cast<uint32_t>(dataConfig.sequenceLength));
     for(size_t epoch=0; epoch<2;epoch++)
     {
         std::cout<<"epoch = "<<epoch<<"\n";
         while(auto batch = dataLoader.nextBatch())
         {
             std::cout<<"Batch is\n";
             std::cout<<*batch;
             
            
             Tensor t=emb.buildTensor((*batch));

             std::cout<<"Tensor for the batch is\n";
             std::cout<<t<<"\n";
         }
         //reset for the next epoch
         dataLoader.reset();
     }

     return 0;
}
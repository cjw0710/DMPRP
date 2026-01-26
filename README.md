## Dynamic Memory-enhanced Pattern Relevance Prediction for Long-tailed Graph Classification

## 1. Descriptions

The repository is organised as follows:

- dataset/: the original data and sampled subgraphs of the five benchmark datasets.
- main.py: the main entry of tail graph classificaiton.
- gin.py: base GIN model.
- PatternMemory.py: the module of pattern memory.
- utils.py: contains tool functions for loading the data and data split.
- subgraph_sample.py: contains codes for subgraph sampling.

## 2. Requirements

* Python: 3.11.14
* NumPy: 2.3.5
* NetworkX: 3.6.1
* PyTorch: 2.7.0

## 3. Running experiments

### Experimental environment

Our experimental environment is Windows11, and we train our model using NVIDIA GeForce RTX 5090 GPU with CUDA 12.8.

### How to run

(1) First run subgraph_sample.py to complete the step of subgraph sampling before running the main.py. Note that, the sampled subgraph data may occupy some storage space.

- python subgraph_sample.py

(2) Tail graph classification:

- python main.py --dataset PTC --K 72 --alpha 0.15 --mu1 0.5 --mu2 0.5  --mu3 0.1 --n_rw 2 --n_n 1 --n_g 1  --rw_steps 6 --device 0
- python main.py --dataset PROTEINS --K 227 --alpha 0.15 --mu1 2 --mu2 2  --mu3 2 --n_rw 1 --n_n 1 --n_g 1  --rw_steps 6 --device 0
- python main.py --dataset DD --K 236 --alpha 0.1 --mu1 0.5 --mu2 0.5 --mu3 0.5 --n_rw 1 --n_n 1 --n_g 1 --rw_steps 6 --device 0
- python main.py --dataset FRANK --K 922 --alpha 0.2 --mu1 1 --mu2 1 --mu3 0.5 --n_rw 2 --n_n 2 --n_g 2 --rw_steps 6 --device 0
- python main.py --dataset REDDIT --K 400 --alpha 0.1 --mu1 1 --mu2 1 --mu3 1 --n_rw 2 --n_n 1 --n_g 1 --rw_steps 6 --device 0

### Note

- We repeat the experiments for five times and average the results for report (with standard deviation). Note that, for the five runs, we employ seeds {0, 1, 2, 3, 4} for parameters initialization, respectively.
- The change of experimental environment (including the Requirements) may result in performance fluctuation for both the baselines and our model. To reproduce the results in the paper, please set the experimental environment as illustrated above as much as possible. The utilized parameter settings are illustrated in the python commands. Note that, for the possible case of our model performing a bit worse which originates from environment change, the readers can further tune the parameters, including $\mu_1$, $\mu_2$, $\mu_3$, $\alpha$ and $d_m$. In particular, for these four hyper-parameters, we recommend the authors to tune them in {0.1, 0.5, 1, 1.5, 2}, {0.1, 0.5, 1, 1.5, 2}, {0.1, 0.5, 1, 1.5, 2}, {0.05, 0.1, 0.15, 0.2, 0.25, 0.3}, {16, 32, 64, 128}, respectively. As the performance of our model highly relates to GIN, so the tuning of hyper-parameters for GIN is encouraged. When tuning the hyper-parameters for our model, please first fix the configuration of GIN for efficiency.
- To run the model on your own datasets, please refer to the following part (4. Input Data Format) for the dataset format.
- To tune the other hyper-parameters, please refer to main.py for more details.
  * In particular, for the number of head graphs (marked as K in the paper) in each dataset, which decides the division of the heads/tails, the readers can tune K to explore the effect of different head/tail divisions.
  * Parameters $n_n$, $n_g$, and $n_{rw}$are the numbers of training triplets used at the node-level, subgraph-level, and random-walk neighborhood-level, respectively. Performance may be further improved by appropriately increasing the number of training triplets.

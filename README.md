# Predicting Individual Decision-Making Via In-Context Learning

This is the formal implementation of the paper:

**Title:** 		Predicting Individual Decision-Making Via In-Context Learning

**Authors:**	Ruxi Gu, Yi-Long Lu*, Hang Zhang, Yizhou Wang, Zilei Wang, Wei Wang*

**Arxiv:**		https://arxiv.org/abs/2612.44201

\* Corresponding authors

## Framework

![1764689931713](Paper/Figs/PsyPFN.png)

## News

- [X] Release PsyPFN checkpoints of all versions.
- [X] Release the datasets for evaluation.
- [X] Release the detailed instruction for reproduction.
- [X] Release a convenient interface to use PsyPFN for decision-making predictions (See Part 2: Quick start).

## Getting started

### Part 1: Setup

#### 1.1 Environment Setup

Clone this repository:

```bash
git clone https://github.com/guruxi/PsyPFN.git
```

Create the python environment:

```bash
conda create -n PsyPFN python=3.11.7
conda activate PsyPFN
cd path/to/PsyPFN
pip install -r requirements.txt
```

**Note:** if you want to try PsyPFN-MoE, you should locally install tabpfn with an edited version in this repository:

```bash
cd ./Libs/TabPFN
pip install -e .
```

Then, download supplementary files from Google Drive:

* `supp`: Contains all the checkpoints, real-world datasets (HAB22, Lu2025, Psy2025), and result files.

  Link: https://drive.google.com/file/d/1f1ZqUQrDe8eqMS9ycKU02WJCvqvsvPE-/view?usp=sharing Password: 449844984498

Specifically, It contains a `PsyPFN `subfolder whose directory structure strictly matches that of **this project**. Therefore, when copying files from `supp` into this project, you can directly follow the corresponding relative paths in `supp` and place the files in the identical locations within this project.

In the following sections, the **root directory** is assumed to be `./PsyPFN` in this project, or `supp/PsyPFN`.

#### 1.2 Dataset preparation

* Copy the **HAB22** dataset from `supp` . Location: `./Dataset/HAB22_indiv/Individuals R1 data.RData`.
* Copy the **Lu2025** dataset from `supp`. Location:  `./Code/Analysis/Lu2025_evaluation/lu2025_utils/study2_binary_data_add_feats.csv`.
* Copy the **Psy2025** dataset from `supp`. Location:`./Code/Analysis/Psy2025_evaluation/dataset/formal_Psy2025/all_dataset/dataset_add_feats.csv`.

#### 1.3 Checkpoint preparation

Copy the dir that contains all versions of PsyPFN from `supp`. Location: `./Code/PsyPFN/PFN_checkpoints/`.

A brief introduction :

| Checkpoint      | Descriptions                                                                              |
| --------------- | ----------------------------------------------------------------------------------------- |
| PsyPFN.pt       | Our proposed model.                                                                       |
| PsyPFN-MoE.pt   | PsyPFN with MoE addition.                                                                 |
| PsyPFN-Human.pt | (Only for ablation study) TabPFN trained on HAB22 (without Pachur17).                     |
| PsyPFN-Human.pt | (Only for ablation study) TabPFN trained on HAB22 (without Pachur17), Lu2025 and Psy2025. |

### Part 2: Quick start

After completing the setup, you can refer to the user guide in `./Code/Example/example.ipynb` to quickly get started and use the PsyPFN checkpoints for your own decision-making prediction tasks.

### Part 3: Evaluation

For all evaluation tasks, we provide the codes for TabPFN, PsyPFN, PsyPFN-MoE and baseline models (ML-based models and Psychological models) on three datasets (HAB22, Psy2025 and Lu2025). For PsyPFN-Human and PsyPFN-Human-L, please see the ablation study part.

 Also, you can directly download the results files from `supp`, which contain detailed results. For a given task, you can find the result file in the evaluation or the visualization program files.

#### 3.1 Evaluation of PsyPFN and its variants

This section provides instructions for evaluation of **TabPFN, PsyPFN and PsyPFN-MoE**.

**Important model params for Psy2025 and Lu2025:**

```Python
is_tabpfn = False	# If True, then the model is original TabPFN; else the model is PsyPFN or PsyPFN-MoE
is_moe = True		# If False, then the model is PsyPFN; else the model is PsyPFN-MoE 
```

When you set these params, make sure the checkpoint path is correct.

##### 3.1.1 HAB22 evaluation

```bash
# evaluate PsyPFN and PsyPFN-MoE
cd ./Code/Analysis/ours_evaluation
python PsyPFN_eval.py
python PsyPFN-MoE_eval.py

# evaluate TabPFN
cd ../baseline_evaluation
python tabpfn_eval.py
```

##### 3.1.2 Psy2025 evaluation

```bash
# change params, then you can separately evaluate all three models
cd ./Code/Analysis/Psy2025_evaluation/analysis
python test_psypfn_for_psy2025.py
```

##### 3.1.3 Lu2025 evaluation

```bash
# change params, then you can separately evaluate all three models
cd ./Code/Analysis/Lu2025_evaluation
python test_psypfn_for_lu2025.py
```

You can change the param `is_fewshot` to change the experiment setting, if you set it to True, then the context length will be reduced to 10%.

#### 3.2 Evaluation of ML-based models and Psychological models

This section provides instructions for evaluation of **baseline models**. For ML-based models, you can change the param `model_name` to XGBoost, CatBoost, and LightGBM.

##### 3.2.1 HAB22 evaluation

```bash
# For ML-based models
cd ./Code/Analysis/baseline_evaluation
python ML_models_eval.py

# For Psychological models
python individial_models_eval.py
```

##### 3.2.2 Psy2025 evaluation

```bash
# For ML-based models
cd ./Code/Analysis/Psy2025_evaluation/analysis/other_tests
python test_ML_for_psy2025.py

# For Psychological models
python test_psychological_for_psy2025.py
```

##### 3.2.3 Lu2025 evaluation

```bash
# For ML-based models
cd ./Code/Analysis/Lu2025_evaluation/lu2025_other_tests
python test_ML_for_lu2025.py

# For Psychological models
python test_psychological_for_lu2025.py
```

You can change the param `is_fewshot` to change the experiment setting, if you set it to True, then the context length will be reduced to 10%.

<details>
  <summary><h3>Part 4 (Optional): Reproducing more results </h3></summary>

If you want to further reproduce more of the results that our paper presents, for example, NCE curve fitting/MoE visualization, please refer to this part.

#### 4.1 Ablation study: PsyPFN-Human and PsyPFN-Human-L

We evaluate PsyPFN-Human and PsyPFN-Human-L on the Pachur17 subset of HAB22.

For the corresponding results of TabPFN/PsyPFN/PsyPFN-MoE, you can extract the Pachur17 part from the result files produced in HAB22 evaluation.

```bash
# Evaluation on the Pachur17 subset
cd ./Code/Analysis/ours_evaluation
python PsyPFN-Human_eval.py
python PsyPFN-Human-L_eval.py
```

#### 4.2 NCE curve visualization

Due to the dataset structure constraint, we visualize NCE curves on Lu2025. The visualization process contains following steps:

1. **Get the prediction probabilities of the given model** (TabPFN/PsyPFN):

   ```bash
   cd Code/Analysis/Lu2025_evaluation/lu2025_plot_utility
   python get_probA_psypfn.py
   ```
2. **Plot NCE cruves**:

   If you want to visualize the curves of TabPFN, use ` fit_u_curve_tabpfn.py`, else, use `fit_u_curve_psypfn.py`. First, set the param `from_pretrained` to True, run it to process the output file; then, set it to False, re-run it to draw the curves.

   ```bash
   # Use PsyPFN as an example
   # First, let from_pretrained = True
   python fit_u_curve_psypfn.py

   # When it finishes, set from_pretrained = False
   python fit_u_curve_psypfn.py
   ```

#### 4.3 MoE visualization

We visualize the MoE distributions on HAB22. It contains following steps:

1. **Re-run PsyPFN-MoE evaluation on HAB22, with the param `analyze_moe_id` set to True**:
   ```bash
   cd ./Code/Analysis/ours_evaluation
   python PsyPFN-MoE_eval.py
   ```
2. **Process the output file**:
   ```bash
   cd ../result_analysis
   python moe_id_analysis_all_layer.py
   ```
3. **Visualize it using T-SNE**:
   ```bash
   cd ../drawing_figs/
   python 7_moe_analysis_all_layer_all_topk.py
   ```

#### 4.4 Comparison with BeastGB

If you want to run BeastGB experiments, please copy  `./Code/Analysis/Lu2025_evaluation/lu2025_utils/study2_binary_data_add_feats_beast.csv ` for Lu2025 and `./Code/Analysis/Psy2025_evaluation/dataset/formal_Psy2025/all_dataset/dataset_add_feats_beast.csv ` for Psy2025 from `supp`.

We train and evaluate ML-based models with BEAST features on all 3 datasets:

```bash
# For HAB22
cd ./Code/Analysis/beastgb_evaluation
python ML_models_eval.py

# For Psy2025
cd ../Psy2025_evaluation/analysis/other_tests
python test_ML_for_psy2025_beastgb.py

# For Lu2025 (for fewshot and full training settings)
cd ../../../Lu2025_evaluation/lu2025_other_tests
python_test_ML_for_lu2025_beastgb.py
```

#### 4.5 Hybrid model

On Lu2025, we implement and evaluate two types of hybrid model: confidence-based and NN-based. Then, we calculate the theoretically optimal hybrid model's performance. The evaluation metric is MSE.

##### 4.5.1 Confidence-based hybrid

```bash
cd ./Code/Analysis/hybrid_evaluation
python hybrid_lu2025_eval.py
```

##### 4.5.2 NN-based hybrid

```bash
cd ./Code/Analysis/hybrid_evaluation
python NN_hybrid_lu2025_eval.py
```

##### 4.5.3 Optimal hybrid model

The optimal model is only based on the evaluation results of TabPFN and PsyPFN, so the corresponding MSE scores can be calculated directly:

```bash
cd Code/Analysis/drawing_figs
python 12_hybrid_plot_optimum.py
```

</details>

## Citation

Please cite our work as:
```tex
@misc{gu2026predictingindividualdecisionmakingincontext,
      title={Predicting Individual Decision-Making Via In-Context Learning}, 
      author={Ruxi Gu and Yi-Long Lu and Hang Zhang and Yizhou Wang and Zilei Wang and Wei Wang},
      year={2026},
      eprint={2612.44201},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.44201}, 
}
```

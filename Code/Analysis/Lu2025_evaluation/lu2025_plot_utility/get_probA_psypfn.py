import os


import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error
from tqdm import tqdm
import sys

from tabpfn import TabPFNClassifier

sys.path.append('../utils')
from utils.get_PF_Features import get_PF_Features

path = '../../../../Code/PsyPFN'
state_dict_path = '../../../../Code/PsyPFN/PFN_checkpoints/advanced/PsyPFN.pt'


state_dict_path = '../../../../Code/PsyPFN/PFN_checkpoints/advanced/PsyPFN-MoE.pt'


subsample_rates = np.round(np.arange(0.1, 1.0, 0.1), 2)
is_fewshot = False
is_init = False
is_moe = True
is_save_csv = True

save_path = './tabpfn_results/baseline_3.3_PosAndNeg2'
if is_fewshot:
    save_path += '_fewshot.csv'
else:
    save_path += '.csv'

if is_moe and is_init:
    raise NotImplementedError('is_moe and is_init are mutually exclusive')

data_path = '../lu2025_utils/study2_binary_data_add_feats.csv'

all_df = pd.read_csv(data_path)
all_subjs = all_df['subj_id'].unique()

use_advanced_feats = True

HAB22_features = [
    'pBbet_Unbiased1', 'pBbet_Uniform', 'pBbet_Sign1', 'diffMins',
    'diffEV', 'Ha', 'La', 'Hb', 'Lb', 'BEASTpred', 'pHa', 'pHb', 'diffSignEV',
    'diffUV', 'SignMax', 'RatioMin', 'Dom', 'diffSDs', 'diffMaxs'
]

advanced_feats = HAB22_features
advanced_feats = [x for x in advanced_feats if x not in ['BEASTpred']]

results = {}
all_summary = []

for subsample_rate in subsample_rates:
    all_subj_preds = pd.DataFrame()
    for subj in tqdm(all_subjs):

        df = all_df[all_df['subj_id'] == subj]

        data_length = len(df)

        if is_fewshot:
            train_length = int(data_length * subsample_rate / 10)
        else:
            train_length = int(data_length * subsample_rate)
        # print(train_length)

        # 随机打乱索引
        shuffled_df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        # 取前 train_length 个作为训练集，其余作为测试集
        subj_train = shuffled_df.iloc[:train_length].copy()
        subj_test = shuffled_df.iloc[train_length:].copy()

        X = subj_train[advanced_feats].values
        y = subj_train['choice'].values


        test_X = shuffled_df[advanced_feats].values
        test_y = shuffled_df['choice'].values


        model = TabPFNClassifier(device='cuda' if torch.cuda.is_available() else 'cpu')

        model.fit(X, y)

        if is_moe:
            import peft
            from peft import get_peft_model, LoraConfig
            from moe_utils.moe_lora import MoELoRA, init_lora_A, init_lora_B, init_gate, init_lora_A_param, \
                init_lora_B_param
            lora_config = LoraConfig(
                    r=4,
                    lora_alpha=16,
                    target_modules=['linear1', 'linear2'],
                    lora_dropout=0.05,
                    bias="none",
                    # task_type="REGRESSION"
            )

            model.model_ = get_peft_model(model.model_, lora_config)

            number_experts = 4
            top_k = 2
            descent_strategy = 'moe-riemannian'
            for name, module in model.model_.named_modules():
                if isinstance(module, peft.tuners.lora.LoraLayer):
                    module.__class__ = MoELoRA
                    module.set_moe(number_experts=number_experts, top_k=top_k)
                    module.descent_strategy = descent_strategy
                    for i in range(number_experts):
                        init_lora_A(module.lora_A[i])
                        init_lora_B(module.lora_B[i])
                        init_gate(module.gate)
            if not is_init:
                state_dict = torch.load(state_dict_path, map_location="cpu", weights_only=False)["state_dict"]
                model.model_.load_state_dict(state_dict)

        else:
            if not is_init:
                state_dict = torch.load(state_dict_path, map_location="cpu", weights_only=False)["state_dict"]
                model.model_.load_state_dict(state_dict)

        condition =  np.concatenate((test_X[..., 5:9], test_X[..., 9:11]), axis=1)


        try:
            subj_preds = model.predict_proba(test_X)[:, 1]
        except:
            subj_preds = model.predict_proba(test_X)

        mse = mean_squared_error(test_y, subj_preds)

        eps = 1e-6
        subj_preds = np.clip(subj_preds, eps, 1 - eps)
        if len(subj_preds.shape) != 1:
            subj_preds = subj_preds.flatten()

        nll = -np.mean(test_y * np.log(subj_preds) + (1 - test_y) * np.log(1 - subj_preds))

        condition_str_list = [",".join(map(str, row)) for row in condition]
        preds_str_list = [str(x) for x in subj_preds]
        true_str_list = [str(x) for x in test_y]

        if subj not in results:
            results[subj] = {}
        results[subj][round(subsample_rate, 2)] = {
            'MSE': mse,
            'NLL': nll,
            'preds': preds_str_list,
            'true': true_str_list,
            'condition': condition_str_list,
        }

    rows = []
    for subj in all_subjs:
        metrics = results[subj][round(subsample_rate, 2)]
        rows.append({
            'subj': subj,
            'subsample_rate': round(subsample_rate, 2),
            'MSE': metrics['MSE'],
            'NLL': metrics['NLL'],
            'preds': metrics['preds'],
            'true': metrics['true'],
            'condition': metrics['condition'],
        })

    df_records = pd.DataFrame(rows)

    if is_save_csv:
        if not os.path.exists(save_path):
            df_records.to_csv(save_path, index=False, mode='w', header=True)
        else:
            df_records.to_csv(save_path, index=False, mode='a', header=False)
    else:
        mean_mse = df_records["MSE"].mean()
        mean_nll = df_records["NLL"].mean()
        print(f"subsample_rate={round(subsample_rate, 2)} | "
              f"Mean MSE={mean_mse:.6f}, Mean NLL={mean_nll:.6f}")

        all_summary.append({
            "subsample_rate": round(subsample_rate, 2),
            "Mean_MSE": mean_mse,
            "Mean_NLL": mean_nll,
        })

if not is_save_csv and len(all_summary) > 0:
    df_summary = pd.DataFrame(all_summary)
    print("\n=== Summary over all subsample_rates ===")
    print(df_summary.to_string(index=False))
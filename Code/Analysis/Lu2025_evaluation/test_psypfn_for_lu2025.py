import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split, KFold
from tqdm import tqdm
import sys

from tabpfn import TabPFNClassifier

sys.path.append('./utils')
path = '../../../Code/PsyPFN'

state_dict_path = '../../../Code/PsyPFN/PFN_checkpoints/advanced/PsyPFN.pt'


moe_state_dict_path = '../../../Code/PsyPFN/PFN_checkpoints/advanced/PsyPFN-MoE.pt'



subsample_rates = np.round(np.arange(0.1, 1.1, 0.1), 2)
is_fewshot = False
is_moe = False
is_tabpfn = True
is_save_csv = True

save_path = './lu2025_results/results_2.1.csv'
if is_fewshot:
    save_path = './lu2025_results/results_2.1_fewshot.csv'

data_path = './lu2025_utils/study2_binary_data_add_feats.csv'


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

kf = KFold(n_splits=10, shuffle=True, random_state=42)

for subsample_rate in subsample_rates:
    all_subj_preds = pd.DataFrame()

    for subj in tqdm(all_subjs):
        df = all_df[all_df['subj_id'] == subj]
        data_length = len(df)

        fold_mse_list = []
        fold_nll_list = []

        # === 10 折交叉验证 ===
        for fold_idx, (train_idx, test_idx) in enumerate(kf.split(df), 1):
            subj_train_full = df.iloc[train_idx].reset_index(drop=True)
            subj_test = df.iloc[test_idx].reset_index(drop=True)

            # fewshot 控制采样比例
            if is_fewshot:
                subsample_ratio = subsample_rate / 10
            else:
                subsample_ratio = subsample_rate

            train_length = int(len(subj_train_full) * subsample_ratio)
            subj_train = subj_train_full.sample(
                n=train_length, random_state=42 + fold_idx
            ).reset_index(drop=True)

            # === 提取特征和标签 ===
            X = subj_train[advanced_feats].values
            y = subj_train['choice'].values
            test_X = subj_test[advanced_feats].values
            test_y = subj_test['choice'].values

            # === 初始化 TabPFN 模型 ===
            model = TabPFNClassifier(device='cuda' if torch.cuda.is_available() else 'cpu')
            model.fit(X, y)

            # === MoE 模型 ===
            if is_moe:
                import peft
                from peft import get_peft_model, LoraConfig
                from moe_utils.moe_lora import MoELoRA, init_lora_A, init_lora_B, init_gate

                lora_config = LoraConfig(
                    r=4,
                    lora_alpha=16,
                    target_modules=['linear1', 'linear2'],
                    lora_dropout=0.05,
                    bias="none",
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

                # === 加载 MoE 权重 ===
                state_dict = torch.load(moe_state_dict_path, map_location="cpu", weights_only=False)["state_dict"]
                model.model_.load_state_dict(state_dict)

            else:
                # === 普通模型权重 ===
                if not is_tabpfn:
                    state_dict = torch.load(state_dict_path, map_location="cpu", weights_only=False)["state_dict"]
                    model.model_.load_state_dict(state_dict)

            # === 预测 ===
            try:
                subj_preds = model.predict_proba(test_X)[:, 1]
            except Exception:
                subj_preds = model.predict_proba(test_X)

            mse = mean_squared_error(test_y, subj_preds)

            eps = 1e-6
            subj_preds = np.clip(subj_preds, eps, 1 - eps)
            if len(subj_preds.shape) != 1:
                subj_preds = subj_preds.flatten()

            nll = -np.mean(test_y * np.log(subj_preds) + (1 - test_y) * np.log(1 - subj_preds))

            fold_mse_list.append(mse)
            fold_nll_list.append(nll)

        # === 每个 subj 的 10 折平均结果 ===
        mean_mse = np.mean(fold_mse_list)
        mean_nll = np.mean(fold_nll_list)

        if subj not in results:
            results[subj] = {}
        results[subj][round(subsample_rate, 2)] = {
            'MSE': mean_mse,
            'NLL': mean_nll,
        }

    # === 每个 subsample_rate 汇总 ===
    rows = []
    for subj in all_subjs:
        if subj not in results:
            continue
        metrics = results[subj][round(subsample_rate, 2)]
        rows.append({
            'subj': subj,
            'subsample_rate': round(subsample_rate, 2),
            'MSE': metrics['MSE'],
            'NLL': metrics['NLL'],
        })

    df_records = pd.DataFrame(rows)
    mean_mse = df_records["MSE"].mean()
    mean_nll = df_records["NLL"].mean()

    print(f"subsample_rate={round(subsample_rate, 2)} | "
          f"Mean MSE={mean_mse:.6f}, Mean NLL={mean_nll:.6f}")

    # === 保存或打印结果 ===
    if is_save_csv:
        if not os.path.exists(save_path):
            df_records.to_csv(save_path, index=False, mode='w', header=True)
        else:
            df_records.to_csv(save_path, index=False, mode='a', header=False)
    else:
        all_summary.append({
            "subsample_rate": round(subsample_rate, 2),
            "Mean_MSE": mean_mse,
            "Mean_NLL": mean_nll,
        })

# === 汇总打印 ===
if not is_save_csv and len(all_summary) > 0:
    df_summary = pd.DataFrame(all_summary)
    print("\n=== Summary over all subsample_rates ===")
    print(df_summary.to_string(index=False))
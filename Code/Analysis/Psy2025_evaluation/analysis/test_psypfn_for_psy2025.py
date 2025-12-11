import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error
from tqdm import tqdm

from tabpfn import TabPFNClassifier
from sklearn.model_selection import train_test_split, KFold

path = '../../../../Code/PsyPFN'

state_dict_path = '../../../../Code/PsyPFN/PFN_checkpoints/advanced/PsyPFN.pt'

moe_state_dict_path = '../../../../Code/PsyPFN/PFN_checkpoints/advanced/PsyPFN-MoE.pt'

is_moe = True
is_tabpfn = True

is_use_kfold = True
is_save_csv = True

subsample_rates = np.round(np.arange(0.1, 1.1, 0.1), 2)
if not is_use_kfold:
    save_path = './results/human_study_3.3.csv'
else:
    save_path = './results/human_study_3.3_kfold.csv'



data_path = '../dataset/formal_Psy2025/all_dataset/dataset_add_feats.csv'

all_df = pd.read_csv(data_path)
all_df['choice'] = all_df['Choice'].map({'A': 0, 'B': 1})

all_subjs = all_df['Subj'].unique()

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
# all_subjs = {1, 2, 6, 7, 9}
if is_use_kfold:
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    for subsample_rate in subsample_rates:
        all_subj_preds = pd.DataFrame()
        for subj in tqdm(all_subjs):
            df = all_df[all_df['subj_id'] == subj]
            data_length = len(df)
            if data_length < 20:
                continue

            fold_mse_list = []
            fold_nll_list = []

            # 10折交叉验证
            for fold_idx, (train_idx, test_idx) in enumerate(kf.split(df), 1):
                subj_train_full = df.iloc[train_idx].reset_index(drop=True)
                subj_test = df.iloc[test_idx].reset_index(drop=True)

                # subsample 训练集
                train_length = int(len(subj_train_full) * subsample_rate)
                subj_train = subj_train_full.sample(n=train_length,
                                                    random_state=42 + fold_idx).reset_index(drop=True)

                # 提取特征
                X = subj_train[advanced_feats].values
                y = subj_train['choice'].values
                test_X = subj_test[advanced_feats].values
                test_y = subj_test['choice'].values

                # 初始化模型
                model = TabPFNClassifier(device='cuda' if torch.cuda.is_available() else 'cpu')
                model.fit(X, y)

                # === MoE ===
                if is_moe:
                    import peft
                    from peft import get_peft_model, LoraConfig
                    from moe_utils.moe_lora import (
                        MoELoRA, init_lora_A, init_lora_B, init_gate
                    )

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

                    state_dict = torch.load(moe_state_dict_path, map_location="cpu", weights_only=False)["state_dict"]
                    model.model_.load_state_dict(state_dict)

                else:
                    if not is_tabpfn:
                        state_dict = torch.load(state_dict_path, map_location="cpu", weights_only=False)["state_dict"]
                        model.model_.load_state_dict(state_dict)

                # === 预测 ===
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

                fold_mse_list.append(mse)
                fold_nll_list.append(nll)

            # === 平均10折结果 ===
            mean_mse = np.mean(fold_mse_list)
            mean_nll = np.mean(fold_nll_list)

            if subj not in results:
                results[subj] = {}
            results[subj][round(subsample_rate, 2)] = {
                'MSE': mean_mse,
                'NLL': mean_nll,
            }

        # === 保存或打印结果 ===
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

    if not is_save_csv and len(all_summary) > 0:
        df_summary = pd.DataFrame(all_summary)
        print("\n=== Summary over all subsample_rates ===")
        print(df_summary.to_string(index=False))

else:
    for subsample_rate in subsample_rates:
        all_subj_preds = pd.DataFrame()
        for subj in tqdm(all_subjs):
            df = all_df[all_df['subj_id'] == subj]

            data_length = len(df)
            if data_length < 20:
                continue

            # 固定 10% 为测试集
            subj_train_full, subj_test = train_test_split(
                df, test_size=0.1, random_state=42, shuffle=True
            )

            # 对剩余 90% 的训练集进行 subsample
            train_length = int(len(subj_train_full) * subsample_rate)
            subj_train = subj_train_full.sample(
                n=train_length, random_state=42
            ).reset_index(drop=True)

            # 提取训练与测试特征
            X = subj_train[advanced_feats].values
            y = subj_train['choice'].values

            test_X = subj_test[advanced_feats].values
            test_y = subj_test['choice'].values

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

                state_dict = torch.load(moe_state_dict_path, map_location="cpu", weights_only=False)["state_dict"]
                model.model_.load_state_dict(state_dict)

            else:
                if not is_tabpfn:
                    state_dict = torch.load(state_dict_path, map_location="cpu", weights_only=False)["state_dict"]
                    model.model_.load_state_dict(state_dict)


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


            if subj not in results:
                results[subj] = {}
            results[subj][round(subsample_rate, 2)] = {
                'MSE': mse,
                'NLL': nll,
            }

        rows = []
        for subj in all_subjs:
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

    if not is_save_csv and len(all_summary) > 0:
        df_summary = pd.DataFrame(all_summary)
        print("\n=== Summary over all subsample_rates ===")
        print(df_summary.to_string(index=False))

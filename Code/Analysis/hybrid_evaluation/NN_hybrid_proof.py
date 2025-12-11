import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split, KFold
from tqdm import tqdm

from tabpfn import TabPFNClassifier

from gating_network import *

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


use_gamble_info = True
if use_gamble_info:
    gate_net, _, _ = get_model_and_optimizer(input_dim=22)
path = '../../../Code/PsyPFN/'
gate_net.load('../../../Code/PsyPFN/hybrid/checkpoints/gatenet/gamblehybrid_mixed_12000.pth')
gate_net.to(device)
state_dict_path = '../../../Code/PsyPFN/PFN_checkpoints/advanced/PsyPFN.pt'


subsample_rates = np.round(np.arange(0.1, 1.1, 0.1), 2)
is_fewshot = False
is_save_csv = True



save_path = '../Lu2025_evaluation/results_hybrid/proof_NN_Lu2025.csv'
if is_fewshot:
    save_path = '../Lu2025_evaluation/results_hybrid/proof_NN_Lu2025_fewshot.csv'

data_path = '../Lu2025_evaluation/lu2025_utils/study2_binary_data_add_feats.csv'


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

def entropy(p):
    """p: [N,2] probability distribution"""
    return -np.sum(p * np.log(p + 1e-12), axis=1)   # shape [N]

kf = KFold(n_splits=10, shuffle=True, random_state=42)

for subsample_rate in subsample_rates:
    all_subj_preds = pd.DataFrame()

    for subj in tqdm(all_subjs):
        df = all_df[all_df['subj_id'] == subj]
        data_length = len(df)

        fold_mse_list = []
        fold_nll_list = []
        fold_cov_list = []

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
            TabPFN = TabPFNClassifier(device='cuda' if torch.cuda.is_available() else 'cpu')
            TabPFN.fit(X, y)

            PsyPFN = TabPFNClassifier(device='cuda' if torch.cuda.is_available() else 'cpu')
            PsyPFN.fit(X, y)

            state_dict = torch.load(state_dict_path, map_location="cpu", weights_only=False)["state_dict"]
            PsyPFN.model_.load_state_dict(state_dict)

            # === 预测 ===
            TabPFN_dist = TabPFN.predict_proba(test_X)
            if TabPFN_dist.shape[1] == 2:
                TabPFN_dist = TabPFN.predict_proba(test_X)
                PsyPFN_dist = PsyPFN.predict_proba(test_X)
                TabPFN_preds = TabPFN_dist[:, 1]
                PsyPFN_preds = PsyPFN_dist[:, 1]
            else:
                TabPFN_preds = TabPFN.predict_proba(test_X).flatten()
                PsyPFN_preds = PsyPFN.predict_proba(test_X).flatten()
                TabPFN_dist = np.vstack([1 - TabPFN_preds, TabPFN_preds]).T
                PsyPFN_dist = np.vstack([1 - PsyPFN_preds, PsyPFN_preds]).T

            if use_gamble_info:
                TabPFN_dist = torch.tensor(TabPFN_dist).to(device)
                PsyPFN_dist = torch.tensor(PsyPFN_dist).to(device)
                test_X = torch.tensor(test_X, dtype=TabPFN_dist.dtype).to(device)

                gate_input = torch.cat([TabPFN_dist, PsyPFN_dist, test_X], dim=1)
                gate_weights = gate_net(gate_input)
                hybrid_preds = gate_weights[:, 0:1] * TabPFN_dist + gate_weights[:, 1:2] * PsyPFN_dist

            tabpfn_mse = mean_squared_error(test_y, TabPFN_preds)
            psypfn_mse = mean_squared_error(test_y, PsyPFN_preds)
            hybrid_mse = mean_squared_error(test_y, hybrid_preds[:, 1].detach().cpu().numpy())

            def compute_nll(subj_preds, test_y):
                eps = 1e-6
                subj_preds = np.clip(subj_preds, eps, 1 - eps)
                if len(subj_preds.shape) != 1:
                    subj_preds = subj_preds.flatten()
                nll = -np.mean(test_y * np.log(subj_preds) + (1 - test_y) * np.log(1 - subj_preds))
                return nll

            tabpfn_nll = compute_nll(TabPFN_preds, test_y)
            psypfn_nll = compute_nll(PsyPFN_preds, test_y)
            hybrid_nll = compute_nll(hybrid_preds[:, 1].detach().cpu().numpy(), test_y)

            errors_t = TabPFN_preds - test_y
            errors_p = PsyPFN_preds - test_y
            cov_tp = np.cov(errors_t, errors_p, bias=True)[0, 1]  # bias=True 用于人口协方差
            fold_cov_list.append(cov_tp)

            fold_mse_list.append([tabpfn_mse, psypfn_mse, hybrid_mse])
            fold_nll_list.append([tabpfn_nll, psypfn_nll, hybrid_nll])

        # === 每个 subj 的 10 折平均结果 ===
        mean_mse = np.mean(fold_mse_list, axis=0)
        mean_nll = np.mean(fold_nll_list, axis=0)
        mean_cov = np.mean(fold_cov_list)

        if subj not in results:
            results[subj] = {}
        results[subj][round(subsample_rate, 2)] = {
            'MSE': mean_mse,
            'NLL': mean_nll,
            'Cov': mean_cov,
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
            'Cov': metrics['Cov'],
        })

    df_records = pd.DataFrame(rows)
    mean_mse = df_records["MSE"].mean()
    mean_nll = df_records["NLL"].mean()
    mean_cov = df_records["Cov"].mean()

    print(
        f"subsample_rate={round(subsample_rate, 2)} | "
        f"Mean MSE=({mean_mse[0]:.4f}, {mean_mse[1]:.4f}, {mean_mse[2]:.4f}), "
        f"Mean NLL=({mean_nll[0]:.4f}, {mean_nll[1]:.4f}, {mean_nll[2]:.4f}), "
        f"Mean Cov=({mean_cov:.4f})"
    )

    all_summary.append({
        "subsample_rate": round(subsample_rate, 2),
        "Mean_MSE": mean_mse,
        "Mean_NLL": mean_nll,
    })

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
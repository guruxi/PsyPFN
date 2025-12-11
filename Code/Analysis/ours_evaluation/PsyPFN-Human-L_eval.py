import os
import re
import warnings
from collections import defaultdict

from tqdm import tqdm

from tabpfn import TabPFNClassifier

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error
import pyreadr

# 设置随机种子
np.random.seed(2023)
torch.manual_seed(2023)


"""
CSV TabPFN：
key: subj
        --> cvid
                --> subsampling rate
                        --> MSE and NLL

CSV Individial Model:
key: subj
        --> cvid
                -->: Model Type(CPT, CPT-Prelec ...)
                        --> MSE and NLL
"""

save_path = '../all_results/baseline_3_1_tabpfn_hab22_larger_nobeast.csv'


subsample_rates = np.round(np.arange(0.1, 1.1, 0.1), 2)

# 加载 .RData 文件
dataset_path = '../../../Dataset/HAB22_indiv/Individuals R1 data.RData'
result = pyreadr.read_r(dataset_path)
mmm = result['mmm']

# 获取所有受试者 ID
allsubjs = mmm['subj_id'].unique()

test_context = 'Pachur17'
allsubjs = [s for s in allsubjs if s.startswith(test_context)]

nsubjs = len(allsubjs)

HAB22_features = [
    'pBbet_Unbiased1', 'pBbet_Uniform', 'pBbet_Sign1', 'diffMins',
    'diffEV', 'Ha', 'La', 'Hb', 'Lb', 'BEASTpred', 'pHa', 'pHb', 'diffSignEV',
    'diffUV', 'SignMax', 'RatioMin', 'Dom', 'diffSDs', 'diffMaxs'
]

features = HAB22_features
features = [x for x in features if x not in ['BEASTpred']]

mses_all = []


for col in ['SignMax', 'Dom']:
    if mmm[col].dtype.name == 'category':
        mmm[col] = mmm[col].cat.codes
    elif not np.issubdtype(mmm[col].dtype, np.number):
        mmm[col] = pd.factorize(mmm[col])[0]

all_subj_preds = pd.DataFrame()



results = {}


for cvid in range(1, 11):
    probs_train_set = mmm[mmm['crossValidation_id'] != cvid]
    probs_test_set = mmm[mmm['crossValidation_id'] == cvid]

    for subsample_rate in subsample_rates:
        all_subj_preds = pd.DataFrame()
        for subj in tqdm(allsubjs):
            subj_train = probs_train_set[probs_train_set['subj_id'] == subj]
            subj_test = probs_test_set[probs_test_set['subj_id'] == subj]

            # TabPFN 不接受太大数据（默认限制1000行）
            X = subj_train[features].values
            y = subj_train['choice'].values

            n_samples = X.shape[0]
            idx = np.random.choice(n_samples, size=int(subsample_rate * n_samples), replace=False)
            X = X[idx]
            y = y[idx]


            model = TabPFNClassifier(device='cuda' if torch.cuda.is_available() else 'cpu')
            state_dict_path = '../../PsyPFN/PFN_checkpoints/ablation_hab22_lu2025_psy2025/PsyPFN-Human-L.pt'
            model.fit(X, y)
            state_dict = torch.load(state_dict_path, map_location="cpu", weights_only=False)["state_dict"]
            model.model_.load_state_dict(state_dict)


            try:
                subj_preds = model.predict_proba(subj_test[features].values)[:, 1]
            except:
                subj_preds = model.predict_proba(subj_test[features].values)

            subj_test = subj_test.copy()

            mse = mean_squared_error(subj_test['choice'], subj_preds)

            eps = 1e-6
            subj_preds = np.clip(subj_preds, eps, 1 - eps)
            if len(subj_preds.shape) != 1:
                subj_preds = subj_preds.flatten()

            nll = -np.mean(subj_test['choice'] * np.log(subj_preds) + (1 - subj_test['choice']) * np.log(1 - subj_preds))


            if subj not in results:
                results[subj] = {}
            if cvid not in results[subj]:
                results[subj][cvid] = {}
            results[subj][cvid][round(subsample_rate * 0.9, 2)] = {
                'MSE': mse,
                'NLL': nll
            }
            if np.isnan(nll) or np.isinf(nll):
                print("===== NLL 出现 NaN =====")
                print(f"subj: {subj}, cvid: {cvid}, subsample_rate: {subsample_rate}")
                print("y_true:", subj_test['choice'])
                print("subj_preds:", subj_preds)
                print("可能的原因：NaN 或极端预测值")
                raise ValueError("NLL 为 NaN，程序停止")

        rows = []
        for subj in allsubjs:
            metrics = results[subj][cvid][round(subsample_rate * 0.9, 2)]
            rows.append({
                'subj': subj,
                'cvid': cvid,
                'subsample_rate': round(subsample_rate * 0.9, 2),
                'MSE': metrics['MSE'],
                'NLL': metrics['NLL']
            })

        df_records = pd.DataFrame(rows)

        if not os.path.exists(save_path):
            df_records.to_csv(save_path, index=False, mode='w')
        else:
            df_records.to_csv(save_path, index=False, mode='a', header=False)


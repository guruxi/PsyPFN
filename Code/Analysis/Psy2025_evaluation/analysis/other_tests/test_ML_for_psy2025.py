import inspect
import os
import re
import warnings

from sklearn.model_selection import KFold
from tqdm import tqdm
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error, log_loss
import pyreadr


def load_data():
    data_path = '../../dataset/formal_Psy2025/all_dataset/dataset_add_feats.csv'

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

    return all_df, all_subjs, use_advanced_feats, advanced_feats

all_df, all_subjs, use_advanced_feats, advanced_feats = load_data()

# 设置随机种子
np.random.seed(2023)
torch.manual_seed(2023)

use_ratio = True
model_name = 'catboost'

save_path = '../results/human_study_2.3_ML_' + model_name + '_new.csv'
print(save_path)

all_subj_preds = pd.DataFrame()

subsample_rates = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

kf = KFold(n_splits=10, shuffle=True, random_state=42)
for subsample_rate in subsample_rates:
    all_subj_preds = pd.DataFrame()
    rows = []
    for subj in tqdm(all_subjs):
        df = all_df[all_df['subj_id'] == subj]
        data_length = len(df)
        if data_length < 20:
            continue

        fold_mse_list = []
        fold_nll_list = []

        for fold_idx, (train_idx, test_idx) in enumerate(kf.split(df), 1):
            subj_train_full = df.iloc[train_idx].reset_index(drop=True)
            subj_test = df.iloc[test_idx].reset_index(drop=True)
            eps = 1e-15

            train_length = int(len(subj_train_full) * subsample_rate)
            subj_train = subj_train_full.sample(n=train_length,
                                                random_state=42 + fold_idx).reset_index(drop=True)

            # 提取特征
            X = subj_train[advanced_feats].values
            y = subj_train['choice'].values
            test_X = subj_test[advanced_feats].values
            test_y = subj_test['choice'].values

            if len(np.unique(y)) < 2:
                # 单类训练集，直接构造“永远预测该类”的概率
                constant_class = int(y[0])  # 唯一的类别
                if constant_class == 1:
                    proba = np.ones(len(test_y)) * (1 - eps)  # 永远预测1
                else:
                    proba = np.zeros(len(test_y)) + eps  # 永远预测0

                mse = mean_squared_error(test_y, proba)
                nll = log_loss(test_y, proba, labels=[0, 1])
            else:
                # 正常训练
                if model_name == "xgboost":
                    model = XGBClassifier(n_estimators=1000,
                                          use_label_encoder=False, eval_metric="logloss")
                elif model_name == "lightgbm":
                    model = LGBMClassifier(n_estimators=1000, verbose=-1)
                elif model_name == "catboost":
                    model = CatBoostClassifier(verbose=0)

                # 训练
                model.fit(X, y)

                # 预测概率（取正类的概率，假设是二分类任务）
                proba = model.predict_proba(test_X)[:, 1]
                # 计算指标
                mse = mean_squared_error(test_y, proba)
                nll = log_loss(test_y, proba, labels=[0, 1])

            fold_mse_list.append(mse)
            fold_nll_list.append(nll)

        mean_mse = np.mean(fold_mse_list)
        mean_nll = np.mean(fold_nll_list)

        # 保存结果
        rows.append({
            'subj': subj,
            'subsample_rate': subsample_rate,
            'model_name': model_name,
            'MSE': mean_mse,
            'NLL': mean_nll
        })

    df_records = pd.DataFrame(rows)

    if not os.path.exists(save_path):
        df_records.to_csv(save_path, index=False, mode='w')
    else:
        df_records.to_csv(save_path, index=False, mode='a', header=False)

exit(0)
for cvid in range(1, 11):
    probs_train_set = mmm[mmm['crossValidation_id'] != cvid]
    probs_test_set = mmm[mmm['crossValidation_id'] == cvid]
    rows = []

    all_subj_preds = pd.DataFrame()
    for subj in tqdm(allsubjs, desc=f"Fitting {model_name}"):
        results_list = []
        subj_train = probs_train_set[probs_train_set['subj_id'] == subj]
        subj_test = probs_test_set[probs_test_set['subj_id'] == subj]
        X = subj_train[features]
        test_X = subj_test[features].values
        y = subj_train['choice']
        test_y = subj_test['choice'].values
        if ratio != 1:
            X = X.sample(frac=ratio, random_state=42).values
            y = y.sample(frac=ratio, random_state=42).values
        else:
            X = X.values
            y = y.values

        eps = 1e-15

        if len(np.unique(y)) < 2:
            # 单类训练集，直接构造“永远预测该类”的概率
            constant_class = int(y[0])  # 唯一的类别
            if constant_class == 1:
                proba = np.ones(len(test_y)) * (1 - eps)  # 永远预测1
            else:
                proba = np.zeros(len(test_y)) + eps  # 永远预测0

            mse = mean_squared_error(test_y, proba)
            nll = log_loss(test_y, proba, labels=[0, 1])
        else:
            # 正常训练
            if model_name == "xgboost":
                model = XGBClassifier(n_estimators=1000,
                                      use_label_encoder=False, eval_metric="logloss")
            elif model_name == "lightgbm":
                model = LGBMClassifier(n_estimators=1000, verbose=-1)
            elif model_name == "catboost":
                model = CatBoostClassifier(verbose=0)

            # 训练
            model.fit(X, y)

            # 预测概率（取正类的概率，假设是二分类任务）
            proba = model.predict_proba(test_X)[:, 1]
            # 计算指标
            mse = mean_squared_error(test_y, proba)
            nll = log_loss(test_y, proba, labels=[0,1])


        # 保存结果
        rows.append({
            'subj': subj,
            'cvid': cvid,
            'model_name': model_name,
            'MSE': mse,
            'NLL': nll
        })

    df_records = pd.DataFrame(rows)

    if not os.path.exists(save_path):
        df_records.to_csv(save_path, index=False, mode='w')
    else:
        df_records.to_csv(save_path, index=False, mode='a', header=False)


import inspect
import os
import re
import warnings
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

# 设置随机种子
np.random.seed(2023)
torch.manual_seed(2023)


ratios = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
for ratio in ratios:
    use_ratio = True
    model_name = 'catboost'
    save_path = '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_' + model_name + '_.csv'
    if ratio != 0:
        save_path = '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_' + model_name + '_' + str(ratio) + '.csv'

    # 加载 .RData 文件
    dataset_path = '../../../Dataset/HAB22_indiv/Individuals R1 data.RData'
    result = pyreadr.read_r(dataset_path)
    mmm = result['mmm']

    # 获取所有受试者 ID
    allsubjs = mmm['subj_id'].unique()
    nsubjs = len(allsubjs)

    features = [
        'pBbet_Unbiased1', 'pBbet_Uniform', 'pBbet_Sign1', 'diffMins',
        'diffEV', 'Ha', 'La', 'Hb', 'Lb', 'pHa', 'pHb', 'diffSignEV',
        'diffUV', 'SignMax', 'RatioMin', 'Dom', 'diffSDs', 'diffMaxs'
    ]

    features = ["Ha", "pHa", "La", "Hb", "pHb", "Lb",
             "diffEV", "diffSDs", "diffMins", "diffMaxs",
             "diffUV", "RatioMin", "SignMax", "pBbet_Unbiased1",
             "pBbet_Uniform", "pBbet_Sign1", "Dom", "diffSignEV",
             "BEASTpred"]

    all_subj_preds = pd.DataFrame()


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


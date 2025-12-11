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

    return all_df, all_subjs, use_advanced_feats, advanced_feats

all_df, all_subjs, use_advanced_feats, advanced_feats = load_data()

from joblib import Parallel, delayed
from scipy.optimize import minimize
import individual_elite_models
from individual_elite_models import *

DecisionModel = individual_elite_models.DecisionModel
model_names = [
    name
    for name, obj in inspect.getmembers(individual_elite_models, inspect.isclass)
    if issubclass(obj, DecisionModel) and obj is not DecisionModel
]
models = {}
for name, obj in list(globals().items()):
    if (isinstance(obj, type) and issubclass(obj, DecisionModel) and obj != DecisionModel):
        models[name] = obj

def objective_function_nll(params, data, model_config):
    total_nll = 0
    prob_choice_func = model_config['prob_choice_func']

    for option_a, option_b, choice_obs in data:
        p_b = prob_choice_func(option_a, option_b, params)

        log_likelihood = choice_obs * np.log(p_b+ 1e-8) + (1 - choice_obs) * np.log(1 - p_b+ 1e-8)
        total_nll -= log_likelihood

    return total_nll


def evaluate_params(params, test_data, model_config):
    prob_choice_func = model_config['prob_choice_func']

    subj_preds = []
    true_choices = []
    for option_a, option_b, choice_obs in test_data:
        p_b = prob_choice_func(option_a, option_b, params)
        subj_preds.append(p_b)
        true_choices.append(choice_obs)

    subj_preds = np.array(subj_preds)
    true_choices = np.array(true_choices)

    eps = 1e-6
    subj_preds = np.clip(subj_preds, eps, 1 - eps)

    if len(subj_preds.shape) != 1:
        subj_preds = subj_preds.flatten()


    mse = mean_squared_error(true_choices, subj_preds)
    nll = -np.mean(true_choices * np.log(subj_preds) + (1 - true_choices) * np.log(1 - subj_preds))

    return {"mse": mse, "nll": nll}


def _prepare_option(row, is_option_a=True):
    """将 DataFrame 的一行转换为模型所需的 option 格式"""
    if is_option_a:
        payoffs = [row['Ha'], row['La']]
        probabilities = [row['pHa'], 1 - row['pHa']]
        benchmarks = [row['Hb'], row['Lb']]
        benchmark_probabilities = [row['pHb'], 1 - row['pHb']]
    else:
        payoffs = [row['Hb'], row['Lb']]
        probabilities = [row['pHb'], 1 - row['pHb']]
        benchmarks = [row['Ha'], row['La']]
        benchmark_probabilities = [row['pHa'], 1 - row['pHa']]

    return {
        "payoffs": payoffs,
        "probabilities": probabilities,
        "benchmarks": benchmarks,
        "benchmark_probabilities": benchmark_probabilities
    }


def fit_model_robust(data, model_config, n_starts=10):
    best_result = None
    min_nll = np.inf

    for i in range(n_starts):
        initial_guess = [np.random.uniform(low, high) for low, high in model_config['bounds']]
        result = minimize(
            fun=objective_function_nll,
            x0=initial_guess,
            args=(data, model_config),
            method='L-BFGS-B',
            bounds=model_config['bounds']        )

        if result.success and result.fun < min_nll:
            min_nll = result.fun
            best_result = result

    return best_result

# 设置随机种子
np.random.seed(2023)
torch.manual_seed(2023)

use_ratio = True
is_fewshot = False
save_path = '../lu2025_results/results_2.2_Psychological_new.csv'
if is_fewshot:
    save_path = '../lu2025_results/results_2.2_Psychological_fewshot_new.csv'
print(save_path)

all_subj_preds = pd.DataFrame()

subsample_rates = [0.1, 0.2 ,0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

kf = KFold(n_splits=10, shuffle=True, random_state=42)

results = {}

def fit_one_subject(subj, subsample_rate, model_name, all_df, kf, models):
    df = all_df[all_df['subj_id'] == subj]
    if len(df) < 20:
        return None

    fold_mse_list = []
    fold_nll_list = []

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(df), 1):
        subj_train_full = df.iloc[train_idx].reset_index(drop=True)
        subj_test = df.iloc[test_idx].reset_index(drop=True)

        if is_fewshot:
            subsample_ratio = subsample_rate / 10
        else:
            subsample_ratio = subsample_rate

        train_length = int(len(subj_train_full) * subsample_ratio)
        subj_train = subj_train_full.sample(
            n=train_length, random_state=42 + fold_idx
        ).reset_index(drop=True)


        features = ["Ha", "pHa", "La", "Hb", "pHb", "Lb"]

        # === 构造训练数据 ===
        X = subj_train[features + ['choice']]
        packed_data = []
        for _, row in X.iterrows():
            option_a = _prepare_option(row, is_option_a=True)
            option_b = _prepare_option(row, is_option_a=False)
            choice_obs = row['choice']
            packed_data.append((option_a, option_b, choice_obs))

        # === 构造测试数据 ===
        test_X = subj_test[features + ['choice']]
        test_data = []
        for _, row in test_X.iterrows():
            option_a = _prepare_option(row, is_option_a=True)
            option_b = _prepare_option(row, is_option_a=False)
            choice_obs = row['choice']
            test_data.append((option_a, option_b, choice_obs))

        # === 模型拟合 ===
        subject = SimulatedSubject()
        subject.set_params()
        subject.set_decision_model(models[model_name]())
        choice_function = subject.get_pipeline

        optimize_config = {
            "name": model_name,
            "prob_choice_func": choice_function,
            "params_names": ['u_lamda_', 'u_alpha', 'w_gamma', 'w_delta_0', 'T'],
            "bounds": [
                (0, 10),
                (0, 5),
                (0, 5),
                (0, 100),
                (-20, 10)
            ]
        }

        if subject.decision_model.has_additional_params:
            for k, v in subject.decision_model.additional_params.items():
                optimize_config['params_names'].append(k)
                optimize_config['bounds'].append((0, 10))

        best_fit_result = fit_model_robust(packed_data, optimize_config, n_starts=10)
        result = evaluate_params(best_fit_result.x, test_data, optimize_config)

        fold_mse_list.append(result['mse'])
        fold_nll_list.append(result['nll'])

    return {
        "subj": subj,
        "subsample_rate": subsample_rate,
        "model_name": model_name,
        "MSE": np.mean(fold_mse_list),
        "NLL": np.mean(fold_nll_list)
    }

for subsample_rate in subsample_rates:
    for model_name in model_names:
        print(f"⚙️  Running {model_name} at subsample_rate={subsample_rate}")

        # 并行计算每个 subj
        results_list = Parallel(n_jobs=16, backend="loky")(
            delayed(fit_one_subject)(subj, subsample_rate, model_name, all_df, kf, models)
            for subj in tqdm(all_subjs, desc=f"{model_name}-{subsample_rate}")
        )

        # 去掉 None（样本太少的）
        results_list = [r for r in results_list if r is not None]

        # 汇总结果
        df_records = pd.DataFrame(results_list)

        # 逐批写入文件
        if not os.path.exists(save_path):
            df_records.to_csv(save_path, index=False, mode='w')
        else:
            df_records.to_csv(save_path, index=False, mode='a', header=False)

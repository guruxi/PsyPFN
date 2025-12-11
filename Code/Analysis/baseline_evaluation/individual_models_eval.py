import inspect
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
ratios = [0.6, 0.7, 0.8, 0.9]
for ratio in ratios:

    save_path = '../all_results/baseline_2_2_revised/baseline_2_2_indiv_models_ratio_' + str(ratio) + '.csv'


    # 加载 .RData 文件
    dataset_path = '../../../Dataset/HAB22_indiv/Individuals R1 data.RData'
    result = pyreadr.read_r(dataset_path)
    mmm = result['mmm']

    # 获取所有受试者 ID
    allsubjs = mmm['subj_id'].unique()
    nsubjs = len(allsubjs)

    features = ["Ha", "pHa", "La", "Hb", "pHb", "Lb"]

    all_subj_preds = pd.DataFrame()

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

    import sys
    sys.path.append('..')
    sys.path.append('../../PsyPFN/data_synthesizing')
    from dist_estimation_utils import _prepare_option
    from joblib import Parallel, delayed
    from scipy.optimize import minimize


    results = {}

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


    def fit_model_robust(data, model_config, n_starts=10):
        best_result = None
        min_nll = np.inf

        for i in range(n_starts):

            # initial_guess = [np.random.uniform(low, high) for low, high in model_config['bounds']]
            eps = 1e-8
            initial_guess = [
                np.random.uniform(low + eps, high - eps)
                for low, high in model_config['bounds']
            ]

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


    def fit_one_subject(model_name, subj, train_set, test_set, ratio):
        subject = SimulatedSubject()
        subject.set_params()
        subject.set_decision_model(models[model_name]())
        choice_function = subject.get_pipeline

        optimize_config = {
            "name": model_name,
            "prob_choice_func": choice_function,
            "params_names": ['u_lamda_', 'u_alpha', 'w_gamma', 'w_delta_0', 'T'],
            "bounds": [
                (0, 10), # if model_name not in heuristic_models else (0, 1),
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

        subj_train = train_set[train_set['subj_id'] == subj]
        subj_test = test_set[test_set['subj_id'] == subj]
        X = subj_train[features + ['choice']]
        test_X = subj_test[features + ['choice']]

        if ratio != 1:
            X = X.sample(frac=ratio, random_state=42)

        packed_data = []
        for _, row in X.iterrows():
            option_a = _prepare_option(row, is_option_a=True)
            option_b = _prepare_option(row, is_option_a=False)
            choice_obs = row['choice']
            packed_data.append((option_a, option_b, choice_obs))

        test_data = []
        for _, row in test_X.iterrows():
            option_a = _prepare_option(row, is_option_a=True)
            option_b = _prepare_option(row, is_option_a=False)
            choice_obs = row['choice']
            test_data.append((option_a, option_b, choice_obs))


        best_fit_result = fit_model_robust(packed_data, optimize_config, n_starts=10)

        result = evaluate_params(best_fit_result.x, test_data, optimize_config)

        result['subj'] = subj

        return result

    for cvid in range(1, 11):
        probs_train_set = mmm[mmm['crossValidation_id'] != cvid]
        probs_test_set = mmm[mmm['crossValidation_id'] == cvid]

        for model_name in model_names:
            all_subj_preds = pd.DataFrame()

            results_list = Parallel(n_jobs=32, backend="loky")(
                delayed(fit_one_subject)(model_name, subj, probs_train_set, probs_test_set, ratio=ratio)
                for subj in tqdm(allsubjs, desc=f"Fitting {model_name}")
            )

            rows = []
            for result in results_list:
                subj = result['subj']
                mse = result['mse']
                nll = result['nll']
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


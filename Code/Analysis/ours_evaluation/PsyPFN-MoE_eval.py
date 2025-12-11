

import os
import re
import warnings
from collections import defaultdict, Counter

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


test_stewart_dist = True
save_csv = True
analyze_moe_id = True

save_path = '../all_results/baseline_3_3_tabpfn_moe_naive_syn_advanced_2_nobeast_PosAndNeg2.csv'

if analyze_moe_id:
    moe_save_path = '../all_results/baseline_3_3_tabpfn_moe_naive_syn_advanced_2_nobeast_PosAndNeg2_with_moe_id.csv'

subsample_rates = np.round(np.arange(0.1, 1.1, 0.1), 2)

# 加载 .RData 文件
dataset_path = '../../../Dataset/HAB22_indiv/Individuals R1 data.RData'
result = pyreadr.read_r(dataset_path)
mmm = result['mmm']

# 获取所有受试者 ID
allsubjs = mmm['subj_id'].unique()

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


if test_stewart_dist and False:
    test_context = 'Stewart'
    allsubjs = [s for s in allsubjs if s.startswith(test_context)]

results = {}

cuda_id = 4

for cvid in range(1, 11):
    probs_train_set = mmm[mmm['crossValidation_id'] != cvid]
    probs_test_set = mmm[mmm['crossValidation_id'] == cvid]

    for subsample_rate in subsample_rates:
        all_subj_preds = pd.DataFrame()
        if analyze_moe_id:
            moe_results = []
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

            model = TabPFNClassifier(device='cuda:4' if torch.cuda.is_available() else 'cpu')

            state_dict_path = ('../../PsyPFN/PFN_checkpoints/advanced/'
                    'PsyPFN-MoE.pt')


            import peft
            from peft import get_peft_model, LoraConfig
            from moe_utils.moe_lora import MoELoRA, init_lora_A, init_lora_B, init_gate, init_lora_A_param, \
                init_lora_B_param

            model.fit(X, y)


            lora_config = LoraConfig(
                    r=4,
                    lora_alpha=16,
                    target_modules=['linear1', 'linear2'],
                    lora_dropout=0.05,
                    bias="none",
                    task_type="REGRESSION"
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

            state_dict = torch.load(state_dict_path, map_location="cpu", weights_only=False)["state_dict"]
            model.model_.load_state_dict(state_dict)


            try:
                subj_preds = model.predict_proba(subj_test[features].values)[:, 1]
            except:
                subj_preds = model.predict_proba(subj_test[features].values)

            if analyze_moe_id:
                for name, module in model.model_.named_modules():
                    if isinstance(module, MoELoRA):
                        expert_ids = module.last_selected_expert_ids.numpy()
                        name = name.split('layers')[-1]

                        # 取 Top1 和 Top2
                        top1 = expert_ids[:, 0]
                        top2 = expert_ids[:, 1]

                        # 统计频数
                        top1_counts = Counter(top1)
                        top2_counts = Counter(top2)

                        # 转成完整 dict（补 0）
                        experts = [0, 1, 2, 3]
                        expert_result = {
                            "top1": {eid: top1_counts.get(eid, 0) for eid in experts},
                            "top2": {eid: top2_counts.get(eid, 0) for eid in experts}
                        }

                        moe_results.append({
                            "subj_id": subj,
                            'cvid': cvid,
                            "subsample_rate": round(subsample_rate * 0.9, 2),
                            "layer": name,
                            "expert_result": expert_result,
                        })

                expert_df = pd.DataFrame(moe_results)

            if test_stewart_dist:
                mean_pred = subj_preds.mean()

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
            if test_stewart_dist:
                results[subj][cvid][round(subsample_rate * 0.9, 2)]['pred_mean'] = mean_pred
                results[subj][cvid][round(subsample_rate * 0.9, 2)]['true_mean'] = subj_test['choice'].mean()


        rows = []
        for subj in allsubjs:
            metrics = results[subj][cvid][round(subsample_rate * 0.9, 2)]
            if not test_stewart_dist:
                rows.append({
                    'subj': subj,
                    'cvid': cvid,
                    'subsample_rate': round(subsample_rate * 0.9, 2),
                    'MSE': metrics['MSE'],
                    'NLL': metrics['NLL']
                })
            else:
                rows.append({
                    'subj': subj,
                    'cvid': cvid,
                    'subsample_rate': round(subsample_rate * 0.9, 2),
                    'MSE': metrics['MSE'],
                    'NLL': metrics['NLL'],
                    'Pred_mean': metrics['pred_mean'],
                    'True_mean': metrics['true_mean']
                })

        if analyze_moe_id:
            expert_df = pd.DataFrame(moe_results)
            if not os.path.exists(moe_save_path):
                expert_df.to_csv(moe_save_path, index=False, mode='w')
            else:
                expert_df.to_csv(moe_save_path, index=False, mode='a', header=False)

        df_records = pd.DataFrame(rows)

        if save_csv:
            if not os.path.exists(save_path):
                df_records.to_csv(save_path, index=False, mode='w')
            else:
                df_records.to_csv(save_path, index=False, mode='a', header=False)


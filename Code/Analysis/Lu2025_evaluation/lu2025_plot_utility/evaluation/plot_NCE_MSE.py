import ast
import os

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline
import matplotlib.colors as mcolors
from scipy.stats import ks_2samp, ttest_ind, wasserstein_distance

plt.rcParams['font.family'] = 'Cambria'

def aggregate_all_subjects(all_results, is_norm=True):
    records = []

    for _, row in all_results.iterrows():
        results = ast.literal_eval(row["results"])
        HA_list = ast.literal_eval(row["HA_list"])
        subj_tuple = ast.literal_eval(row["subject"])
        subj_id, ratio = subj_tuple

        for HA in HA_list:
            pHA_vals = np.array(results[HA]['pHA'])
            uHA_vals = np.array(results[HA]['uHA'])

            if is_norm:
                uHA_vals = uHA_vals / HA
            else:
                uHA_vals = uHA_vals

            for p, u in zip(pHA_vals, uHA_vals):
                records.append({
                    "subj_id": subj_id,
                    "ratio": ratio,
                    "HA": HA,
                    "pHA": p,
                    "UA": u
                })

    return pd.DataFrame(records)


def calculate_gt_NCE(csv_path='../gt_NCE.csv',
                   ratio=None,            # 如果文件包含 ratio 列，可以传入需要的 ratio 值，否则为 None（不筛选）
                   is_norm=True,          # 同前：决定 y 轴标签和 ylim
                   smooth=True,           # 是否对点数多的组使用 spline 平滑
                   s_spline=0.001,        # spline 平滑参数 s
                   fontsize=16,
                   labelsize=12,
                   ):       # 如果提供路径则保存 pdf/png
    """
    目标：将原 new_plot 的输出改为与 print_all_subject 风格一致：
      - 按 HA (x1) 分色
      - 计算每个 (HA, p) 的均值与标准误
      - 点数多时用 UnivariateSpline 平滑并绘制 se 带；点少时画 errorbar
      - baseline y=x，去掉 top/right 边框，统一 legend 放右下
    """
    # --- 载入数据 ---
    df = pd.read_csv(csv_path)

    # --- 尝试自动识别列名（兼容不同命名） ---
    p_col_candidates = ['pHA', 'p', 'prob', 'p_hA', 'prob_A']
    y_col_candidates = ['NCE', 'UA', 'nce', 'ua', 'value']
    ha_col_candidates = ['HA', 'x1', 'D', 'HA_value', 'h', 'x']

    def pick_col(cands):
        for c in cands:
            if c in df.columns:
                return c
        return None

    p_col = pick_col(p_col_candidates)
    y_col = pick_col(y_col_candidates)
    ha_col = pick_col(ha_col_candidates)
    ratio_col = 'ratio' if 'ratio' in df.columns else None

    if p_col is None or y_col is None or ha_col is None:
        raise ValueError(f"无法识别必要列，请确保 CSV 包含其中列名之一：p_col candidates={p_col_candidates}, y_col candidates={y_col_candidates}, ha_col candidates={ha_col_candidates}. 当前列：{list(df.columns)}")

    # 可选筛选 ratio
    if ratio is not None and ratio_col is not None:
        df = df[df[ratio_col] == ratio]

    # --- 准备绘图分组 ---
    # 将 HA 当做分组键（尽量转换为数值以便排序；失败则按字符串排序）
    try:
        df[ha_col] = pd.to_numeric(df[ha_col])
        numeric_ha = True
    except Exception:
        numeric_ha = False

    unique_HA = sorted(df[ha_col].unique(), key=float if numeric_ha else str)
    n = len(unique_HA)

    # 构造颜色映射（与 print_all_subject 保持一致的配色思路）
    cmap = mcolors.LinearSegmentedColormap.from_list("RedPurpleDeep", ["#ffe6eb", "#b266ff", "#4b0082"])
    gamma = 1.8
    values = np.linspace(0, 1, n) ** gamma
    palette = {ha: cmap(v) for ha, v in zip(unique_HA, values)}

    # --- 画布与主轴 ---
    fig, ax = plt.subplots(1, 1, figsize=(6, 4.5))

    results = {}
    # 遍历每个 HA，计算每个 p 的均值和标准误
    for HA in unique_HA:
        df_HA = df[df[ha_col] == HA]
        if df_HA.empty:
            continue

        p_unique = np.sort(df_HA[p_col].unique())
        mean_vals = []
        se_vals = []
        p_list = []

        results[HA] = {}
        for p in p_unique:
            results[HA][p] = {}
            y_vals = df_HA[df_HA[p_col] == p][y_col].values
            if len(y_vals) == 0:
                continue
            mean = np.mean(y_vals)
            if len(y_vals) > 1:
                se = np.std(y_vals, ddof=1) / np.sqrt(len(y_vals))
            else:
                se = 0.0
            p_list.append(p)
            mean_vals.append(mean)
            se_vals.append(se)

            results[HA][p] = {
                "values": y_vals,  # 原始分布
                "Mean": y_vals.mean(),
                "Std": y_vals.std(ddof=1)
            }

        if len(p_list) == 0:
            continue
    #plt.show()
    return results


def calculate_tabpfn_NCE(csv_path):
    # 读取已有 CSV 或创建空 DataFrame
    all_results = pd.read_csv(csv_path)


    new_rows = []  # 存储本次需要新增的 subject 结果


    # 所有 subject 计算完再统一保存到 CSV
    if new_rows:
        new_df = pd.DataFrame(new_rows)
        all_results = pd.concat([all_results, new_df], ignore_index=True)
        all_results.to_csv(csv_path, index=False)

    all_results['subj_tuple'] = all_results['subject'].apply(ast.literal_eval)

    # 1. 汇总所有subject数据
    df = aggregate_all_subjects(all_results, is_norm=True)

    # 2. 构造颜色映射
    unique_HA = sorted(df["HA"].unique())
    n = len(unique_HA)

    ratios = sorted(df["ratio"].unique())
    n_ratio = len(ratios)
    n_row = (n_ratio + 2) // 3
    n_col = min(3, n_ratio)

    fig, axes = plt.subplots(n_row, n_col, figsize=(12, 9), sharex=True, sharey=True)
    axes = axes.flatten()

    results = {}

    for i, ratio in enumerate(ratios):
        results[ratio] = {}
        df_ratio = df[df["ratio"] == ratio]

        results[ratio] = {}
        for HA in unique_HA:
            results[ratio][HA] = {}
            df_HA = df_ratio[df_ratio["HA"] == HA]

            # 计算均值和标准误
            pHA_unique = np.sort(df_HA["pHA"].unique())
            mean_UA = []
            se_UA = []
            for p in pHA_unique:
                results[ratio][HA][p] = {}
                y_vals = df_HA[df_HA["pHA"] == p]["UA"].values
                mean_UA.append(y_vals.mean())
                se_UA.append(y_vals.std(ddof=1)/np.sqrt(len(y_vals)))
                results[ratio][HA][p] = {
                    "values": y_vals,  # 原始分布
                    "Mean": y_vals.mean(),
                    "Std": y_vals.std(ddof=1)
                }

    return results


def compare_distributions(gt_vals, ours_vals):
    results = {}
    # t-test (均值比较)
    if len(gt_vals) > 1 and len(ours_vals) > 1:
        t_stat, t_p = ttest_ind(gt_vals, ours_vals, equal_var=False)
        results['t_test'] = (t_stat, t_p)
    else:
        results['t_test'] = (np.nan, np.nan)

    # KS-test (分布比较)
    if len(gt_vals) > 0 and len(ours_vals) > 0:
        ks_stat, ks_p = ks_2samp(gt_vals, ours_vals)
        results['ks_test'] = (ks_stat, ks_p)
    else:
        results['ks_test'] = (np.nan, np.nan)

    results['mean_diff'] = np.mean(ours_vals) - np.mean(gt_vals)
    results['std_diff'] = np.std(ours_vals, ddof=1) - np.std(gt_vals, ddof=1)

    w_dist = wasserstein_distance(gt_vals, ours_vals)
    results['w_dist'] = w_dist

    return results


if __name__ == '__main__':
    # original_plot()
    gt_results = calculate_gt_NCE()
    # print(gt_results)

    fewshot = True

    if fewshot:
        tabpfn_path = '../tabpfn_results/baseline_2.1_fewshot_processed.csv_with_ua.csv'
        psypfn_path = '../tabpfn_results/baseline_3.2_fewshot_processed.csv_with_ua.csv'
        psypfn_moe_path = '../tabpfn_results/baseline_3.3_PosAndNeg2_fewshot_processed.csv_with_ua.csv'

        tabpfn_results = calculate_tabpfn_NCE(tabpfn_path)
        psypfn_results = calculate_tabpfn_NCE(psypfn_path)
        psypfn_moe_results = calculate_tabpfn_NCE(psypfn_moe_path)
    else:
        tabpfn_path = '../tabpfn_results/baseline_2.1_processed.csv_with_ua.csv'
        psypfn_path = '../tabpfn_results/baseline_3.2_processed.csv_with_ua.csv'
        psypfn_moe_path = '../tabpfn_results/baseline_3.3_processed.csv_with_ua.csv'

        tabpfn_results = calculate_tabpfn_NCE(tabpfn_path)
        psypfn_results = calculate_tabpfn_NCE(psypfn_path)
        psypfn_moe_results = calculate_tabpfn_NCE(psypfn_moe_path)

    all_records = []

    for name, ours_result in {
        'TabPFN': tabpfn_results,
        'PsyPFN-SYN': psypfn_results,
        'PsyPFN-MoE': psypfn_moe_results
    }.items():
        print(f"==== {name} ====")
        for ratio, ratio_dict in ours_result.items():
            for HA, ha_dict in ratio_dict.items():
                for pHA, stats in ha_dict.items():
                    ours_vals = stats["values"]

                    if HA in gt_results:
                        gt_vals = gt_results[HA][pHA]["values"]
                    else:
                        continue

                    cmp = compare_distributions(gt_vals, ours_vals)

                    record = {
                            "method": name,
                            "ratio": ratio,
                            "HA": HA,
                            "pHA": pHA,
                            "gt_mean": np.mean(gt_vals),
                            "ours_mean": np.mean(ours_vals),
                            "gt_std": np.std(gt_vals, ddof=1),
                            "ours_std": np.std(ours_vals, ddof=1),
                            **cmp
                        }
                    all_records.append(record)



    # 存成 CSV
    df_results = pd.DataFrame(all_records)
    df_results.to_csv("distribution_comparison_PosAndNeg2_fewshot.csv", index=False)
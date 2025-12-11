import ast
import os
from itertools import groupby

import numpy as np
import pandas as pd
from matplotlib import cm
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline
import matplotlib.colors as mcolors
import seaborn as sns

plt.rcParams['font.family'] = 'Cambria'


def sort_and_group(data):
    # Step 1: 按第 1 个数排序
    data.sort(key=lambda x: (x[0], x[1], x[3]))

    # Step 2: 先按第 1 个数分组
    grouped = []
    for k1, g1 in groupby(data, key=lambda x: x[0]):
        g1_list = list(g1)
        # Step 3: 在组内按第 2 个数分组
        for k2, g2 in groupby(g1_list, key=lambda x: x[1]):
            g2_list = list(g2)
            # Step 4: 在组内按第 4 个数排序
            g2_list.sort(key=lambda x: x[3])
            grouped.extend(g2_list)

    return grouped


def load_decision_data(csv_path=None):
    df = pd.read_csv(csv_path)
    all_results = {}

    grouped = df.groupby(["subj", "subsample_rate"])
    for (subj, subsample_rate), group in grouped:
        group = group.iloc[0]

        gamble_string_list = ast.literal_eval(group['condition'])
        probs = ast.literal_eval(group['preds'])
        gamble = [[float(x) for x in s.split(',')] for s in gamble_string_list]

        gamble = [[g[0], g[4], g[1], g[2], g[5], g[3], 1 - float(probs[i])] for i, g in enumerate(gamble)]
        gamble = sort_and_group(gamble)

        all_results[(subj, subsample_rate)] = gamble

    rows = []
    for x, y in all_results.items():
        rows.append([x] + y)  # 把 key 也放进去

    df = pd.DataFrame(rows)

    return df


def fit_uHA(HB_array, P_A_array, initial_guess=None):
    """
    拟合单个 uHA 参数：
    P(choose A) = 1 / (1 + exp(-b*(uHA - HB)))
    """

    HB = np.asarray(HB_array)
    P_A = np.clip(P_A_array, 1e-6, 1 - 1e-6)

    if initial_guess is None:
        uHA_init = np.mean(HB)
        b_init = 0.1
    else:
        uHA_init, b_init = initial_guess

    def model_func(HB, b, uHA):
        return 1 / (1 + np.exp(-b * (uHA - HB)))

    try:
        popt, _ = curve_fit(
            f=model_func,
            xdata=HB,
            ydata=P_A,
            p0=[b_init, uHA_init],
            bounds=([0.001, -np.inf], [10.0, np.inf]),
            maxfev=5000,
            method='trf'
        )
        b_fit, uA_fit = popt
        return uA_fit, b_fit
    except:
        return np.nan, np.nan


def print_curve(results, HA_list, subject, is_norm=True, save_path=None):
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "RedPurpleDeep",
        ["#ffe6eb", "#b266ff", "#4b0082"]  # 更淡的浅红 -> 亮紫 -> 深紫
    )

    n = len(HA_list)
    gamma = 1.8  # >1: 深色区分更明显，<1: 浅色区分更明显
    values = np.linspace(0, 1, n) ** gamma

    # 提取颜色
    color_list = [cmap(v) for v in values]

    HA_sorted = sorted(HA_list)
    colors = {ha: color_list[i] for i, ha in enumerate(HA_sorted)}

    plt.figure(figsize=(6, 5))
    for HA in HA_list:
        pHA_vals = np.array(results[HA]['pHA'])
        uHA_vals = np.array(results[HA]['uHA'])
        idx = np.argsort(pHA_vals)
        pHA_vals = pHA_vals[idx]
        uHA_vals = uHA_vals[idx]

        if is_norm:
            # 归一化：uHA 曲线到 0~1 范围
            min_val = uHA_vals.min()
            uHA_vals_norm = uHA_vals / HA
            y_label = "NCE"
        else:
            uHA_vals_norm = uHA_vals
            ref_vals = pHA_vals * HA
            y_label = "UA"

        # 拟合平滑曲线
        if len(pHA_vals) > 2:
            spline = UnivariateSpline(pHA_vals, uHA_vals_norm, s=0.001)
            pHA_smooth = np.linspace(pHA_vals.min(), pHA_vals.max(), 100)
            plt.plot(pHA_smooth, spline(pHA_smooth),
                     label=f'{int(HA)}',
                     linewidth=2,
                     color=colors[HA], )
        else:
            plt.plot(pHA_vals, uHA_vals_norm, 'o-', label=f'{HA}')

        # 添加参考线
        if not is_norm:
            plt.plot(pHA_vals, ref_vals, '--', color='gray', alpha=0.7)

    if is_norm:
        # 全局参考线 y=x
        plt.plot([0, 1], [0, 1], '--', color='gray', alpha=0.7)
        plt.xlim(0, 1)  # y 轴固定在 0-1 范围
        plt.ylim(0, 1)  # y 轴固定在 0-1 范围

    plt.xlabel("pHA", fontsize=16)
    plt.ylabel(y_label, fontsize=16)

    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if is_norm:
        (subj_id, ratio) = subject
        plt.title("Subject: " + str(subj_id) + " Ratio: " + str(ratio), fontsize=16)
    else:
        plt.title("Utility Curve, Subject: " + str(subject))
    leg = plt.legend(frameon=False)
    leg.set_title("HA value")
    # plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path + '/png/' + str(subject) + '.png', bbox_inches='tight', dpi=600)
        plt.savefig(save_path + '/pdf/' + str(subject) + '.pdf', bbox_inches='tight', dpi=600)
    else:
        plt.show()
    plt.close()


def plot_subject_group(all_results, subj_id, save_path=None, is_norm=True):
    """
    all_results: DataFrame, 包含 subject, results, HA_list
    subj_id: int, 要画的 subject
    save_path: str, 保存路径前缀
    """
    # 提取该 subj_id 的所有 ratio
    df_subj = all_results.copy()
    # 解析 subject 列
    df_subj["subj_tuple"] = df_subj["subject"].apply(ast.literal_eval)
    df_subj = df_subj[df_subj["subj_tuple"].apply(lambda x: x[0] == subj_id)].copy()
    # 提取 ratio 到新列
    df_subj["ratio"] = df_subj["subj_tuple"].apply(lambda x: x[1])
    # 按 ratio 排序
    df_subj = df_subj.sort_values(by="ratio")

    ratios = df_subj["subj_tuple"].apply(lambda x: x[1]).tolist()
    n_ratio = len(ratios)

    # 设置 3x3 子图
    fig, axes = plt.subplots(3, 3, figsize=(12, 9))
    axes = axes.flatten()

    handles_for_legend = {}

    for i, (_, row) in enumerate(df_subj.iterrows()):

        results = ast.literal_eval(row["results"])
        HA_list = ast.literal_eval(row["HA_list"])
        ratio = ratios[i]

        # 颜色映射
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "RedPurpleDeep", ["#ffe6eb", "#b266ff", "#4b0082"]
        )
        n = len(HA_list)
        gamma = 1.8
        values = np.linspace(0, 1, n) ** gamma
        color_list = [cmap(v) for v in values]
        HA_sorted = sorted(HA_list)
        colors = {ha: color_list[i] for i, ha in enumerate(HA_sorted)}

        ax = axes[i]

        for HA in HA_list:
            pHA_vals = np.array(results[HA]['pHA'])
            uHA_vals = np.array(results[HA]['uHA'])
            idx = np.argsort(pHA_vals)
            pHA_vals = pHA_vals[idx]
            uHA_vals = uHA_vals[idx]

            if is_norm:
                uHA_vals_norm = uHA_vals / HA
            else:
                uHA_vals_norm = uHA_vals
                ref_vals = pHA_vals * HA

            if len(pHA_vals) > 2:
                spline = UnivariateSpline(pHA_vals, uHA_vals_norm, s=0.001)
                pHA_smooth = np.linspace(pHA_vals.min(), pHA_vals.max(), 100)
                line, = ax.plot(pHA_smooth, spline(pHA_smooth),
                                label=f'{int(HA)}', color=colors[HA], linewidth=2)
            else:
                line, = ax.plot(pHA_vals, uHA_vals_norm, 'o-', label=f'{HA}')

            # 收集 handles 供统一 legend
            handles_for_legend[f'{int(HA)}'] = line

            if not is_norm:
                ax.plot(pHA_vals, ref_vals, '--', color='gray', alpha=0.7)

        if is_norm:
            ax.plot([0, 1], [0, 1], '--', color='gray', alpha=0.7)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)

        if i // 3 == 2:  # 第三行
            ax.set_xlabel("pHA", fontsize=16)
        else:
            ax.set_xticklabels([])  # 隐藏其余 x 轴刻度标签
        if i % 3 == 0:  # 第三列
            ax.set_ylabel("NCE" if is_norm else "UA", fontsize=16)
        else:
            ax.set_yticklabels([])  # 隐藏其余 y 轴刻度标签

        ax.set_title(f"Ratio: {ratio}", fontsize=16)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # 隐藏多余的子图
    for j in range(n_ratio, 9):
        axes[j].axis('off')

    # 统一 legend 放在右侧
    fig.legend(handles=handles_for_legend.values(),
               labels=handles_for_legend.keys(),
               loc='lower right', title="HA value", frameon=False, fontsize=16, title_fontsize=16)

    plt.tight_layout(rect=[0, 0, 0.88, 1])  # 给 legend 留空间
    if save_path:
        plt.savefig(save_path + f"/png/All_ratio_subj_{subj_id}.png", dpi=600, bbox_inches='tight')
        plt.savefig(save_path + f"/pdf/All_ratio_subj_{subj_id}.pdf", dpi=600, bbox_inches='tight')
    else:
        plt.show()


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


def print_all_subject(all_results, save_path=None, is_norm=True):
    # 1. 汇总所有subject数据
    df = aggregate_all_subjects(all_results, is_norm=is_norm)

    # 2. 构造颜色映射
    unique_HA = sorted(df["HA"].unique())
    n = len(unique_HA)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "RedPurpleDeep", ["#ffe6eb", "#b266ff", "#4b0082"]
    )
    gamma = 1.8
    values = np.linspace(0, 1, n) ** gamma
    palette = {ha: cmap(v) for ha, v in zip(unique_HA, values)}

    # 3. 提取所有 ratio，并排序
    target_ratios = [0.1, 0.2, 0.4, 0.8]
    df = df[df["ratio"].isin(target_ratios)]

    # 确保顺序固定
    ratios = target_ratios
    n_ratio = len(ratios)

    # 设置 1 行 4 列
    n_row = 1
    n_col = 4

    fig, axes = plt.subplots(n_row, n_col, figsize=(14, 3.5), sharex=True, sharey=True)
    axes = axes.flatten()

    for i, ratio in enumerate(ratios):
        ax = axes[i]
        df_ratio = df[df["ratio"] == ratio]

        for HA in unique_HA:
            df_HA = df_ratio[df_ratio["HA"] == HA]

            # 计算均值和标准误
            pHA_unique = np.sort(df_HA["pHA"].unique())
            mean_UA = []
            se_UA = []
            for p in pHA_unique:
                y_vals = df_HA[df_HA["pHA"] == p]["UA"].values
                mean_UA.append(y_vals.mean())
                se_UA.append(y_vals.std(ddof=1) / np.sqrt(len(y_vals)))
            mean_UA = np.array(mean_UA)
            se_UA = np.array(se_UA)

            # spline 平滑
            if len(pHA_unique) > 4:
                idx = np.argsort(pHA_unique)
                spline = UnivariateSpline(pHA_unique[idx], mean_UA[idx], s=0.001)
                x_smooth = np.linspace(pHA_unique.min(), pHA_unique.max(), 100)
                y_smooth = spline(x_smooth)
                # 对误差也做简单线性插值
                se_smooth = np.interp(x_smooth, pHA_unique, se_UA)
                ax.plot(x_smooth, y_smooth, color=palette[HA], linewidth=2, label=f'{int(HA)}')
                ax.fill_between(x_smooth, y_smooth - se_smooth, y_smooth + se_smooth,
                                color=palette[HA], alpha=0.2)
            else:
                ax.errorbar(pHA_unique, mean_UA, yerr=se_UA, fmt='o-', color=palette[HA], label=f'{int(HA)}')

        # baseline
        ax.plot([0, 1], [0, 1], '--', color='gray', alpha=0.6)
        ax.set_xlim(0, 1)
        if is_norm:
            ax.set_ylim(0, 1)
        # ax.set_title(f"Ratio: {ratio}", fontsize=18)
        # ax.set_title(f" ", fontsize=18)
        if i // 4 == n_row - 1:
            ax.set_xlabel("pHA", fontsize=18)
            # ax.set_xlabel(" ", fontsize=18)
            pass
        if i % 4 == 0:
            ax.set_ylabel("NCE" if is_norm else "UA", fontsize=18)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # 隐藏多余子图
    for j in range(n_ratio, n_row * n_col):
        axes[j].axis('off')

    fig.suptitle("PsyPFN", fontsize=20, fontweight='bold')

    fig.text(
        0.02, 0.95, "c",
        fontsize=20, fontweight="bold",
        ha="left", va="center"
    )

    # 统一 legend
    handles, labels = axes[0].get_legend_handles_labels()
    # fig.legend(handles, labels, title="HA value", frameon=False, fontsize=16, title_fontsize=16, loc='lower right')

    # plt.tight_layout(rect=[0, 0, 0.88, 1])
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path + '/all_subj.pdf', bbox_inches='tight', dpi=600)
        plt.savefig(save_path + '/all_subj.png', bbox_inches='tight', dpi=600)
        plt.show()
    else:
        plt.show()


def fitting_curve(df, save_path):
    for i in range(len(df)):
        one_df = df.iloc[i]
        subject = ast.literal_eval(one_df['subject'])

        data = one_df[1:].dropna(axis=0, how='all')
        data_list = data.apply(ast.literal_eval)
        data = pd.DataFrame(data_list.tolist(),
                            columns=['HA', 'pHA', 'field3', 'HB', 'field5', 'field6', 'ProbA'])

        grouped = data.groupby('HA')
        results = {ha: {'pHA': [], 'uHA': []} for ha in data['HA'].unique()}
        HA_list = data['HA'].unique()
        for HA_value, group in grouped:
            grouped_pHA = group.groupby('pHA')
            for pHA_value, group_pHA in grouped_pHA:
                HB_array = np.array(group_pHA['HB'])
                P_A_array = np.array(group_pHA['ProbA'])

                uA_fit, b_fit = fit_uHA(HB_array, P_A_array)
                results[HA_value]['pHA'].append(pHA_value)
                results[HA_value]['uHA'].append(uA_fit)

        print_curve(results, HA_list, subject, is_norm=True, save_path=save_path)


def fitting_curve_advanced(df, save_path, csv_path):
    # 读取已有 CSV 或创建空 DataFrame
    if os.path.exists(csv_path):
        all_results = pd.read_csv(csv_path)
    else:
        all_results = pd.DataFrame(columns=["subject", "results", "HA_list"])

    new_rows = []  # 存储本次需要新增的 subject 结果

    for i in range(len(df)):
        one_df = df.iloc[i]
        subject = ast.literal_eval(one_df['subject'])
        subject_str = str(subject)

        # 检查 CSV 是否已有该 subject
        has_UA = subject_str in all_results["subject"].astype(str).values
        if has_UA:
            continue  # 已有结果，跳过计算

        # 否则计算
        data = one_df[1:].dropna(axis=0, how='all')
        data_list = data.apply(ast.literal_eval)
        data = pd.DataFrame(
            data_list.tolist(),
            columns=['HA', 'pHA', 'field3', 'HB', 'field5', 'field6', 'ProbA']
        )

        grouped = data.groupby('HA')
        results = {ha: {'pHA': [], 'uHA': []} for ha in data['HA'].unique()}
        HA_list = data['HA'].unique().tolist()

        for HA_value, group in grouped:
            grouped_pHA = group.groupby('pHA')
            for pHA_value, group_pHA in grouped_pHA:
                HB_array = np.array(group_pHA['HB'])
                P_A_array = np.array(group_pHA['ProbA'])
                uA_fit, b_fit = fit_uHA(HB_array, P_A_array)
                results[HA_value]['pHA'].append(pHA_value)
                results[HA_value]['uHA'].append(uA_fit)

        # 保存到待追加列表
        new_rows.append({
            "subject": subject_str,
            "results": str(results),
            "HA_list": str(HA_list)
        })

    # 所有 subject 计算完再统一保存到 CSV
    if new_rows:
        new_df = pd.DataFrame(new_rows)
        all_results = pd.concat([all_results, new_df], ignore_index=True)
        all_results.to_csv(csv_path, index=False)

    all_results['subj_tuple'] = all_results['subject'].apply(ast.literal_eval)

    print_all_subject(all_results, save_path=save_path)
    exit(0)
    # 找到所有唯一的 tuple
    unique_tuples = all_results['subj_tuple'].unique()
    subj_ids = set(t[0] for t in unique_tuples)

    for subj_id in subj_ids:
        plot_subject_group(all_results, subj_id=subj_id, save_path=save_path, is_norm=True)

    # 统一绘图（遍历 CSV 中的所有 subject）
    for idx, row in all_results.iterrows():
        subject = ast.literal_eval(row["subject"])
        results = ast.literal_eval(row["results"])
        HA_list = ast.literal_eval(row["HA_list"])
        print_curve(results, HA_list, subject, is_norm=True, save_path=save_path)


csv_path = './tabpfn_results/baseline_2.1_fewshot.csv'
csv_path = './tabpfn_results/baseline_3.2_fewshot.csv'
# csv_path = './tabpfn_results/baseline_3.3_PosAndNeg2_fewshot.csv'

processed_csv_path = csv_path[:-4] + '_processed.csv'
processed_csv_path_with_ua = csv_path[:-4] + '_processed.csv_with_ua.csv'
from_pretrained = True
if not from_pretrained:
    df = load_decision_data(csv_path)
    df.to_csv(processed_csv_path, index=False)
    exit(0)
else:
    df = pd.read_csv(processed_csv_path)

df.rename(columns={df.columns[0]: 'subject'}, inplace=True)

save_path = './utility_curve/revised_baseline_2.1_fewshot/'
save_path = './utility_curve/revised_baseline_3.2_fewshot/'
# save_path = './utility_curve/revised_baseline_3.3_PosAndNeg2_fewshot/'
if not os.path.exists(save_path):
    os.makedirs(save_path)
    os.makedirs(save_path + '/pdf/')
    os.makedirs(save_path + '/png/')

# fitting_curve(df, save_path)
fitting_curve_advanced(df, save_path, csv_path=processed_csv_path_with_ua)
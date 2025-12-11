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


def _plot_single(ax, results, HA_list, subject, mode, is_norm=True, ylabel=False):
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "RedPurpleDeep",
        ["#ffe6eb", "#b266ff", "#4b0082"]  # 更淡的浅红 -> 亮紫 -> 深紫
    )
    n = len(HA_list)
    gamma = 1.8
    values = np.linspace(0, 1, n) ** gamma
    color_list = [cmap(v) for v in values]
    HA_sorted = sorted(HA_list)
    colors = {ha: color_list[i] for i, ha in enumerate(HA_sorted)}

    for HA in HA_list:
        pHA_vals = np.array(results[HA]['pHA'])
        uHA_vals = np.array(results[HA]['uHA'])
        idx = np.argsort(pHA_vals)
        pHA_vals = pHA_vals[idx]
        uHA_vals = uHA_vals[idx]

        if is_norm:
            uHA_vals_norm = uHA_vals / HA
            y_label = "NCE"
        else:
            uHA_vals_norm = uHA_vals
            ref_vals = pHA_vals * HA
            y_label = "UA"

        if len(pHA_vals) > 2:
            spline = UnivariateSpline(pHA_vals, uHA_vals_norm, s=0.001)
            pHA_smooth = np.linspace(pHA_vals.min(), pHA_vals.max(), 100)
            ax.plot(
                pHA_smooth, spline(pHA_smooth),
                label=f'{int(HA)}', linewidth=2, color=colors[HA]
            )
        else:
            ax.plot(pHA_vals, uHA_vals_norm, 'o-', label=f'{HA}')

        if not is_norm:
            ax.plot(pHA_vals, ref_vals, '--', color='gray', alpha=0.7)

    if is_norm:
        ax.plot([0, 1], [0, 1], '--', color='gray', alpha=0.7)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    subj_id, ratio = subject

    if ylabel:
        ax.set_ylabel(y_label, fontsize=18)

    if mode == 'gt':
        ratio = 0.3 if ylabel else 0.4
        ax.set_title(f"Subj: {subj_id}, Ratio: {ratio}", fontsize=18)

    elif mode == 'TabPFN':
        # ax.set_title(f" ", fontsize=18)
        pass
    elif mode == 'PsyPFN':
        ax.set_xlabel("pHA", fontsize=18)


    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)



def plot_two_subjects(results_dict, HA_list, subjects,
                      is_norm=True, save_path=None, left=True, right=False):
    mode = None
    if left:
        mode = 'TabPFN'
    elif right:
        mode = 'PsyPFN'
    else:
        mode = 'gt'

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)

    results = results_dict[subjects[0]]  # 假设 results_dict 是 dict: {subject: {HA: {...}}}
    _plot_single(axes[0], results, HA_list, subjects[0], is_norm=is_norm, mode=mode, ylabel=True)

    if mode == 'gt':
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles, labels,
            title="HA value",
            loc="lower right",
            bbox_to_anchor=(1.15, 0.02),  # 控制位置 (x,y)，相对于 figure
            frameon=False,
            fontsize=18,
            title_fontsize=18
        )

    results = results_dict[subjects[1]]  # 假设 results_dict 是 dict: {subject: {HA: {...}}}
    _plot_single(axes[1], results, HA_list, subjects[1], is_norm=is_norm, mode=mode)

    if mode == 'gt':
        fig.suptitle("(a) Ground Truth", fontsize=24, fontweight='bold')
    elif mode == 'TabPFN':
        fig.suptitle("(b) TabPFN", fontsize=24, fontweight='bold', y=0.98)
    elif mode == 'PsyPFN':
        fig.suptitle("(c) PsyPFN", fontsize=24, fontweight='bold')

    if False:
        # 在整个 figure 上画 legend，放右下角，不占图空间
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles, labels,
            title="HA value",
            loc="lower right",
            bbox_to_anchor=(1.25, 0.05),  # 控制位置 (x,y)，相对于 figure
            frameon=False,
            fontsize=18,
            title_fontsize=18
        )

    plt.tight_layout()

    if save_path is not None:
        out_file = save_path
        plt.savefig(out_file, bbox_inches="tight", dpi=600)
        # plt.show()
    else:
        plt.show()

    plt.close()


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


def fitting_curve_advanced(df, save_path, csv_path, left=True, right=False, gt=False):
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


    results_dict = {}
    for _, row in all_results.iterrows():
        subj = ast.literal_eval(row['subject'])
        res = ast.literal_eval(row['results'])
        results_dict[subj] = res

    if not gt:
        target_subjects = [(6, 0.4), (29, 0.3), ]
    else:
        target_subjects = [(6, 0.9), (29, 0.9), ]
    example_HA_list = ast.literal_eval(all_results.iloc[0]['HA_list'])

    # 调用聚合绘图
    plot_two_subjects(
        results_dict,
        example_HA_list,
        subjects=target_subjects,
        is_norm=True,
        save_path=save_path,
        left=left,
        right=right,
    )


csv_path = './tabpfn_results/baseline_2.1_fewshot.csv'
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
save_path = './utility_curve/special_examples/subjects_29_0.3_6_0.4_1.pdf'
fitting_curve_advanced(df, save_path, csv_path=processed_csv_path_with_ua, left=True)


csv_path = './tabpfn_results/baseline_3.2_fewshot.csv'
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
save_path = './utility_curve/special_examples/subjects_29_0.3_6_0.4_2.pdf'
fitting_curve_advanced(df, save_path, csv_path=processed_csv_path_with_ua, left=False, right=True)


csv_path = './tabpfn_results/baseline_2.1.csv'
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
save_path = './utility_curve/special_examples/subjects_29_6_gt.pdf'
fitting_curve_advanced(df, save_path, csv_path=processed_csv_path_with_ua, left=False, right=False, gt=True)
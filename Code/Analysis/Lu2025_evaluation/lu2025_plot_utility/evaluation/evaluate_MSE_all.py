import ast

import pandas as pd
from matplotlib import pyplot as plt, rcParams

# 读取 distribution_comparison.csv
df = pd.read_csv("distribution_comparison_PosAndNeg2_fewshot.csv")

# 查看前几行

df['t_test'] = df['t_test'].apply(lambda x: ast.literal_eval(x) if pd.notnull(x) else (None, None))
df['ks_test'] = df['ks_test'].apply(lambda x: ast.literal_eval(x) if pd.notnull(x) else (None, None))

# 拆分成四列
df['t_stat'] = df['t_test'].apply(lambda x: x[0])
df['t_p'] = df['t_test'].apply(lambda x: x[1])
df['ks_stat'] = df['ks_test'].apply(lambda x: x[0])
df['ks_p'] = df['ks_test'].apply(lambda x: x[1])

df = df[df['method'].isin(['TabPFN', 'PsyPFN-SYN'])]

# HA ratio method

X_axises = ["HA", "pHA", "ratio"]
y_axises = ['mean_diff', 'std_diff', 'ks_stat', 'w_dist']
y_name = {
    "mean_diff": "Mean Difference",
    "std_diff": "Std Difference",
    "ks_stat": "KS Statistic",
    "w_dist": "Wasserstein Dist"
}

plt.figure(figsize=(16, 15))  # 高>宽，4行3列

for i in range(len(X_axises)):
    X_axis = X_axises[i]

    if X_axis == 'HA' or X_axis == 'pHA':
        new_df = df[df['ratio'] >= 0.4]
        summary_ks = new_df.groupby([X_axis, "method"]).agg({
            "ks_stat": "mean",
            "ks_p": "mean",
            "t_stat": "mean",
            "t_p": "mean",
            "mean_diff": "mean",
            "std_diff": "mean",
            "w_dist": "mean"
        }).reset_index()
    else:
        summary_ks = df.groupby([X_axis, "method"]).agg({
            "ks_stat": "mean",
            "ks_p": "mean",
            "t_stat": "mean",
            "t_p": "mean",
            "mean_diff": "mean",
            "std_diff": "mean",
            "w_dist": "mean"
        }).reset_index()

    rcParams['font.family'] = 'Cambria'
    rcParams['font.size'] = 18

    df_psy = summary_ks[summary_ks["method"] == "PsyPFN-SYN"]
    df_tab = summary_ks[summary_ks["method"] == "TabPFN"]

    for j in range(len(y_axises)):
        y_axis = y_axises[j]
        index = j * len(X_axises) + i + 1
        nrows, ncols = 4, 3
        ax = plt.subplot(nrows, ncols, index)

        ax.plot(df_psy[X_axis], df_psy[y_axis], marker="o", label="PsyPFN-SYN")
        ax.plot(df_tab[X_axis], df_tab[y_axis], marker="s", label="TabPFN")

        for x, y, p in zip(df_psy[X_axis], df_psy[y_axis], df_psy["t_p"]):
            if p < 0.05:
                ax.text(x, y + 0.01, "*", ha="center", color="red", fontsize=12)
        for x, y, p in zip(df_tab[X_axis], df_tab[y_axis], df_tab["t_p"]):
            if p < 0.05:
                ax.text(x, y + 0.01, "*", ha="center", color="red", fontsize=12)

        if i == 0:
            ax.set_ylabel(y_name[y_axis], rotation=0, labelpad=20, ha='right', va='center', fontsize=24)
        if j == 0:
            ax.set_title(X_axis, fontsize=24)
        if i == 2 and j == 0:
            handles, labels = ax.get_legend_handles_labels()

            labels[0] = "PsyPFN"

            handles = handles[::-1]
            labels = labels[::-1]

            ax.legend(
                handles,
                labels,
                frameon=False,
                fontsize=22,
                bbox_to_anchor=(0.4, 1),
                loc='upper left'
            )
        if j == 0:
            ax.axhline(y=0, color='red', linewidth=1, linestyle='-')



        # 去掉上右边框
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(True)
        ax.spines['left'].set_visible(True)

plt.tight_layout()
plt.savefig('./analysis_of_all.pdf', format='pdf')

plt.show()
exit(0)


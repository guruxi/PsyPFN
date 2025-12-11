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

X_axis = "ratio"
y_axises = ['mean_diff', 'std_diff', 'ks_stat', 'w_dist']
y_name = {
    "mean_diff": "Mean Difference",
    "std_diff": "Std Difference",
    "ks_stat": "KS Statistic",
    "w_dist": "Wasserstein Distance"
}

summary_ks = df.groupby([X_axis, "method"]).agg({
    "ks_stat": "mean",
    "ks_p": "mean",
    "t_stat": "mean",
    "t_p": "mean",
    "mean_diff": "mean",
    "std_diff": "mean",
    "w_dist": "mean"
}).reset_index()

# pd.set_option('display.max_rows', None)
# (summary_ks)
rcParams['font.family'] = 'Cambria'
rcParams['font.size'] = 16

plt.figure(figsize=(9,9))

df_psy = summary_ks[summary_ks["method"]=="PsyPFN-SYN"]
df_tab = summary_ks[summary_ks["method"]=="TabPFN"]



for i in range(len(y_axises)):
    y_axis = y_axises[i]
    plt.subplot(2, 2, i + 1)
    ax = plt.subplot(2, 2, i + 1)
    plt.plot(df_psy[X_axis], df_psy[y_axis], marker="o", label="PsyPFN-SYN")
    plt.plot(df_tab[X_axis], df_tab[y_axis], marker="s", label="TabPFN")
    for x, y, p in zip(df_psy[X_axis], df_psy[y_axis], df_psy["t_p"]):
        if p < 0.05:
            plt.text(x, y + 0.01, "*", ha="center", color="red", fontsize=12)
    for x, y, p in zip(df_tab[X_axis], df_tab[y_axis], df_tab["t_p"]):
        if p < 0.05:
            plt.text(x, y + 0.01, "*", ha="center", color="red", fontsize=12)

    plt.title(y_name[y_axis])
    if i >= 2:
        plt.xlabel(X_axis)
    if i == 1:
        plt.legend(frameon=False, fontsize=16)
    if i == 0:
        plt.axhline(y=0, color='red', linewidth=1, linestyle='-')


    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(True)   # X轴
    ax.spines['left'].set_visible(True)     # Y轴

plt.tight_layout()
plt.savefig('./analysis_of_' + X_axis + '.pdf', format='pdf')

plt.show()
exit(0)


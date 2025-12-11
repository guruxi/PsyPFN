import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("white")

from matplotlib import rcParams
rcParams['font.family'] = 'Cambria'
rcParams['font.size'] = 14

# ===== 手动给定 MSE 数据 =====
# Lu2025_evaluation
dftab = pd.read_csv('../Lu2025_evaluation/lu2025_results/results_2.1_fewshot.csv')
dftab_syn = pd.read_csv('../Lu2025_evaluation/lu2025_results/results_3.2_fewshot.csv')

dftab['subsample_rate'] = dftab['subsample_rate'] / 10
dftab_syn['subsample_rate'] = dftab_syn['subsample_rate'] / 10

dfs = [dftab, dftab_syn]
df_names = ['TabPFN', 'PsyPFN']
df = []
for dfi, model in zip(dfs, df_names):
    dfi['model_name'] = model
    df.append(dfi)
df = pd.concat(df, ignore_index=True)



dftab = pd.read_csv('../Lu2025_evaluation/lu2025_results/results_2.1.csv')
dftab_syn = pd.read_csv('../Lu2025_evaluation/lu2025_results/results_3.2.csv')


dfs = [dftab, dftab_syn]
df_names = ['TabPFN', 'PsyPFN']
df2 = []
for dfi, model in zip(dfs, df_names):
    dfi['model_name'] = model
    df2.append(dfi)
df2 = pd.concat(df2, ignore_index=True)

palette = {
    "PsyPFN": "#756AB6",
    "TabPFN": "#E0AED0",
}

# ===== 左右两个子图 =====
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

for i in range(2):
    ax = axes[i]
    if i == 0:
        sns.lineplot(
            data=df,
            x="subsample_rate",
            y="MSE",
            hue="model_name",
            # ci=None,
            ax=ax,
            palette=palette,
            errorbar='se',
        )
        ax.set_xlabel("Ratio")
        ax.set_title("a", fontweight="bold", fontsize=18, x=-0.05)
    else:
        sns.lineplot(
            data=df2,
            x="subsample_rate",
            y="MSE",
            hue="model_name",
            # ci=None,
            ax=ax,
            palette=palette,
            errorbar='se',
        )
        ax.set_xlabel("Ratio")
        ax.set_title("b", fontweight="bold", fontsize=18, x=-0.05)

    ax.set_ylabel("MSE")

    ax.tick_params(axis='x', which='both', bottom=True, top=False)
    ax.tick_params(axis='y', which='both', left=True, right=False)

    sns.despine(ax=ax, top=True, right=True)

# 去掉右边子图的 y 轴刻度和标签
axes[1].set_ylabel("")
axes[1].tick_params(labelleft=False)

# 调整图例（放在右上角整幅图外）
handles, labels = axes[0].get_legend_handles_labels()
new_order = [0, 1]
handles = [handles[i] for i in new_order]
labels = [labels[i] for i in new_order]
for ax in axes:
    ax.legend().remove()



fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(1, 0.92), fontsize=14, frameon=False)

plt.tight_layout()
plt.savefig('./figs/8_lu2025_fewshot_both_kfold.pdf', format='pdf')
plt.show()

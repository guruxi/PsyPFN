import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("white")  # 或者 sns.set_theme(style="white")

from matplotlib import rcParams
from matplotlib.font_manager import FontProperties

# 设置全局字体为 Cambria
rcParams['font.family'] = 'Cambria'
rcParams['font.size'] = 18


dftab = pd.read_csv('../all_results/baseline_2_1_tabpfn_nobeast.csv')

dftab_syn = pd.read_csv('../all_results/baseline_3_2_tabpfn_syn_advanced_nobeast.csv')

dfmoe_syn = pd.read_csv('../all_results/baseline_3_3_tabpfn_moe_naive_syn_advanced_2_nobeast_PosAndNeg2.csv')


hab22_path = '../all_results/baseline_3_1_tabpfn_hab22_nobeast.csv'
hab22l_path = '../all_results/baseline_3_1_tabpfn_hab22_larger_nobeast.csv'
dfhab = pd.read_csv(hab22_path)
df_habl = pd.read_csv(hab22l_path)

include_ml = True

df = []

dfs = [dftab, dfhab, dftab_syn, df_habl]
df_names = ['TabPFN', 'PsyPFN-Human', 'PsyPFN', 'PsyPFN-Human-L']

for dfi, model in zip(dfs, df_names):
    dfi['model_name'] = model
    dfi['subsample_rate'] = dfi['subsample_rate'] / 0.9
    df.append(dfi)

df = pd.concat(df, ignore_index=True)

df['content'] = df.subj.apply(lambda x: x.split('_')[0])

df = df[df['content'] == 'Pachur17']


plot_df = df

# Step 1: 计算每个模型的整体 MSE 平均值
'''

'''

palette = {
    "PsyPFN": "#756AB6",
    "TabPFN": "#E0AED0",
    'PsyPFN-Human':"#FF0000",
    'PsyPFN-Human-L':"#FF0000",
}


g = sns.FacetGrid(
    data=plot_df,
    col="content",
    col_wrap=1,
    height=4,
    hue='model_name',
    palette=palette,
    aspect=0.9,
    sharex=False,
)

g.map_dataframe(
    sns.lineplot,
    x="subsample_rate",
    y="MSE",
    errorbar='se',
)

# 手动修改虚线
for ax in g.axes.flatten():
    for line, name in zip(ax.lines, ax.get_legend_handles_labels()[1]):
        if name == "PsyPFN-Human-L":
            line.set_linestyle("--")


# 调整图例
g.add_legend()
handles, labels = g.axes[0].get_legend_handles_labels()
new_order = [0, 2, 1, 3]
handles = [handles[i] for i in new_order]
labels = [labels[i] for i in new_order]
g._legend.remove()
g.fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(1, 0.92), fontsize=20, frameon=False)
g.fig.set_size_inches(12, 6)

g.set_titles("")
g.set_axis_labels(x_var="Ratio", fontsize=24)
g.set_ylabels("MSE", fontsize=24)
# g.set_axis_labels(x_var="MSE", y_var="Models")
# 调整整体标题和排版
# plt.subplots_adjust(top=0.92)
# g.fig.suptitle("Evaluation on the Full HAB22 Dataset (100% Training Set)", fontsize=16)
'''

'''
for ax in g.axes.flat:
    ax.tick_params(axis='x', which='both', bottom=True, top=False)
    ax.tick_params(axis='y', which='both', left=True, right=False)


plt.tight_layout()
plt.savefig('./figs/6_all_ratio_only_tabpfn_pachur_larger.pdf', format='pdf')
plt.show()

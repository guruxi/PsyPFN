"""
Fewshot
2.1: [0.240527, 0.195731, 0.170883, 0.156190, 0.145711, 0.138259, 0.133635, 0.130286, 0.128488, 0.126315]
3.1: [0.215307, 0.168001, 0.149270, 0.141127, 0.134895, 0.129907, 0.126786, 0.124303, 0.122511, 0.121729]
3.2: [0.217747, 0.168340, 0.149046, 0.140430, 0.134022, 0.129321, 0.126248, 0.123778, 0.122082, 0.121242]


Not Fewshot
2.1: [0.126315, 0.114896, 0.111401, 0.109928, 0.108304, 0.107144, 0.105986, 0.105186, 0.104742, 0.104322]
3.1: [0.121729, 0.114441, 0.112220, 0.111125, 0.110223, 0.109313, 0.108625, 0.108027, 0.107603, 0.107358]
3.2: [0.121242, 0.113828, 0.111635, 0.110578, 0.109729, 0.108827, 0.108134, 0.107620, 0.107236, 0.107001]
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("white")  # 或者 sns.set_theme(style="white")

from matplotlib import rcParams
from matplotlib.font_manager import FontProperties

# 设置全局字体为 Cambria
rcParams['font.family'] = 'Cambria'
rcParams['font.size'] = 14

# ===== 手动给定 MSE 数据 =====
subsample_rates = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

mse_tabpfn = [0.240527, 0.195731, 0.170883, 0.156190, 0.145711, 0.138259, 0.133635, 0.130286, 0.128488, 0.126315]
mse_syn    = [0.215307, 0.168001, 0.149270, 0.141127, 0.134895, 0.129907, 0.126786, 0.124303, 0.122511, 0.121729]
mse_moe    = [0.217747, 0.168340, 0.149046, 0.140430, 0.134022, 0.129321, 0.126248, 0.123778, 0.122082, 0.121242]

# ===== 构造模拟 DataFrame，替代 CSV =====
dftab = pd.DataFrame({"subsample_rate": subsample_rates, "MSE": mse_tabpfn, "subj": ["Pachur17_1"]*len(subsample_rates)})
dftab_syn = pd.DataFrame({"subsample_rate": subsample_rates, "MSE": mse_syn, "subj": ["Pachur17_1"]*len(subsample_rates)})
dfmoe_syn = pd.DataFrame({"subsample_rate": subsample_rates, "MSE": mse_moe, "subj": ["Pachur17_1"]*len(subsample_rates)})

include_ml = True
df = []

dfs = [dftab, dftab_syn, dfmoe_syn]
df_names = ['TabPFN', 'PsyPFN-SYN', 'PsyPFN-MoE']

# ===== 原始合并逻辑不变 =====
for dfi, model in zip(dfs, df_names):
    dfi['model_name'] = model
    dfi['subsample_rate'] = dfi['subsample_rate']   # 保留原来的归一化逻辑
    df.append(dfi)

df = pd.concat(df, ignore_index=True)
df['content'] = df.subj.apply(lambda x: x.split('_')[0])
df = df[df['content'] == 'Pachur17']
plot_df = df

# ===== 配色方案 =====
palette = {
    "PsyPFN-MoE": "#756AB6",
    "TabPFN": "#E0AED0",
    "PsyPFN-SYN": "#008B8B",
}
default_palette = sns.color_palette(n_colors=4)
palette = dict(zip(palette, default_palette))
palette['PsyPFN-MoE'] = '#756AB6'

# ===== FacetGrid 绘图 =====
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
    ci=None,
)

# 调整图例
g.add_legend()
handles, labels = g.axes[0].get_legend_handles_labels()
new_order = [0, 1, 2]
handles = [handles[i] for i in new_order]
labels = [labels[i] for i in new_order]
g._legend.remove()
g.fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(1, 0.92), fontsize=14, frameon=False)

g.set_titles("")
g.set_axis_labels(x_var="Ratio")

plt.tight_layout()
plt.savefig('./figs/8_lu2025_fewshot_kfold.pdf', format='pdf')
plt.show()
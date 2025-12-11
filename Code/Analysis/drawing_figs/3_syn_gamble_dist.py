from pyreadr import pyreadr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import ConvexHull
from sklearn.manifold import TSNE
import matplotlib.patches as mpatches
import matplotlib
matplotlib.use('TkAgg')

plt.rcParams['font.family'] = 'Cambria'

def load_rdata(dataset_root):
    result = pyreadr.read_r(dataset_root)
    data = result['mmm']
    return data

def load_csv(dataset_root):
    return pd.read_csv(dataset_root)

# 文件路径
hab22_path = '../../../Dataset/HAB22_indiv/Individuals R1 data.RData'
lu2025_path = '../Lu2025_evaluation/lu2025_utils/study2_binary_data_add_feats.csv'
psy2025_path = '../Psy2025_evaluation/dataset/formal_Psy2025/all_dataset/dataset_add_feats.csv'

dataset_path = '../../../Code/PsyPFN/data_synthesizing/synthesized_datasets/subj_pred_dataset_300_CPC-18_0.1_1_8_True_False_True_False_2000_2_0.5_ratio_50_pool.csv'
mixed_dataset_path = '../../../Code/PsyPFN/data_synthesizing/synthesized_datasets/Lu_subj_pred_dataset_300_CPC-18_0.1_1_8_True_False_True_False_2000_2_0.5_ratio_5_pool.csv'

dataset_path = '../../../Code/PsyPFN/data_synthesizing/synthesized_datasets/subj_pred_dataset_300_CPC-18_0.1_1_8_True_False_True_False_2000_2_0.5_ratio_50_pool.csv'
dataset_path2 = '../../../Code/PsyPFN\data_synthesizing/formal_datasets/subj_pred_dataset_300_CPC-18_0.1_1_8_True_False_True_False_2000_1_0.5_ratio_25_pool_naive.csv'

mixed_dataset_path = '../../../Code/PsyPFN/data_synthesizing/synthesized_datasets/Lu_subj_pred_dataset_300_CPC-18_0.1_1_8_True_False_True_False_2000_2_0.5_ratio_5_pool.csv'
# 读取 HAB22 (RData)
df_hab22 = load_rdata(hab22_path)
df_hab22['group'] = 'HAB22'
df_lu2025 = pd.read_csv(lu2025_path)
df_lu2025['group'] = 'Lu2025'
df_psy2025 = pd.read_csv(psy2025_path)
df_psy2025['group'] = 'Psy2025'

# 读取 CSV 两个数据集，并打上特殊 group
df_dataset = load_csv(dataset_path)
df_dataset2 = load_csv(dataset_path2)
df_dataset = pd.concat([df_dataset, df_dataset2])
df_dataset['group'] = "Unstructured"

df_mixed = load_csv(mixed_dataset_path)
df_mixed['group'] = "Structured"

# 六元组特征
features_6tuple = ['Ha', 'pHa', 'La', 'Hb', 'pHb', 'Lb']

# 对 HAB22：每个 group 内去重
all_unique_rows = []
for group in df_hab22['group'].unique():
    group_df = df_hab22[df_hab22['group'] == group]
    unique_6tuples = group_df[features_6tuple].drop_duplicates()
    unique_6tuples['group'] = group
    all_unique_rows.append(unique_6tuples)

for group in df_lu2025['group'].unique():
    group_df = df_lu2025[df_lu2025['group'] == group]
    unique_6tuples = group_df[features_6tuple].drop_duplicates()
    unique_6tuples['group'] = group
    all_unique_rows.append(unique_6tuples)

for group in df_psy2025['group'].unique():
    group_df = df_psy2025[df_psy2025['group'] == group]
    unique_6tuples = group_df[features_6tuple].drop_duplicates()
    unique_6tuples['group'] = group
    all_unique_rows.append(unique_6tuples)

# 对 Dataset 和 MixedDataset：直接去重
for df_special in [df_dataset, df_mixed]:
    unique_6tuples = df_special[features_6tuple].drop_duplicates()
    unique_6tuples['group'] = df_special['group'].iloc[0]
    all_unique_rows.append(unique_6tuples)

# 合并
tsne_input_df = pd.concat(all_unique_rows, ignore_index=True)

# T-SNE
X = tsne_input_df[features_6tuple].values
groups_for_points = tsne_input_df['group'].values

tsne = TSNE(n_components=2, random_state=42, perplexity=8)
X_embedded = tsne.fit_transform(X)

tsne_df = pd.DataFrame({
    'TSNE1': X_embedded[:, 0],
    'TSNE2': X_embedded[:, 1],
    'group': groups_for_points
})

# 调色盘
groups = tsne_df['group'].unique()
default_palette = sns.color_palette(n_colors=len(groups))
palette = dict(zip(groups, default_palette))

show_actual_point = False

# HAB22 groups → alpha=0.5
hab22_groups = set(df_hab22['group'].unique())
hab22_groups = ["Psy2025", "HAB22", "Lu2025", ]
special_groups = {"Unstructured", "Structured"}

palette['Unstructured'] = '#E0AED0'
palette['Structured'] = '#756AB6'
# palette['Unstructured'] = '#F08A5D'  # 鲜亮橙色，突出主体
# palette['Structured']   = '#4A69BD'  # 深蓝色，低调衬托
palette['Psy2025'] = '#cccccc'
palette['Lu2025'] = '#b266b2'
# 绘图

if True:
    plt.figure(figsize=(8, 6))
    ax = plt.gca()

    legend_handles = []

    for g in groups:
        subset = tsne_df[tsne_df['group'] == g]

        if g in hab22_groups:
            # HAB22 → 散点
            sns.scatterplot(
                data=subset,
                x="TSNE1",
                y="TSNE2",
                label=g,
                color=palette.get(g, None),
                s=20,
                alpha=0.5,
                ax=ax,
                zorder=2 if g != 'Psy2025' else 1
            )
        else:
            sns.kdeplot(
                data=subset,
                x="TSNE1",
                y="TSNE2",
                fill=True,
                alpha=0.25,
                color=palette.get(g, None),
                linewidth=0,  # 不要锐利的边界线
                label=g,
                ax=ax,
                bw_adjust = 2
            )
            legend_handles.append(
                mpatches.Patch(color=palette.get(g, None), alpha=0.25, label=g)
            )

    # 把自动 legend + 代理 legend 合并
    handles, labels = ax.get_legend_handles_labels()
    handles.extend(legend_handles)
    labels.extend([h.get_label() for h in legend_handles])

    plt.legend(handles, labels, title='', fontsize=14, title_fontsize=14, frameon=False, loc='lower left')
    # plt.legend().set_visible(False)
    plt.xlabel('')
    plt.ylabel('')
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.savefig('./figs/3_syn_gamble_dist_hull_add_legend.pdf', format='pdf')
    plt.show()
from pyreadr import pyreadr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import math

# #FFE5E5 #E0AED0 #AC87C5 #756AB6
plt.rcParams['font.family'] = 'Cambria'

data_std = 2
dataset_path = '../../../Code/PsyPFN/data_synthesizing/synthesized_datasets/subj_pred_dataset_300_CPC-18_0.1_1_8_True_False_True_False_2000_' + str(data_std) + '_0.5_ratio_50.csv'
heu_path = '../../../Code/PsyPFN/data_synthesizing/formal_datasets/subj_pred_dataset_300_CPC-18_0.1_1_8_True_False_True_False_2000_1_0.5_ratio_25_naive.csv'

mixed_dataset_path = '../../../Code/PsyPFN/data_synthesizing/synthesized_datasets/Lu_subj_pred_dataset_300_CPC-18_0.1_1_8_True_False_True_False_2000_2_0.5_ratio_5.csv'

df_syn = pd.read_csv(dataset_path)
df_syn2 = pd.read_csv(heu_path)
df_syn = pd.concat([df_syn, df_syn2])
df_mix = pd.read_csv(mixed_dataset_path)


ncols = 2
nrows = 1
fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
axes = axes.flatten()

for i, df in enumerate([df_syn, df_mix]):
    group_df = df

    # 计算每个 subj 的 choice 均值
    mean_choice = group_df.groupby('subj')['choice'].mean().reset_index()

    # 使用 Seaborn 绘制直方图，横轴范围 0-1
    sns.histplot(
        mean_choice['choice'],
        bins=50,
        color='#AC87C5',
        edgecolor='black',
        binrange=(0,1),
        ax=axes[i]
    )
    if i == 0:
        axes[i].set_title('Unstructured Dataset', fontsize=16)
    else:
        axes[i].set_title('Structured Dataset', fontsize=16)
    axes[i].set_xlabel('Mean Choice', fontsize=16)
    if i == 1:
        axes[i].set_ylabel('', fontsize=16)
    else:
        axes[i].set_ylabel('Frequency', fontsize=16)

# 对多余的空子图进行隐藏
for j in range(2, nrows * ncols):
    axes[j].axis('off')

plt.tight_layout()

plt.savefig('./figs/3_syn_choice_dist.pdf', format='pdf')  # 保存为 PDF
plt.show()

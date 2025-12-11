from collections import Counter

import pandas as pd
import ast
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from pyreadr import pyreadr
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib import rcParams
from matplotlib.font_manager import FontProperties
import warnings
warnings.filterwarnings('ignore')


from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from scipy.stats import entropy

def compute_cluster_quality(X_embedded, n_clusters=5):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42).fit(X_embedded)
    labels = kmeans.labels_
    score = silhouette_score(X_embedded, labels)
    return score

def compute_nmi(X_embedded, true_labels, n_clusters=5):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42).fit(X_embedded)
    labels = kmeans.labels_
    nmi = normalized_mutual_info_score(true_labels, labels)
    return nmi

def compute_ari(X_embedded, true_labels, n_clusters=5):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42).fit(X_embedded)
    labels = kmeans.labels_
    ari = adjusted_rand_score(true_labels, labels)
    return ari

def compute_entropy(X_embedded, true_labels, n_clusters=5):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42).fit(X_embedded)
    labels = kmeans.labels_
    N = len(true_labels)
    entropy = 0.0
    for k in range(n_clusters):
        idx = np.where(labels == k)[0]
        if len(idx) == 0:
            continue
        cluster_true = np.array(true_labels)[idx]
        counter = Counter(cluster_true)
        probs = np.array(list(counter.values())) / len(idx)
        H_k = -np.sum(probs * np.log(probs + 1e-12))
        entropy += (len(idx) / N) * H_k
    return entropy


# 设置全局字体为 Cambria
rcParams['font.family'] = 'Cambria'
rcParams['font.size'] = 18



data_path = '../result_analysis/tmp_naive_nobeast_advanced_PosAndNeg2_AllLayer.csv'

df = pd.read_csv(data_path)


df = df.sort_values(by=['subj', 'subsample_rate', 'level_2', 'layer'])
def concat_norm_moe_ids(group):
    big_array = []
    for item in group['norm_moe_id']:
        item = ast.literal_eval(item)
        big_array.extend(list(item.values()))

    return pd.Series({
        'norm_moe_id': big_array
    })

df = df.groupby(['subj', 'subsample_rate', 'level_2']).apply(concat_norm_moe_ids).reset_index()



df['subj_prefix'] = df['subj'].str.split('_').str[0]
df_045 = df[df['subsample_rate'] == 0.9]
df_045_top1 = df_045[df_045['level_2'] == 'top1']
df_045_top2 = df_045[df_045['level_2'] == 'top2']


dataset_path = '../../../Dataset/HAB22_indiv/Individuals R1 data.RData'
result = pyreadr.read_r(dataset_path)
mmm = result['mmm']

choice_mean = mmm.groupby('subj_id')['choice'].mean().reset_index()
choice_mean.rename(columns={'choice': 'choice_rate'}, inplace=True)

# 将平均值合并到 df_045_top1
df_045_top1 = df_045_top1.merge(choice_mean, left_on='subj', right_on='subj_id', how='left')
df_045_top2 = df_045_top2.merge(choice_mean, left_on='subj', right_on='subj_id', how='left')

def compute_task_sign(sub_df):
    # 取 Ha, Hb, La, Lb 的值
    values = sub_df[['Ha', 'Hb', 'La', 'Lb']].values.flatten()
    if all(v >= 0 for v in values):
        return 'All Pos'
    elif all(v <= 0 for v in values):
        return 'All Neg'
    else:
        return 'Pos and Neg'

task_sign_df = mmm.groupby('subj_id').apply(compute_task_sign).reset_index()
task_sign_df.columns = ['subj_id', 'task_sign']
df_045_top1 = df_045_top1.merge(task_sign_df, left_on='subj', right_on='subj_id', how='left')
df_045_top2 = df_045_top2.merge(task_sign_df, left_on='subj', right_on='subj_id', how='left')

# --- hue 配置 ---
hue_cols = ['subj_prefix', 'task_sign']
hue_dict = {
    "subj_prefix": "Context",
    "task_sign": "Sign of Gambles",
}



no_sign = False
if no_sign:
    hue_cols = ['subj_prefix']
    hue_dict = {
        "subj_prefix": "Context",
    }
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

else:
    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    fig.subplots_adjust(wspace=0.3)


for row, (df, ds_name) in enumerate([(df_045_top1, "Top2@1"), (df_045_top2, "Top2@2")]):
    # 每个 dataset 计算 TSNE
    X = np.array([d for d in df['norm_moe_id']])
    tsne = TSNE(n_components=2, random_state=42)
    X_embedded = tsne.fit_transform(X)

    for i, col in enumerate(hue_cols):
        ax = axes[i, row]

        if col == 'subj_prefix':
            groups = df['subj_prefix'].unique()
            default_palette = sns.color_palette(n_colors=len(groups))
            palette = dict(zip(groups, default_palette))
            palette['Stewart15'] = '#756AB6'
            palette['Rieskamp'] = '#008B8B'

            hue = df[col]
            sns.scatterplot(
                x=X_embedded[:, 0],
                y=X_embedded[:, 1],
                hue=hue,
                s=20,
                palette=palette,
                ax=ax,
            )

        elif col == 'task_sign':
            groups = df['task_sign'].unique()
            default_palette = sns.color_palette(n_colors=len(groups))
            palette = dict(zip(groups, default_palette))

            hue = df[col]
            sns.scatterplot(
                x=X_embedded[:, 0],
                y=X_embedded[:, 1],
                hue=hue,
                s=20,
                palette=palette,
                ax=ax,
            )

        else:  # 连续数值 hue
            colors = ["#E6E6FA", "#756AB6", "#000000"]  # 白 → 浅紫 → 黑
            cmap = LinearSegmentedColormap.from_list("custom_purple", colors)
            hue = df[col]
            sns.scatterplot(
                x=X_embedded[:, 0],
                y=X_embedded[:, 1],
                hue=hue,
                s=20,
                palette=cmap,
                ax=ax,
            )
        if ds_name == 'Top2@1':
            loc = "upper left"
        else:
            if no_sign:
                loc = 'lower left'
            else:
                loc = "upper left"

        ax.set_title(f"{ds_name} - Group by {hue_dict[col]}", fontsize=18)
        if col == 'subj_prefix':
            ax.legend(loc=loc, fontsize=10, frameon=False)
        else:
            ax.legend(loc=loc, fontsize=12, frameon=False)

        ax.yaxis.set_major_locator(plt.MultipleLocator(20))

        subset_df = df[df['subj_prefix'].isin(['Stewart16'])]
        X_subset = X_embedded[subset_df.index]

        # score1 = compute_cluster_quality(X_embedded, n_clusters=7)
        # score2 = compute_cluster_quality(X_subset, n_clusters=5)
        # score3 = compute_cluster_quality(X_embedded, n_clusters=2)
        # print(f"{ds_name} Silhouette Score: {score1:.3f} {score2:.3f} {score3:.3f}")

        score1 = compute_cluster_quality(X_embedded, n_clusters=7)
        print(f"{ds_name} Silhouette Score: {score1:.3f}")

        nmi1 = compute_nmi(X_embedded, df['subj_prefix'], n_clusters=7)
        # nmi2 = compute_nmi(X_subset, subset_df['choice_rate'], n_clusters=5)
        nmi3 = compute_nmi(X_embedded, df['task_sign'], n_clusters=2)
        print(f"{ds_name} NMI : {nmi1:.3f} {nmi3:.3f}")

        ari1 = compute_ari(X_embedded, df['subj_prefix'], n_clusters=7)
        # ari2 = compute_ari(X_subset, subset_df['choice_rate'], n_clusters=5)
        ari3 = compute_ari(X_embedded, df['task_sign'], n_clusters=2)
        print(f"{ds_name} ARI : {ari1:.3f} {ari3:.3f}")

        entropy1 = compute_entropy(X_embedded, df['subj_prefix'], n_clusters=7)
        # entropy2 = compute_entropy(X_subset, subset_df['choice_rate'], n_clusters=5)
        entropy3 = compute_entropy(X_embedded, df['task_sign'], n_clusters=2)

        print(f"{ds_name} Entropy : {entropy1:.3f} {entropy3:.3f}")

        # df['entropy'] = df['norm_moe_id'].apply(lambda x: entropy(x))
        # print(df.groupby('level_2')['entropy'].mean())

plt.tight_layout()
plt.savefig('./figs/7_moe_analysis_top1_top2_AllLayer.pdf')
plt.show()


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D

sns.set_style("white")

from matplotlib import rcParams
rcParams['font.family'] = 'Cambria'
rcParams['font.size'] = 18

# ===== 手动给定 MSE 数据 =====

dftab = pd.read_csv('../Lu2025_evaluation/lu2025_results/results_2.1_fewshot.csv')
dftab_syn = pd.read_csv('../Lu2025_evaluation/lu2025_results/results_3.2_fewshot.csv')

xgb_path = '../Lu2025_evaluation/lu2025_results/Lu2025_2.3_ML_xgboost_fewshot_all.csv'
lgb_path = '../Lu2025_evaluation/lu2025_results/Lu2025_2.3_ML_lightgbm_fewshot_all.csv'
catgb_path = '../Lu2025_evaluation/lu2025_results/Lu2025_2.3_ML_catboost_fewshot_all.csv'
df_xgb = pd.read_csv(xgb_path)
df_lgb = pd.read_csv(lgb_path)
df_catgb = pd.read_csv(catgb_path)
beastgb_path = '../Lu2025_evaluation/lu2025_results/Lu2025_2.3_ML_xgboost_fewshot_all_beastgb.csv'
beastlgb_path = '../Lu2025_evaluation/lu2025_results/Lu2025_2.3_ML_lightgbm_fewshot_all_beastgb.csv'
beastcatgb_path = '../Lu2025_evaluation/lu2025_results/Lu2025_2.3_ML_catboost_fewshot_all_beastgb.csv'
df_beastgb = pd.read_csv(beastgb_path)
df_beastlgbm = pd.read_csv(beastlgb_path)
df_beastcatgb = pd.read_csv(beastcatgb_path)


dftab['subsample_rate'] = dftab['subsample_rate'] / 10
dftab_syn['subsample_rate'] = dftab_syn['subsample_rate'] / 10
for df in [df_xgb, df_lgb, df_catgb, df_beastgb, df_beastlgbm, df_beastcatgb]:
    df['subsample_rate'] = df['subsample_rate'] / 10

df = []
dfs = [dftab_syn, df_catgb, df_lgb, df_xgb, df_beastgb, df_beastlgbm, df_beastcatgb]
df_names = ['PsyPFN', 'CatBoost', 'LightGBM', 'XGBoost', 'Beast-XGBoost', 'Beast-LightGBM', 'Beast-CatBoost']
for dfi, model in zip(dfs, df_names):
    if model in ['XGBoost', 'LightGBM', 'CatBoost', 'Beast-XGBoost', 'Beast-LightGBM', 'Beast-CatBoost', 'Beast-PFN']:
        dfi['model_name'] = model
        dfi['Group'] = 'Other Models'

    else:
        dfi['model_name'] = model
        dfi['Group'] = model
    df.append(dfi)

df = pd.concat(df, ignore_index=True)


overall = df.copy()        # 取所有 content 的样本
overall["content"] = "Overall"  # 改 content 为 Overall

plot_df = pd.concat([overall], ignore_index=True)

dftab = pd.read_csv('../Lu2025_evaluation/lu2025_results/results_2.1.csv')
dftab_syn = pd.read_csv('../Lu2025_evaluation/lu2025_results/results_3.2.csv')

xgb_path = '../Lu2025_evaluation/lu2025_results/Lu2025_2.3_ML_xgboost_all.csv'
lgb_path = '../Lu2025_evaluation/lu2025_results/Lu2025_2.3_ML_lightgbm_all.csv'
catgb_path = '../Lu2025_evaluation/lu2025_results/Lu2025_2.3_ML_catboost_all.csv'
df_xgb = pd.read_csv(xgb_path)
df_lgb = pd.read_csv(lgb_path)
df_catgb = pd.read_csv(catgb_path)
beastgb_path = '../Lu2025_evaluation/lu2025_results/Lu2025_2.3_ML_xgboost_all_beastgb.csv'
beastlgb_path = '../Lu2025_evaluation/lu2025_results/Lu2025_2.3_ML_lightgbm_all_beastgb.csv'
beastcatgb_path = '../Lu2025_evaluation/lu2025_results/Lu2025_2.3_ML_catboost_all_beastgb.csv'
df_beastgb = pd.read_csv(beastgb_path)
df_beastlgbm = pd.read_csv(beastlgb_path)
df_beastcatgb = pd.read_csv(beastcatgb_path)

dfs = [dftab_syn, df_catgb, df_lgb, df_xgb, df_beastgb, df_beastlgbm, df_beastcatgb]
df_names = ['PsyPFN', 'CatBoost', 'LightGBM', 'XGBoost', 'Beast-XGBoost', 'Beast-LightGBM', 'Beast-CatBoost']
df2 = []
for dfi, model in zip(dfs, df_names):
    if model in ['XGBoost', 'LightGBM', 'CatBoost', 'Beast-XGBoost', 'Beast-LightGBM', 'Beast-CatBoost', 'Beast-PFN']:
        dfi['model_name'] = model
        dfi['Group'] = 'Other Models'

    else:
        dfi['model_name'] = model
        dfi['Group'] = model
    df2.append(dfi)

df2 = pd.concat(df2, ignore_index=True)

colors = {
    "XGBoost": "#AEB4D1",
    "LightGBM": "#C4D1A1",
    "CatBoost": "#F4C95A",
    "PFN": '#CC8FBC',
}

# ===== 左右两个子图 =====
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
hue_order = [
    'PsyPFN',
    'XGBoost', 'LightGBM', 'CatBoost',
    'Beast-XGBoost', 'Beast-LightGBM', 'Beast-CatBoost'
]
for i in range(2):
    ax = axes[i]
    current_df = plot_df if i == 0 else df2

    # 绘图时关闭自动图例，避免颜色混乱
    sns.lineplot(
        data=current_df,
        x="subsample_rate",
        y="MSE",
        hue="model_name",
        hue_order=hue_order,
        ci=None,
        legend=False,  # 关键：不依赖 seaborn 自动着色
        ax=ax,
    )

    # ===== 仅修改的部分：手动着色 =====
    # 获取当前 ax 中所有线条（顺序应与 hue_order 一致）
    lines = ax.get_lines()
    models_in_order = hue_order  # 与绘图顺序一致

    for line, model in zip(lines, models_in_order):
        # 跳过在当前图中不存在的模型（避免错误）
        if model not in current_df['model_name'].unique():
            continue

        if model in ['XGBoost', 'LightGBM', 'CatBoost']:
            line.set_color(colors[model])
            line.set_linestyle('-')
            line.set_linewidth(2)
        elif 'Beast' in model:
            base_model = model.split('-')[-1]
            line.set_color(colors[base_model])
            line.set_linestyle('--')
            line.set_linewidth(2)
        elif model == 'PsyPFN':
            line.set_color('#5D4AA8')
            line.set_linestyle('-')
            line.set_linewidth(2.5)
            line.set_zorder(10)
        elif model == 'TabPFN':
            line.set_color('#CC8FBC')
            line.set_linestyle('-')
            line.set_linewidth(2.5)
            line.set_zorder(10)
        else:
            line.set_color('#111111')
            line.set_linestyle('--')
            line.set_linewidth(2)

    # ===== 原有设置保留 =====
    ax.set_xlabel("Ratio")
    ax.set_ylabel("MSE")
    ax.set_title("Few-shot" if i == 0 else "Full", fontweight="bold", fontsize=24)

    ax.tick_params(axis='x', which='both', bottom=True, top=False)
    ax.tick_params(axis='y', which='both', left=True, right=False)
    sns.despine(ax=ax, top=True, right=True)

# 去掉右边子图的 y 轴刻度和标签
axes[1].set_ylabel("")
axes[1].tick_params(labelleft=False)

# 调整图例（放在右上角整幅图外）

custom_lines = [
    Line2D([0], [0], color='#756AB6', lw=2, label='PsyPFN'),
    Line2D([0], [0], color=(0, 0, 0, 0), lw=0, label=''),  # 空行
    Line2D([0], [0], color=(0, 0, 0, 0), lw=0, label=''),

    Line2D([0], [0], color=colors["XGBoost"], lw=2, label='XGBoost'),
    Line2D([0], [0], color=colors["LightGBM"], lw=2, label='LightGBM'),
    Line2D([0], [0], color=colors["CatBoost"], lw=2, label='CatBoost'),


    Line2D([0], [0], color=colors["XGBoost"], lw=2, linestyle='--', label='Beast-XGB'),
    Line2D([0], [0], color=colors["LightGBM"], lw=2, linestyle='--', label='Beast-LGBM'),
    Line2D([0], [0], color=colors["CatBoost"], lw=2, linestyle='--', label='Beast-CatGB'),
    ]

# 添加图例到整个 figure
fig.legend(
    handles=custom_lines,
    loc='upper center',          # 或 'upper right'
    bbox_to_anchor=(0.8, 0.88),  # 居中放在图上方（推荐）
    ncol=3,                      # 根据你有12项，可设为4列
    fontsize=14,
    frameon=False
)

# 调整布局，防止图例被裁剪

plt.tight_layout(rect=[0, 0, 1, 0.95])  # 为顶部图例留出空间


plt.tight_layout()
plt.savefig('./figs/11_lu2025_beastgb.pdf', format='pdf')
plt.show()

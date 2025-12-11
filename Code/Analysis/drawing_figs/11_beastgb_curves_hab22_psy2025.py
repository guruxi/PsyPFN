import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D

sns.set_style("white")

from matplotlib import rcParams
rcParams['font.family'] = 'Cambria'
rcParams['font.size'] = 18

# ===== 手动给定 MSE 数据 =====

def load_model_results(paths, model_name=None, rate_prefix='_', rate_suffix='.csv'):
    dfs = []
    for path in paths:
        # 自动提取 rate 值，比如 "_0.3.csv" → 0.3
        try:
            rate_str = path.split(rate_prefix)[-1].replace(rate_suffix, '')
            subsample_rate = float(rate_str)
        except Exception:
            subsample_rate = 1.0
            # raise ValueError(f"无法从路径中提取 subsample_rate: {path}")

        df = pd.read_csv(path)
        df['subsample_rate'] = subsample_rate
        if model_name is not None:
            df['model_name'] = model_name
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)

dftab = pd.read_csv('../all_results/baseline_2_1_tabpfn_nobeast.csv')
dftab_syn = pd.read_csv('../all_results/baseline_3_2_tabpfn_syn_advanced_nobeast.csv')

catgb_paths = ['../all_results/baseline_2_3/baseline_2_3_ML_catboost_0.1.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_catboost_0.2.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_catboost_0.3.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_catboost_0.4.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_catboost_0.5.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_catboost_0.6.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_catboost_0.7.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_catboost_0.8.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_catboost_0.9.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_catboost_1.csv']
lgb_paths = ['../all_results/baseline_2_3/baseline_2_3_ML_lightgbm_0.1.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_lightgbm_0.2.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_lightgbm_0.3.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_lightgbm_0.4.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_lightgbm_0.5.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_lightgbm_0.6.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_lightgbm_0.7.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_lightgbm_0.8.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_lightgbm_0.9.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_lightgbm_1.csv']
xgb_paths = ['../all_results/baseline_2_3/baseline_2_3_ML_xgboost_0.1.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_xgboost_0.2.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_xgboost_0.3.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_xgboost_0.4.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_xgboost_0.5.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_xgboost_0.6.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_xgboost_0.7.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_xgboost_0.8.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_xgboost_0.9.csv',
               '../all_results/baseline_2_3/baseline_2_3_ML_xgboost_1.csv']

beastgb_paths = ['../all_results/baseline_2_3_beastgb/baseline_2_3_ML_xgboost_0.1.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_xgboost_0.2.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_xgboost_0.3.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_xgboost_0.4.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_xgboost_0.5.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_xgboost_0.6.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_xgboost_0.7.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_xgboost_0.8.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_xgboost_0.9.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_xgboost_1.0.csv'
             ]

beastlgbm_paths = ['../all_results/baseline_2_3_beastgb/baseline_2_3_ML_lightgbm_0.1.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_lightgbm_0.2.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_lightgbm_0.3.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_lightgbm_0.4.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_lightgbm_0.5.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_lightgbm_0.6.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_lightgbm_0.7.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_lightgbm_0.8.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_lightgbm_0.9.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_lightgbm_1.0.csv'
             ]

beastpfn_path = '../all_results/baseline_2_3_beastgb/baseline_2_1_tabpfn.csv'

beastcatgb_paths = ['../all_results/baseline_2_3_beastgb/baseline_2_3_ML_catboost_0.1.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_catboost_0.2.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_catboost_0.3.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_catboost_0.4.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_catboost_0.5.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_catboost_0.6.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_catboost_0.7.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_catboost_0.8.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_catboost_0.9.csv',
               '../all_results/baseline_2_3_beastgb/baseline_2_3_ML_catboost_1.0.csv'
             ]

df_catgb = load_model_results(catgb_paths)
df_lgb = load_model_results(lgb_paths)
df_xgb = load_model_results(xgb_paths)
df_beastgb = load_model_results(beastgb_paths)
df_beastlgbm = load_model_results(beastlgbm_paths)
df_beastcatgb = load_model_results(beastcatgb_paths)
df_beastpfn = pd.read_csv(beastpfn_path)


dftab['subsample_rate'] = dftab['subsample_rate'] / 0.9
dftab_syn['subsample_rate'] = dftab_syn['subsample_rate'] / 0.9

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

dftab = pd.read_csv('../Psy2025_evaluation/analysis/results/human_study_2.1_kfold.csv')
dftab_syn = pd.read_csv('../Psy2025_evaluation/analysis/results/human_study_3.2_kfold.csv')

xgb_path = '../Psy2025_evaluation/analysis/results/human_study_2.3_ML_xgboost_new.csv'
lgb_path = '../Psy2025_evaluation/analysis/results/human_study_2.3_ML_lightgbm_new.csv'
catgb_path = '../Psy2025_evaluation/analysis/results/human_study_2.3_ML_catboost_new.csv'
df_xgb = pd.read_csv(xgb_path)
df_lgb = pd.read_csv(lgb_path)
df_catgb = pd.read_csv(catgb_path)
beastgb_path = '../Psy2025_evaluation/analysis/results/human_study_2.3_ML_xgboost_new_beastgb.csv'
beastlgb_path = '../Psy2025_evaluation/analysis/results/human_study_2.3_ML_lightgbm_new_beastgb.csv'
beastcatgb_path = '../Psy2025_evaluation/analysis/results/human_study_2.3_ML_catboost_new_beastgb.csv'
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
    ax.set_title("HAB22" if i == 0 else "Psy2025", fontweight="bold", fontsize=24)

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

plt.tight_layout(rect=[0, 0, 1, 0.9])  # 为顶部图例留出空间


plt.tight_layout()
plt.savefig('./figs/11_hab22_psy2025_beastgb.pdf', format='pdf')
plt.show()

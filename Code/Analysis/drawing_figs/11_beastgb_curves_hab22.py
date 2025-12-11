import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("white")  # 或者 sns.set_theme(style="white")

from matplotlib import rcParams
from matplotlib.font_manager import FontProperties

# 设置全局字体为 Cambria
rcParams['font.family'] = 'Cambria'
rcParams['font.size'] = 18

show_tabpfn = True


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

df = []

if show_tabpfn:
    dfs = [dftab, dftab_syn, df_catgb, df_lgb, df_xgb, df_beastgb, df_beastlgbm, df_beastcatgb, df_beastpfn]
    df_names = ['TabPFN', 'PsyPFN', 'CatBoost', 'LightGBM', 'XGBoost', 'Beast-XGBoost', 'Beast-LightGBM', 'Beast-CatBoost', 'Beast-PFN']
else:
    dfs = [dftab_syn, df_catgb, df_lgb, df_xgb, df_beastgb, df_beastlgbm, df_beastcatgb]
    df_names = ['PsyPFN', 'CatBoost', 'LightGBM', 'XGBoost', 'Beast-XGBoost', 'Beast-LightGBM', 'Beast-CatBoost']



for dfi, model in zip(dfs, df_names):
    if model in ['XGBoost', 'LightGBM', 'CatBoost', 'Beast-XGBoost', 'Beast-LightGBM', 'Beast-CatBoost', 'Beast-PFN']:
        dfi['model_name'] = model
        dfi['Group'] = 'Other Models'
        if model == 'Beast-PFN':
            dfi['subsample_rate'] = dfi['subsample_rate'] / 0.9
    else:
        dfi['model_name'] = model
        dfi['Group'] = model
        dfi['subsample_rate'] = dfi['subsample_rate'] / 0.9
    df.append(dfi)

df = pd.concat(df, ignore_index=True)

df['content'] = df.subj.apply(lambda x: x.split('_')[0])

overall = df.copy()        # 取所有 content 的样本
overall["content"] = "Overall"  # 改 content 为 Overall

plot_df = pd.concat([overall], ignore_index=True)




# Step 2: FacetGrid
g = sns.FacetGrid(
    data=plot_df,
    col="content",
    col_wrap=1,
    height=4,
    hue='model_name',
    aspect=0.9,
    sharex=False,
    # sharey=False
)

# Step 3: 保持统一的模型顺序
g.map_dataframe(
    sns.lineplot,
    x="subsample_rate",
    y="MSE",
    ci=None,
)

colors = {
    "XGBoost": "#AEB4D1",
    "LightGBM": "#C4D1A1",
    "CatBoost": "#F4C95A",
    "PFN": '#CC8FBC',
}


for ax in g.axes:
    for line, model in zip(ax.lines, plot_df['model_name'].unique()):
        if model in ['XGBoost', 'LightGBM', 'CatBoost']:
            line.set_color(colors[model])
        elif model.__contains__('Beast'):
            model = model.split('-')[-1]
            line.set_color(colors[model])
            line.set_linestyle('--')
        elif model == 'PsyPFN':
            line.set_color('#5D4AA8')
            line.set_zorder(10)  # 提升层级
            line.set_linewidth(2.5)
        elif model == 'TabPFN':
            line.set_color('#CC8FBC')
            line.set_zorder(10)  # 提升层级
            line.set_linewidth(2.5)
        else:
            line.set_color('#111111')
            line.set_linestyle('--')

# 调整图例
# g.add_legend()
# handles, labels = g.axes[0].get_legend_handles_labels()
# new_order = [0, 1]
# handles = [handles[i] for i in new_order]
# labels = [labels[i] for i in new_order]
# g._legend.remove()
# g.fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(1, 0.95), fontsize=18, frameon=False)

from matplotlib.lines import Line2D

custom_lines = [
    Line2D([0], [0], color='#756AB6', lw=2, label='PsyPFN'),
    Line2D([0], [0], color=(0,0,0,0), lw=0, label=''),
    Line2D([0], [0], color=(0,0,0,0), lw=0, label=''),
    Line2D([0], [0], color=(0,0,0,0), lw=0, label=''),

    Line2D([0], [0], color=colors["XGBoost"], lw=2, label='XGBoost'),
    Line2D([0], [0], color=colors["LightGBM"], lw=2, label='LightGBM'),
    Line2D([0], [0], color=colors["CatBoost"], lw=2, label='CatBoost'),
    Line2D([0], [0], color='#E0AED0', lw=2, label='TabPFN'),

    Line2D([0], [0], color=colors["XGBoost"], lw=2, linestyle='--', label='Beast-XGB'),
    Line2D([0], [0], color=colors["LightGBM"], lw=2, linestyle='--', label='Beast-LGBM'),
    Line2D([0], [0], color=colors["CatBoost"], lw=2, linestyle='--', label='Beast-CatGB'),
    Line2D([0], [0], color='#E0AED0', lw=2, linestyle='--', label='Beast-TabPFN'),
]
if not show_tabpfn:
    custom_lines = [
        Line2D([0], [0], color='#756AB6', lw=2, label='PsyPFN'),
        Line2D([0], [0], color=(0, 0, 0, 0), lw=0, label=''),
        Line2D([0], [0], color=(0, 0, 0, 0), lw=0, label=''),
        Line2D([0], [0], color=colors["XGBoost"], lw=2, label='XGBoost'),
        Line2D([0], [0], color=colors["LightGBM"], lw=2, label='LightGBM'),
        Line2D([0], [0], color=colors["CatBoost"], lw=2, label='CatBoost'),
        Line2D([0], [0], color=colors["XGBoost"], lw=2, linestyle='--', label='Beast-XGB'),
        Line2D([0], [0], color=colors["LightGBM"], lw=2, linestyle='--', label='Beast-LGBM'),
        Line2D([0], [0], color=colors["CatBoost"], lw=2, linestyle='--', label='Beast-CatGB'),
    ]

g.fig.legend(handles=custom_lines, title=None, loc='upper right',
             bbox_to_anchor=(1, 1), fontsize=16, frameon=False,
             ncol=3)

g.fig.set_size_inches(10, 5)

g.set_titles("")
g.set_axis_labels(x_var="Ratio")

for ax in g.axes.flat:
    ax.tick_params(axis='x', which='both', bottom=True, top=False)
    ax.tick_params(axis='y', which='both', left=True, right=False)
# plt.tight_layout(rect=[0, 0, 0.85, 1])
plt.tight_layout()
if show_tabpfn:
    plt.savefig('./figs/11_beastgb_add_tabpfn.pdf', format='pdf')
else:
    plt.savefig('./figs/11_beastgb.pdf', format='pdf')
plt.show()

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("white")  # 或者 sns.set_theme(style="white")

from matplotlib import rcParams
from matplotlib.font_manager import FontProperties

# 设置全局字体为 Cambria
rcParams['font.family'] = 'Cambria'
rcParams['font.size'] = 18

psy_model_dict = {
    "CumulativeProspectTheoryLBWModel": "CPT-LBW",
    "CumulativeProspectTheoryModel": "CPT",
    "CumulativeProspectTheoryPrelecModel": "CPT-Prelec",
    "DualSystemsExpectedUtilityModel": "Dual System-LOB",
    "OddsBasedSubjectiveWeightedUtility": "Odd-based SWU",
    "ProspectTheoryModel": "PT-Edit1",
    "ProspectiveReferenceTheoryModel": "Noisy Retrieval",
    "SubjectiveExpectedUtilityModel": "SEU",
    "TransferOfAttentionExchangeModel": "TAX",
    "VentureTheoryModel": "Venture",
}

# 如果需要单独调节某些字体，可以用 FontProperties
cambria_font = FontProperties(family='Cambria', size=18)  # size 可调


dfpsy = pd.read_csv('../../Psy2025_evaluation/analysis/results/human_study_2.2_Psychological.csv')

dftab = pd.read_csv('../../Psy2025_evaluation/analysis/results/human_study_2.1_kfold.csv')
dftab_syn = pd.read_csv('../../Psy2025_evaluation/analysis/results/human_study_3.2_kfold.csv')
dfmoe_syn = pd.read_csv('../../Psy2025_evaluation/analysis/results/human_study_3.3_kfold.csv')

xgboost_path = '../../Psy2025_evaluation/analysis/results/human_study_2.3_ML_xgboost.csv'
lightgbm_path = '../../Psy2025_evaluation/analysis/results/human_study_2.3_ML_lightgbm.csv'
catboost_path = '../../Psy2025_evaluation/analysis/results/human_study_2.3_ML_catboost.csv'
df_xgb = pd.read_csv(xgboost_path)
df_lgbm = pd.read_csv(lightgbm_path)
df_catgb = pd.read_csv(catboost_path)

# 只保留在 psy_model_dict keys 中的行
dfpsy = dfpsy[dfpsy['model_name'].isin(psy_model_dict.keys())].copy()

# 替换 model_name
dfpsy['model_name'] = dfpsy['model_name'].map(psy_model_dict)

include_ml = True

df = []

if include_ml:
    dfs = [dftab, dfpsy, dftab_syn, df_xgb, df_lgbm, df_catgb]
    df_names = ['TabPFN', 'Psychological models', 'PsyPFN', 'XGBoost', 'LightGBM', 'CatBoost']
else:
    dfs = [dftab, dfpsy, dftab_syn]
    df_names = ['TabPFN', 'Psychological models', 'PsyPFN',]

for dfi, model in zip(dfs, df_names):
    dfi['Group'] = model
    if model =='Psychological models':
        pass
    else:
        dfi['model_name'] = model
    if model in ['XGBoost', 'LightGBM', 'CatBoost']:
        dfi['model_name'] = model
        dfi['Group'] = 'ML models'
    df.append(dfi)

df = pd.concat(df, ignore_index=True)

df['content'] = 0
subsample_rate = 1.0

plot_df1 = df.loc[df.subsample_rate == 0.4].copy()
plot_df2 = df.loc[df.subsample_rate == 1.0].copy()

overall1 = plot_df1.copy()        # 取所有 content 的样本
overall1["content"] = "Ratio = 0.4"  # 改 content 为 Overall

overall2 = plot_df2.copy()        # 取所有 content 的样本
overall2["content"] = "Ratio = 1.0"  # 改 content 为 Overall

plot_df = pd.concat([overall1, overall2], ignore_index=True)

# Step 1: 计算每个模型的整体 MSE 平均值
model_order = (
    overall1.groupby("model_name")["MSE"]
    .mean()
    .sort_values(ascending=True)
    .index.tolist()
)

palette = {
    "PsyPFN": "#756AB6",
    "TabPFN": "#AC87C5",
    "Psychological models": "#FF7F51",  # 红棕色
    "ML models": "#008B8B"        # 柔和亮绿
}
# Step 2: FacetGrid
g = sns.FacetGrid(
    data=plot_df,
    col="content",
    hue="Group",
    col_wrap=2,
    height=6,
    palette=palette,
    aspect=0.9,
    sharex=False,
    sharey=True
)

def custom_pointplot(data, color, **kwargs):
    # 先画所有其他模型的线和点
    others = data[~data['Group'].isin(['PsyPFN', 'TabPFN'])]
    if not others.empty:
        sns.pointplot(
            data=others,
            x="MSE",
            y="model_name",
            order=model_order,
            dodge=True,
            join=False,
            errorbar="se",
            capsize=.2,
            color=color,
            linewidth=2,
            **kwargs
        )
    # 再画加粗加大的两类
    highlight = data[data['Group'].isin(['PsyPFN', 'TabPFN'])]
    if not highlight.empty:
        sns.pointplot(
            data=highlight,
            x="MSE",
            y="model_name",
            order=model_order,
            dodge=True,
            join=False,
            errorbar="se",
            capsize=.2,
            color=color,
            linewidth=2.5,        # 线加粗
            **kwargs
        )

g.map_dataframe(custom_pointplot)


g.add_legend(title="Model Group")
g.set_titles("{col_name}", fontweight="bold",)

g.set_axis_labels(x_var="MSE", y_var="Models")



plt.subplots_adjust(top=0.92)
# g.fig.suptitle("Evaluation on the Full HAB22 Dataset (100% Training Set)", fontsize=16)

handles, labels = g.axes[0].get_legend_handles_labels()
new_order = [2, 0, 3, 1]
handles = [handles[i] for i in new_order]
labels = [labels[i] for i in new_order]
g._legend.remove()

for ax in g.axes.flat:
    ylabels = [label.get_text() for label in ax.get_yticklabels()]
    for label in ax.get_yticklabels():
        if label.get_text() in ['PsyPFN', 'TabPFN']:
            label.set_fontweight('bold')  # 加粗
        else:
            label.set_fontweight('normal')

legend = g.fig.legend(handles, labels,
                      loc='upper right',
                      bbox_to_anchor=(1.0, 0.9),
                      fontsize=14,
                      frameon=False,
            )

for text in legend.get_texts():
    if text.get_text() in ['PsyPFN', 'TabPFN']:
        text.set_fontweight('bold')

# 在上方额外添加 "(a)"
g.fig.text(0.022, 0.95, '(b)', ha='center', va='center', fontsize=24, fontweight='bold')

g.fig.text(0.555, 0.95, '(c)', ha='center', va='center', fontsize=24, fontweight='bold')

# g.fig.set_size_inches(10, 5)


for ax in g.axes.flat:
    ax.tick_params(axis='x', which='both', bottom=True, top=False)

plt.tight_layout(rect=[0, 0, 0.95, 1])
plt.savefig('./figs/10_psy2025_all_model.pdf', format='pdf')
plt.show()

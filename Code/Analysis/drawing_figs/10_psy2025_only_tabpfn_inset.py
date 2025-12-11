import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("white")  # 或者 sns.set_theme(style="white")

from matplotlib import rcParams
from matplotlib.font_manager import FontProperties

from matplotlib.patches import Rectangle
from matplotlib.patches import ConnectionPatch

# 设置全局字体为 Cambria
rcParams['font.family'] = 'Cambria'
rcParams['font.size'] = 14

no_moe = True


dftab = pd.read_csv('../Psy2025_evaluation/analysis/results/human_study_2.1_kfold.csv')
dftab_syn = pd.read_csv('../Psy2025_evaluation/analysis/results/human_study_3.2_kfold.csv')

df = []


dfs = [dftab, dftab_syn]
df_names = ['TabPFN', 'PsyPFN']

for dfi, model in zip(dfs, df_names):
    dfi['model_name'] = model
    df.append(dfi)

df = pd.concat(df, ignore_index=True)

df['content'] = 0
df = df[df['content'] == 0]

plot_df = df

palette = {
    "PsyPFN": "#756AB6",
    "TabPFN": "#E0AED0",
}
# Step 2: FacetGrid
g = sns.FacetGrid(
    data=plot_df,
    col_wrap=1,
    col="content",
    height=4,
    hue='model_name',
    palette=palette,
    aspect=0.9,
    sharex=False,
    # sharey=False
)
inset = False
# Step 3: 保持统一的模型顺序
# print(df.groupby(['model_name', 'subsample_rate']).size())
g.map_dataframe(
    sns.lineplot,
    x="subsample_rate",
    y="MSE",
    # ci=None,
    errorbar="se",
)

def annotate_mean_points(data, color, **kwargs):
    for x_val in [0.4, 1.0]:
        subset = data[data['subsample_rate'] == x_val]
        if not subset.empty:
            mean_y = subset['MSE'].mean()  # 求平均
            plt.scatter(x_val, mean_y, color=color, s=100, zorder=5)

if inset:
    g.map_dataframe(annotate_mean_points)

# 调整图例
g.add_legend()
handles, labels = g.axes[0].get_legend_handles_labels()
new_order = [0, 1]
handles = [handles[i] for i in new_order]
labels = [labels[i] for i in new_order]
g._legend.remove()
g.fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(1, 0.92), fontsize=24, frameon=False)
g.fig.set_size_inches(12, 6)

g.set_titles("")
g.set_axis_labels(x_var="Ratio")

for ax in g.axes.flatten():
    ax.set_xlabel("Ratio", fontsize=24)  # x轴
    ax.set_ylabel("MSE", fontsize=24)    # y轴

if inset:
    for ax in g.axes.flatten():
        xmin, xmax = ax.get_xlim()
        ax.set_xlim(xmin, xmax + 0.15)  # x 轴右边增加 0.1 的空白
        xticks = ax.get_xticks()
        # 保留不超过 1 的刻度
        xticks = [t for t in xticks if t <= 1.0]
        # 添加右边空白的虚拟位置，不显示刻度
        xticks.append(1.0)
        ax.set_xticks(xticks)

    for ax in g.axes.flatten():
        # 设置刻度只显示到 1
        ax.set_xticks([t for t in ax.get_xticks() if t <= 1.0])

        # 限制 X 轴主轴线绘制范围
        # ax.spines['bottom'].set_bounds(0, 1)  # 轴线只绘制在 0~1

from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import seaborn as sns

# === 准备 inset 数据，与参考代码一致 ===
plot_df1 = df.loc[df.subsample_rate == 0.4].copy()
plot_df1['subsample_rate'] = 1
plot_df2 = df.loc[df.subsample_rate == 1.0].copy()
plot_df2['subsample_rate'] = 0.4
plot_df_inset = pd.concat([plot_df1, plot_df2], ignore_index=True)

# 模型顺序保持一致
model_order = (
    plot_df_inset.groupby("model_name")["MSE"]
    .mean()
    .sort_values(ascending=True)
    .index.tolist()
)

for ax in g.axes.flat:
    ax.tick_params(axis='x', which='both', bottom=True, top=False)
    ax.tick_params(axis='y', which='both', left=True, right=False)


plt.tight_layout()
plt.savefig('./figs/10_inset_psy2025_only_tabpfn.pdf', format='pdf')
plt.show()

if inset:
    # === 主轴 ===
    ax_main = g.axes[0]


    # === 第一个 inset: ratio=0.4 ===
    ax_inset1 = inset_axes(ax_main, width="30%", height="20%",
                           loc='lower left', bbox_to_anchor=(0.2, 0.55, 1, 1),
                           bbox_transform=ax_main.transAxes, borderpad=0)

    sns.pointplot(
        data=plot_df_inset[plot_df_inset["subsample_rate"] == 1],
        x="MSE",
        y="model_name",
        order=model_order,
        hue="model_name",
        dodge=True,
        join=False,
        errorbar="se",
        capsize=.2,
        palette=palette,
        ax=ax_inset1
    )
    # ax_inset1.set_title("Ratio = 0.4", fontsize=18)
    ax_inset1.set_xlabel("")
    ax_inset1.set_ylabel("")
    ax_inset1.patch.set_alpha(0)
    ax_inset1.set_yticks([])               # 去掉 y 轴刻度
    ax_inset1.set_yticklabels([])          # 去掉 y 轴标签
    # === 第二个 inset: ratio=1.0 ===
    ax_inset2 = inset_axes(ax_main, width="30%", height="20%",
                           loc='lower left', bbox_to_anchor=(0.7, 0.25, 1, 1),
                           bbox_transform=ax_main.transAxes, borderpad=0)

    sns.pointplot(
        data=plot_df_inset[plot_df_inset["subsample_rate"] == 0.4],
        x="MSE",
        y="model_name",
        order=model_order,
        hue="model_name",
        dodge=True,
        join=False,
        errorbar="se",
        capsize=.2,
        palette=palette,
        ax=ax_inset2
    )
    # ax_inset2.set_title("Ratio = 1.0", fontsize=18)
    ax_inset2.set_xlabel("")
    ax_inset2.set_ylabel("")
    ax_inset2.patch.set_alpha(0)
    ax_inset2.set_yticks([])               # 去掉 y 轴刻度
    ax_inset2.set_yticklabels([])          # 去掉 y 轴标签

    # 指定矩形位置和大小
    x0 = 0.38       # 矩形左下角 x 坐标
    y0 = 0.14      # 矩形左下角 y 坐标（你自己调）
    width = 0.04   # 矩形宽度
    height = 0.04  # 矩形高度

    rect = Rectangle((x0, y0), width, height,
                     linewidth=2, edgecolor='none', facecolor='lightgray')  # facecolor='none' 透明填充
    ax_main.add_patch(rect)

    # 指定矩形位置和大小
    x0 = 0.98       # 矩形左下角 x 坐标
    y0 = 0.125      # 矩形左下角 y 坐标（你自己调）
    width = 0.04   # 矩形宽度
    height = 0.02  # 矩形高度

    rect = Rectangle((x0, y0), width, height,
                     linewidth=2, edgecolor='none', facecolor='lightgray')  # facecolor='none' 透明填充
    ax_main.add_patch(rect)

    plt.draw()



    plt.tight_layout()
    plt.savefig('./figs/10_inset_psy2025_only_tabpfn.pdf', format='pdf')
    plt.show()

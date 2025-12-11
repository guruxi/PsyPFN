import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from matplotlib import rcParams
from matplotlib.font_manager import FontProperties
import matplotlib
matplotlib.use('TkAgg')

# 设置全局字体为 Cambria
rcParams['font.family'] = 'Cambria'
rcParams['font.size'] = 18

def make_autopct(values):
    """
    返回一个函数，用于pie的autopct
    values: 原始占比（Series.values）
    """
    total = sum(values)
    # 四舍五入到整数
    rounded = np.floor(values / total * 100).astype(int)
    diff = 100 - rounded.sum()  # 还差多少加回去
    # 将差额加到最大值那一块
    if diff > 0:
        max_idx = np.argmax(rounded)
        rounded[max_idx] += diff

    def my_autopct(pct, allvals=None):
        # pct 参数无用，用 rounded 中的值
        # allvals 参数 matplotlib 会传，但我们不用
        idx = my_autopct.counter
        val = rounded[idx]
        my_autopct.counter += 1
        return f"{val}%"
    my_autopct.counter = 0
    return my_autopct


# === 读取数据 ===

df = pd.read_csv('./all_demographic.csv')

edu_map = {
    "Secondary education (e.g. GED/GCSE)": "Secondary",
    "Graduate degree (MA/MSc/MPhil/other)": "Graduate",
    "Doctorate degree (PhD/other)": "Doctorate",
    "Undergraduate degree (BA/BSc/other)": "Undergraduate",
    "High school diploma/A-levels": "High school",
    "Technical/community college": "Technical",
}

df = df.rename(columns={
    "Highest education level completed": "Education"
})

# 如果列存在于 DataFrame 中，则进行映射
if "Education" in df.columns:
    df["Education"] = (
        df["Education"]
        .replace(edu_map)  # 按字典替换
        .fillna(df["Education"])  # 防止映射遗漏
    )

df = df.rename(columns={
    "Sex": "Gender"
})

# === 定义分析列 ===
cols_to_analyze = [
    'Age', 'Gender',
    'Time taken', 'Total approvals',
    'Language', 'Education',
]

# 数值型变量
numeric_cols = ['Total approvals', 'Age']

# === 开始绘图 ===
n_cols = 2  # 每行3个饼图
n_rows = int(np.ceil(len(cols_to_analyze) / n_cols))

fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 18))
axes = axes.flatten()

for idx, col in enumerate(cols_to_analyze):
    ax = axes[idx]

    if col not in df.columns:
        ax.set_visible(False)
        continue

    # --------------------------
    # 处理数值型列
    # --------------------------
    if col in ['Time taken', 'Total approvals', 'Age']:
        # 设置 bin_size
        if col == 'Time taken':
            bin_size = 120  # 秒为单位，120秒 = 2分钟
        elif col == 'Total approvals':
            bin_size = 1000
        elif col == 'Age':
            bin_size = 10
        else:
            bin_size = 10

        data = pd.to_numeric(df[col], errors='coerce').dropna()
        max_val = int(np.ceil(data.max() / bin_size) * bin_size)
        bins = list(range(0, max_val + bin_size, bin_size))

        # 生成标签
        if col == 'Time taken':
            labels = [f"{bins[i] // 60}-{bins[i + 1] // 60}" for i in range(len(bins) - 1)]
        else:
            labels = [f"{bins[i]}-{bins[i + 1] - 1}" for i in range(len(bins) - 1)]

        binned = pd.cut(data, bins=bins, labels=labels, include_lowest=True, right=False)
        value_counts = binned.value_counts(normalize=True) * 100

        # 保证数字区间顺序
        value_counts = value_counts.reindex(labels)

    else:
        # 分类型列
        value_counts = df[col].value_counts(normalize=True) * 100

    # --------------------------
    # ≤2% 合并到 Others
    # --------------------------
    value_modified = value_counts[value_counts > 2]
    others = 100 - value_modified.sum()
    if others > 0:
        value_modified['Others'] = others

    # 保持顺序，数字区间按 labels，Others 最后
    series_except_others = value_modified.drop('Others', errors='ignore')
    if col in ['Time taken', 'Total approvals', 'Age']:
        series_except_others = series_except_others.reindex(labels).dropna()
    if 'Others' in value_modified.index:
        series = pd.concat([series_except_others, pd.Series({'Others': others})])
    else:
        series = series_except_others

    # --------------------------
    # 生成颜色
    # --------------------------
    base_colors = sns.color_palette('pastel', n_colors=len(series) - ('Others' in series.index))
    colors = []
    for label in series.index:
        if label == 'Others':
            colors.append('lightgray')
        else:
            colors.append(base_colors.pop(0))

    # --------------------------
    # 绘制饼图
    # --------------------------
    autopct_func = make_autopct(series.values)
    wedges, texts, autotexts = ax.pie(
        series,
        labels=None,
        autopct=autopct_func,
        startangle=140,
        colors=colors,
        textprops={'fontsize': 15},
        pctdistance=0.65,
    )

    # 添加 legend
    legend_labels = list(series.index)
    ax.legend(
        wedges,
        legend_labels,
        title="",
        loc="upper left",
        bbox_to_anchor=(0.9, 0, 0.5, 1),
        fontsize=14,
        title_fontsize=15,
        frameon=False
    )

    # 设置标题
    if col == 'Time taken':
        ax.set_title('Time taken (minute)', fontsize=24)
    else:
        ax.set_title(col, fontsize=24)

# 删除多余子图
for ax in axes[len(cols_to_analyze):]:
    ax.set_visible(False)

plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.05, hspace=0.15)
plt.tight_layout()
plt.savefig('psy2025_demographic.pdf')
plt.show()
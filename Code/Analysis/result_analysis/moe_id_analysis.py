from collections import defaultdict
import ast
import pandas as pd
import matplotlib.pyplot as plt

csv_path = '../all_results/baseline_3_3_tabpfn_moe_naive_syn_advanced_2_nobeast_PosAndNeg2_with_moe_id.csv'

df = pd.read_csv(csv_path)

df.columns = ["subj", "cvid", "subsample_rate", "layer", "moe_id"]

# 提取 subj 的 '_' 前缀
df["subj_prefix"] = df["subj"].str.split("_").str[0]

# 如果 moe_id 是字符串，转为 dict
def parse_dict(x):
    if isinstance(x, str):
        try:
            return ast.literal_eval(x)
        except:
            return {}  # 无法解析就返回空字典
    elif isinstance(x, dict):
        return x
    else:
        return {}  # 其他类型也返回空字典

df["moe_id"] = df["moe_id"].apply(parse_dict)

# 聚合函数：合并一个组的所有字典
def merge_moe_dicts(dicts):
    merged = defaultdict(lambda: defaultdict(int))
    for d in dicts:
        if not isinstance(d, dict):
            continue
        for topk, sub in d.items():
            if not isinstance(sub, dict):
                continue
            for k, v in sub.items():
                merged[topk][k] += v
    # 转成普通 dict
    return {k: dict(v) for k, v in merged.items()}

# 归一化函数，安全处理空字典或非字典
def normalize_moe_dict(d):
    normed = {}
    if not isinstance(d, dict):
        return normed

    total = sum(d.values())
    normed = {k: v / total for k, v in d.items()}
    return normed

# 分组聚合 + 添加归一化结果
result = (
    df.groupby(["subj", "subsample_rate"])["moe_id"]
    .apply(merge_moe_dicts)
    .reset_index()
)

result["norm_moe_id"] = result["moe_id"].apply(normalize_moe_dict)


result.to_csv('tmp_naive_nobeast_advanced_PosAndNeg2.csv')


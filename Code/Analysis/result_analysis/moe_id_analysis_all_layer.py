from collections import defaultdict
import ast
import pandas as pd

# === 配置开关 ===
is_include_layer = True  # True: 按 layer 分组; False: 不区分 layer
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
    return {k: dict(v) for k, v in merged.items()}

# 归一化函数，支持嵌套字典
def normalize_moe_dict(d):
    normed = {}
    if not isinstance(d, dict):
        return normed

    total = sum(d.values())
    return {k: v / total for k, v in d.items()}

# === 分组依据 ===
group_keys = ["subj", "subsample_rate"]
if is_include_layer:
    group_keys.append("layer")

# 分组聚合
result = (
    df.groupby(group_keys)["moe_id"]
    .apply(merge_moe_dicts)
    .reset_index()
)

result["norm_moe_id"] = result["moe_id"].apply(normalize_moe_dict)

# === 保存文件名 ===
out_name = "tmp_naive_nobeast_advanced_PosAndNeg2_AllLayer.csv"


result.to_csv(out_name, index=False)

import ast

import pandas as pd

path = "tmp_naive_nobeast_advanced_PosAndNeg2_AllLayer.csv"

pd.set_option('display.max_rows', None)
df = pd.read_csv(path)

# df_filtered = df[(df['subsample_rate'] == 0.9) & (df['layer'] == '.11.mlp.linear1') & (df['level_2'] == 'top2')]

# df_filtered = df[(df['subsample_rate'] == 0.9) & (df['subj'] == 'Erev17app_1') & (df['level_2'] == 'top1')]

df_filtered = df[(df['subsample_rate'] == 0.9) & (df['subj'] == 'Erev17app_1')]

print(df)
exit(0)

def concat_norm_moe_ids(group):
    big_array = []
    for item in group['norm_moe_id']:
        item = ast.literal_eval(item)
        big_array.extend(list(item.values()))

    return pd.Series({
        'norm_moe_id': big_array
    })

df = df.groupby(['subj', 'subsample_rate', 'level_2']).apply(concat_norm_moe_ids).reset_index()

df_filtered = df[(df['subsample_rate'] == 0.9) & (df['level_2'] == 'top2')]

print(df)

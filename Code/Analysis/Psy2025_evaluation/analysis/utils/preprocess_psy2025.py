import pandas as pd
import warnings

from tqdm import tqdm

warnings.filterwarnings('ignore')
from get_PF_Features import get_PF_Features

data_path = '../../dataset/formal_Psy2025/all_dataset/dataset.csv'
save_path = '../../dataset/formal_Psy2025/all_dataset/dataset_add_feats.csv'

save_beast = True
if save_beast:
    save_path = '../../dataset/Psy2025_peer/all_dataset/dataset_add_feats_beast.csv'


def add_feats_for_psy2025(data_path, save_beast=False):
    save_path = data_path.replace('.csv', '_add_feats.csv')
    if save_beast:
        save_path = data_path.replace('.csv', '_add_feats_beast.csv')
    df = pd.read_csv(data_path)

    df['subj_id'] = df['Subj'].astype(str)
    all_subjs = df['subj_id'].unique()
    features = ['HA', 'pHA', 'LA', 'HB', 'pHB', 'LB']

    HAB22_features = [
        'pBbet_Unbiased1', 'pBbet_Uniform', 'pBbet_Sign1', 'diffMins',
        'diffEV', 'Ha', 'La', 'Hb', 'Lb', 'BEASTpred', 'pHa', 'pHb', 'diffSignEV',
        'diffUV', 'SignMax', 'RatioMin', 'Dom', 'diffSDs', 'diffMaxs'
    ]

    if save_beast:
        HAB22_features += ['BEASTpred']

    advanced_feats = HAB22_features

    if not save_beast:
        advanced_feats = [x for x in advanced_feats if x not in ['BEASTpred']]


    first_write = True

    for i in tqdm(range(len(df))):
        # 保留 all_df 的第 i 行完整内容
        one_game = df.iloc[[i]]   # 注意双中括号，保持 DataFrame 格式 (1xN)

        # 取出 features 的值来算高级特征
        feat_values = one_game[features].values.flatten()
        add_feats = get_PF_Features(
            feat_values[0], feat_values[1], feat_values[2], '-', 2,
            feat_values[3], feat_values[4], feat_values[5], '-', 2, 0, 0,
            add_beast_feats=save_beast
        )
        add_feats = add_feats[advanced_feats]

        # 转成一行 DataFrame
        if isinstance(add_feats, pd.Series):
            add_feats = add_feats.to_frame().T
        elif isinstance(add_feats, pd.DataFrame) and len(add_feats) > 1:
            add_feats = add_feats.iloc[[0]]

        # 横向拼接
        merged = pd.concat([one_game.reset_index(drop=True),
                            add_feats.reset_index(drop=True)], axis=1)

        # 写入 CSV（第一次写入包含表头，以后追加不写表头）
        merged.to_csv(save_path, mode="a", index=False, header=first_write)
        first_write = False

add_feats_for_psy2025(data_path, save_beast=True)
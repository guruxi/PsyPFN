import numpy as np
import pandas as pd
from tqdm import tqdm

from CPC18_PsychForest_Python.get_PF_Features import get_PF_Features
from ProblemGeneration import ProblemGeneration
from PromblemGeneration_customized import ProblemGeneration_customized
from ProblemGeneration_Lu import ProblemGeneration_Lu


def get_dataset(dataset_len=100, add_advancing_feats=True, add_beast_feats=True, dataset_type='HAB22', data_range=100):
    n = dataset_len
    dataset=pd.DataFrame(np.array([ProblemGeneration(data_range) for i in range(n)]))

    dataset.columns=['Ha', 'pHa', 'La', 'LotNumA', 'LotShapeA',
                     'Hb','pHb','Lb','LotNumB','LotShapeB',
                     'Corr','Amb']


    dataset['Ha'] = pd.to_numeric(dataset['Ha'], errors="coerce").fillna(0).astype(float)
    dataset['Hb'] = pd.to_numeric(dataset['Hb'], errors="coerce").fillna(0).astype(float)
    dataset['pHa'] = pd.to_numeric(dataset['pHa'], errors="coerce").fillna(0).astype(float)
    dataset['pHb'] = pd.to_numeric(dataset['pHb'], errors="coerce").fillna(0).astype(float)
    dataset['La'] = pd.to_numeric(dataset['La'], errors="coerce").fillna(0).astype(float)
    dataset['Lb'] = pd.to_numeric(dataset['Lb'], errors="coerce").fillna(0).astype(float)

    dataset['LotNumA'] = pd.to_numeric(dataset['LotNumA'], errors="coerce").fillna(0).astype(int)
    dataset['LotNumB'] = pd.to_numeric(dataset['LotNumB'], errors="coerce").fillna(0).astype(int)

    if not add_advancing_feats:
        return dataset


    Ha = dataset['Ha']
    Hb = dataset['Hb']
    pHa = dataset['pHa']
    pHb = dataset['pHb']
    La = dataset['La']
    Lb = dataset['Lb']

    LotNumA = dataset['LotNumA']
    LotShapeA = dataset['LotShapeA']
    LotNumB = dataset['LotNumB']
    LotShapeB = dataset['LotShapeB']

    Corr = dataset['Corr']
    Amb = dataset['Amb']

    all_df = []
    for i in tqdm(range(len(dataset))):
        if dataset_type == 'HAB22':
            # Only 2 options, the LotShape and LotNum are pre-set
            one_game = get_PF_Features(Ha[i], pHa[i], La[i], '-', 2, Hb[i], pHb[i], Lb[i], '-', 2, Amb[i], Corr[i], add_beast_feats)

        all_df.append(one_game)

    all_df = pd.concat(all_df)

    return all_df


def get_dataset_customized(dataset_len=100, add_advancing_feats=True, add_beast_feats=True, dataset_type='HAB22', data_range=100):
    n = dataset_len
    dataset=pd.DataFrame(np.array([ProblemGeneration_customized(data_range) for i in range(n)]))

    dataset.columns=['Ha', 'pHa', 'La', 'LotNumA', 'LotShapeA',
                     'Hb','pHb','Lb','LotNumB','LotShapeB',
                     'Corr','Amb']


    dataset['Ha'] = pd.to_numeric(dataset['Ha'], errors="coerce").fillna(0).astype(float)
    dataset['Hb'] = pd.to_numeric(dataset['Hb'], errors="coerce").fillna(0).astype(float)
    dataset['pHa'] = pd.to_numeric(dataset['pHa'], errors="coerce").fillna(0).astype(float)
    dataset['pHb'] = pd.to_numeric(dataset['pHb'], errors="coerce").fillna(0).astype(float)
    dataset['La'] = pd.to_numeric(dataset['La'], errors="coerce").fillna(0).astype(float)
    dataset['Lb'] = pd.to_numeric(dataset['Lb'], errors="coerce").fillna(0).astype(float)

    dataset['LotNumA'] = pd.to_numeric(dataset['LotNumA'], errors="coerce").fillna(0).astype(int)
    dataset['LotNumB'] = pd.to_numeric(dataset['LotNumB'], errors="coerce").fillna(0).astype(int)

    if not add_advancing_feats:
        return dataset


    Ha = dataset['Ha']
    Hb = dataset['Hb']
    pHa = dataset['pHa']
    pHb = dataset['pHb']
    La = dataset['La']
    Lb = dataset['Lb']

    LotNumA = dataset['LotNumA']
    LotShapeA = dataset['LotShapeA']
    LotNumB = dataset['LotNumB']
    LotShapeB = dataset['LotShapeB']

    Corr = dataset['Corr']
    Amb = dataset['Amb']

    all_df = []
    for i in tqdm(range(len(dataset))):
        if dataset_type == 'HAB22':
            # Only 2 options, the LotShape and LotNum are pre-set
            one_game = get_PF_Features(Ha[i], pHa[i], La[i], '-', 2, Hb[i], pHb[i], Lb[i], '-', 2, Amb[i], Corr[i], add_beast_feats)

        all_df.append(one_game)

    all_df = pd.concat(all_df)

    return all_df


def get_dataset_Lu(dataset_len=100, add_advancing_feats=True, add_beast_feats=True, dataset_type='HAB22', data_range=100):
    n = dataset_len

    all_gambles = []
    for i in range(n):
        gambles = ProblemGeneration_Lu()
        all_gambles.extend(gambles)  # 展开并加入总列表

    dataset = pd.DataFrame(all_gambles)
    dataset.columns=['Ha', 'pHa', 'La', 'LotNumA', 'LotShapeA',
                     'Hb','pHb','Lb','LotNumB','LotShapeB',
                     'Corr','Amb']


    dataset['Ha'] = pd.to_numeric(dataset['Ha'], errors="coerce").fillna(0).astype(float)
    dataset['Hb'] = pd.to_numeric(dataset['Hb'], errors="coerce").fillna(0).astype(float)
    dataset['pHa'] = pd.to_numeric(dataset['pHa'], errors="coerce").fillna(0).astype(float)
    dataset['pHb'] = pd.to_numeric(dataset['pHb'], errors="coerce").fillna(0).astype(float)
    dataset['La'] = pd.to_numeric(dataset['La'], errors="coerce").fillna(0).astype(float)
    dataset['Lb'] = pd.to_numeric(dataset['Lb'], errors="coerce").fillna(0).astype(float)

    dataset['LotNumA'] = pd.to_numeric(dataset['LotNumA'], errors="coerce").fillna(0).astype(int)
    dataset['LotNumB'] = pd.to_numeric(dataset['LotNumB'], errors="coerce").fillna(0).astype(int)

    if not add_advancing_feats:
        return dataset


    Ha = dataset['Ha']
    Hb = dataset['Hb']
    pHa = dataset['pHa']
    pHb = dataset['pHb']
    La = dataset['La']
    Lb = dataset['Lb']

    LotNumA = dataset['LotNumA']
    LotShapeA = dataset['LotShapeA']
    LotNumB = dataset['LotNumB']
    LotShapeB = dataset['LotShapeB']

    Corr = dataset['Corr']
    Amb = dataset['Amb']

    all_df = []
    for i in tqdm(range(len(dataset))):
        if dataset_type == 'HAB22':
            # Only 2 options, the LotShape and LotNum are pre-set
            one_game = get_PF_Features(Ha[i], pHa[i], La[i], '-', 2, Hb[i], pHb[i], Lb[i], '-', 2, Amb[i], Corr[i], add_beast_feats)

        all_df.append(one_game)

    all_df = pd.concat(all_df)

    return all_df



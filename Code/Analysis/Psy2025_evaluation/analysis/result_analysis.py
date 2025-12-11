import pandas as pd


# data_path = '../../Lu2025_evaluation/lu2025_results/Lu2025_2.3_ML_catboost_fewshot.csv'
data_path = '../../Lu2025_evaluation/lu2025_results/results_2.2_Psychological_fewshot.csv'

df = pd.read_csv(data_path)


result = (
        df.groupby(["subsample_rate", "model_name"])[["MSE", "NLL"]]
        .mean()
        .reset_index()
)

print(result)

"""
   subsample_rate       MSE       NLL
0             0.1  0.317756  1.348832
1             0.2  0.284910  0.782959
2             0.3  0.282328  0.769014
3             0.4  0.285114  0.776612
4             0.5  0.275307  0.750978
5             0.6  0.271058  0.742545
6             0.7  0.268484  0.740158
7             0.8  0.262663  0.724130
8             0.9  0.260963  0.719690
9             1.0  0.259457  0.713712



   subsample_rate       MSE       NLL
0             0.1  0.311377  1.329748
1             0.2  0.282939  0.776989
2             0.3  0.281257  0.765886
3             0.4  0.280470  0.765889
4             0.5  0.279012  0.759045
5             0.6  0.273799  0.748106
6             0.7  0.270593  0.748758
7             0.8  0.267312  0.740662
8             0.9  0.263609  0.726557
9             1.0  0.262507  0.719868

"""
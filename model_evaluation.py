import random
import pearsonr
import pandas as pd

def eval_test(df, test_references, ):
    seed = 0
    random.seed(seed)
    references = list(df.ref.unique())
    random.shuffle(references)
    test_references = references[:5]
  

    metric_scores = df.loc[df.ref.isin(test_references), ["HaarPSI-NSS", "target"]].values
    print(f" HaarPSI-NSS PLCC on test data: {pearsonr(metric_scores[:, 0], metric_scores[:, 1])[0]}")


def test_model(model_training, tid_df=None, final_feature_list=None):
    model_training.evaluate(X_test=tid_df[final_feature_list], y_test=tid_df["target"], model_name="GradientBoosting")
    predicted_df = model_training.predict(X_test=tid_df[final_feature_list], model_name="GradientBoosting")
    print("Pearson correlation between metric and target MOS FOR CSIQ for top 10 features selected")
    print(f"GB PLCC on test data: {pearsonr(predicted_df, tid_df['target'])[0]}")
    print(f"HAARPSI PLCC on test data: {pearsonr(tid_df['HaarPSI-NSS'], tid_df['target'])[0]}")


def distortion_specific_analysis_scores(df, test_references, y_predictions, metric_type='HaarPSI-NSS', dist_col_name='dist', target_col_name='target', data="tid"):

    print("Distortion specific analysis for TID2013")
    iqa_df = df.loc[df.ref.isin(test_references), [dist_col_name, metric_type, target_col_name]].copy() #pandas df so no reference
    #add new column to this
    iqa_df['y_predictions'] = y_predictions
    if data =="tid" or data=="kadid":
        iqa_df['dist'] = iqa_df['dist'].apply(lambda x: x.split('_')[1])
    #groupby by splitting
    def pearson_group(grp):
        return pd.Series({
            'pearson_org': pearsonr(grp[metric_type], grp[target_col_name])[0],
            'pearson_new': pearsonr(grp['y_predictions'], grp[target_col_name])[0]
        })

    results = iqa_df.groupby('dist').apply(pearson_group)

    print(results)
    return results
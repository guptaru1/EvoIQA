import collections
from collections import defaultdict
import random
import pandas as pd
import os
import numpy as np
import time 
from PIL import Image
import torch

class FeatureExtractionPipeline():
    def __init__(self, df_path, src=None, feature_sim="dice", tid=None, dataset_name="kadid", split_var="_"):
        self.df = df_path
        self.src = src
        self.fsim = feature_sim
        self.tid = tid
        self.dataset_name = dataset_name
        self.split_var = split_var

    def feature_extraction_pipeline(self):
        haar_psi, haar_features = self.feature_extraction()
        return haar_psi, haar_features
    
    def aggregate_low_level_features(self, haar_psi, haar_features):
        aggregated_haar_features = self.haar_features_agg(haar_features=haar_features)
        concatenated_df = self.concat_df(aggregated_haar_features=aggregated_haar_features, haar_psi=haar_psi)
        return concatenated_df

    def haar_features_agg(self, haar_features):
        haar_features_agg = []
        #list of dictionaries for each image
        for h in range(len(haar_features)):
            aggs = {}
            for k, v in haar_features[h].items():
                if k in ["orientation", "scale"]:
                    continue 
                #print("Printing the length for the features", len(v))
                aggs[k] = np.max(v).item() if len(v)==6 else np.mean(v).item()

            haar_features_agg.append(aggs)

        haar_features_agg = pd.DataFrame(haar_features_agg)
        return haar_features_agg

    def concat_df(self, aggregated_haar_features, haar_psi):
        df = pd.concat((pd.DataFrame(haar_psi), aggregated_haar_features), axis=1, ignore_index=False)
        if self.dataset_name == "kadid":
                cols_to_clean = ["ref", "dist"]
                self.tid[cols_to_clean] = self.tid[cols_to_clean].apply(lambda col: col.str.lower().str.replace(".", "", regex= False))

        df = pd.merge(df, self.tid, on=["ref", "dist"])
        if df.isnull().values.any():
            print("NaNs found in df after merge:")
            print(df.isnull().sum()[df.isnull().sum() > 0])
        return df

    def ref_dist_pairs_info(self):
        self.ref_dist_pairs = defaultdict(list)
        print(self.src[1])
        path_dist = self.df + self.src[1]
        dist_lst = os.listdir(path_dist)

        for dist_img in dist_lst: 
            self.ref_dist_pairs[dist_img.split(self.split_var)[0].upper()].append(dist_img)

        print("ref-dits", self.ref_dist_pairs)

    def feature_extraction(self):
        '''
        Needs to chnage to batch loading instead
        '''
        
        # Define a dict to collect scores
        
        self.ref_dist_pairs_info()
        haar_psi = {"ref": [], "dist": [], "HaarPSI-NSS": []}
        haar_features = []
        path_ref = self.df + self.src[0] 
        path_dist = self.df + self.src[1] 
        ref_lst = os.listdir(path_ref)
        format_name = ""
        def load_image(path_ref, ref_name):
            img = Image.open(path_ref + "/" + ref_name) 
            # Casts to tensor     
            img = torch.from_numpy(np.array(img))[None, :, :].float()  # 1 x H X W x C
            # Swaps dimensions
            img = img.movedim(3, 1)
            return img

        for ref_name in ref_lst: 
          
            start_time = time.time() 
            ref_img = load_image(path_ref, ref_name)

            #load distortions for that ref image
            # Iteratively load the respective distortions 
            ref_name = ref_name[:ref_name.rfind(".")].upper()  # Get reference name
            #ref_dist = [dist for dist in dist_lst if ref_name in dist.lower()]
            
           
            for dist_name in self.ref_dist_pairs[ref_name]:
           
                # Append reference-distortion name only once per format
                if format_name == "":
                    haar_psi["ref"].append(ref_name.lower()) 
                    # Append distortion name
                    haar_psi["dist"].append(dist_name[:dist_name.rfind(".")].lower())
                
                # Load distortion 
                dist_img = load_image(path_dist, dist_name)
                
                # Compute measures        
                score, features = haarpsi_with_nss(ref_img, dist_img, 
                                                f_similarity=self.fsim, data_range=255.0)
                haar_psi["HaarPSI-NSS" + format_name].append(score.item())
                haar_features.append(features)
            end_time = time.time() - start_time
            print("{} {} {:.2f}".format(format_name, ref_name, end_time))
        return haar_psi, haar_features
        
    
def test_data_split( df, feature_importance_list, train_flag=True):
        features = feature_importance_list
        seed = 0
        random.seed(0)
        references = list(df.ref.unique())
        random.shuffle(references)
        
        if not train_flag:
            X_test, y_test = df[feature_importance_list], df["target"]
            return (X_test, y_test)
        else:
            train_ref, test_ref = references[5:], references[:5]
            X_train = df.loc[df.ref.isin(train_ref),feature_importance_list[1:]].values
            X_test = df.loc[df.ref.isin(test_ref), feature_importance_list[1:]].values
            y_train = df.loc[df.ref.isin(train_ref), feature_importance_list[0]].values
            y_test = df.loc[df.ref.isin(test_ref), feature_importance_list[0]].values
            return (X_train, X_test, y_train, y_test)

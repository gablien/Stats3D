"""
This module contains useful functions for volcano and bar plot 
"""

import os.path
import sys

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import ttest_ind
from scipy.stats import mannwhitneyu
from scipy.stats import false_discovery_control
from statsmodels.stats.multitest import fdrcorrection_twostage


try:
    import ClearMap.Settings as settings
except:
    sys.path.append(f"/data/buffer/louise.mathe/ClearMap/ClearMap")
    import ClearMap.Settings as settings

ontology_df = pd.read_json(Path(settings.atlas_folder) / 'ABA_annotation_last.jsonl', lines=True)


def filter_by_samples(result_df, sample_list):
    df = result_df[result_df['sample_id'].isin(sample_list)]
    return df


def filter_by_hemisphere(result_df, hemisphere):
    if 'Hemisphere' in result_df.columns:
        df = result_df[result_df['Hemisphere'].isin(hemisphere)]
    elif 'hemisphere' in result_df.columns:
        df = result_df[result_df['hemisphere'].isin(hemisphere)]
    else:
        print('No hemisphere data found, the hemisphere filter could not be applied')
        df = result_df
    return df


def filter_by_region(result_df, region):
    df = result_df[result_df['region_id'].isin(region)]
    return df


def create_volcano_data(result_df, control_name, test_name, param, eps=1):
    if 'Structure ID' in result_df.columns:
        structure_id = 'Structure ID'
    elif 'region_id' in result_df.columns:
        structure_id = 'region_id'

    list_id = np.unique(result_df[structure_id])
    fold_list = np.full(len(list_id), fill_value=np.nan)
    p_list = np.full(len(list_id), fill_value=np.nan)

    for idx, id in enumerate(list_id):
        group_test = result_df[(result_df['group'] == test_name) & (result_df[structure_id] == id)]
        group_ctl = result_df[(result_df['group'] == control_name) & (result_df[structure_id] == id)]
        if len(group_test) == 0 or len(group_ctl) == 0:
            print(f"Experimental groups are empty! for id {id}")
            continue
        try:
            stat, pval = ttest_ind(group_test[param], group_ctl[param])
        except ValueError:
            continue
        
        p_list[idx] = pval
        
        mean_test = np.mean(group_test[param])
        mean_ctl  = np.mean(group_ctl[param])
        fold_list[idx] = np.log2((mean_test + eps) / (mean_ctl + eps))

    # pval correction (only over the regions that were actually tested)
    q_list = np.full(len(list_id), np.nan)
    tested = np.isfinite(p_list)
    q_list[tested] = false_discovery_control(p_list[tested], method='bh')
    # q_list[tested] = fdrcorrection_twostage(p_list[tested], alpha=0.05, method='bh')


    df_volcano = pd.DataFrame({
        'region_id': list_id,
        'log2(fold_change)': fold_list,
        'p-val': p_list,                      
        '-log10(p-val)': -np.log10(p_list),    
        'pval_corrected': q_list,
        '-log10(p-val_corrected)': -np.log10(q_list),  
    })
    return df_volcano
import pandas as pd
from dateutil import relativedelta
from datetime import datetime
import numpy as np
import optbinning
from optbinning import OptimalBinning, BinningProcess
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy import stats
import sklearn
from sklearn.metrics import roc_curve, log_loss, f1_score, auc, roc_auc_score, balanced_accuracy_score, accuracy_score
import seaborn as sns
import os
import glob
import re

def get_params(data, var, num_cols, cat_cols):

    binning_params_dict = {}

    if var in num_cols:
        binning_params_dict[var]={"dtype":"numerical", 'solver': 'cp', 'monotonic_trend': "auto_asc_desc", 'special_codes':["MISSING",-99, 'NA']}

    elif var in cat_cols:
        binning_params_dict[var]={'dtype': 'categorical', 'solver': "mip", 'cat_cutoff': 0.05, 'special_codes': ['MISSING',-99, 'ΝΑ']}
    else:
        print("No Binning")

    return binning_params_dict
    
def ks_base_normal_wamt(y,y_proba_list,polnum_list=[],groups=20):

    data= pd.DataFrame()

    data['target'] =y

    data['prob'] =y_proba_list

    # data[amt_var_name]=amt_var_data

    # target_amt=amt_var_name+'_target'

    # data[target_amt] = data[amt_var_name]*data['target']

    data['target0'] = 1 - data['target']

    #data['bucket']= pd.qcut(data['prob'].rank (method='first'), groups)

    data['bucket'] = pd.qcut(data['prob'], groups, duplicates='drop', labels=False)

    data['bucket']=data['bucket']+1

    data['POLICY NUMBER']=polnum_list

    data = data.sort_values(by="bucket", ascending=False).reset_index(drop = True) ###

    bucket_groups = len(pd.unique(data['bucket']))

    grouped = data.groupby('bucket',as_index = False)

    kstable = pd.DataFrame()

    kstable['min_prob'] = grouped.min()['prob']

    kstable['max prob'] = grouped.max()['prob']

    kstable['events'] = grouped.sum()['target']

    kstable['nonevents'] = grouped.sum()['target0']

    # kstable[amt_var_name] = grouped.sum()[amt_var_name]

    # kstable[target_amt] = grouped.sum()[target_amt]

    kstable = kstable.sort_values(by="min_prob", ascending=False).reset_index(drop = True)

    n = len(kstable)

    kstable['Decile'] = list(range(n, 0, -1))

    kstable['total_obs'] =kstable['events'] +kstable['nonevents']

    kstable['event rate'] = list(map(lambda x,y: x/(x+y) if (x+y)!=0 else 0,kstable['events'], kstable['nonevents']))

    kstable ['nonevent_rate'] = list(map(lambda x,y: y/(x+y) if (x+y)!=0 else 0,kstable['events'], kstable['nonevents']))

    kstable['%event']= (kstable.events / data['target'].sum())

    kstable['%nonevent'] = (kstable.nonevents / data['target0'].sum())

    kstable['%total_obs'] = kstable['total_obs'].map(lambda x: round(x/kstable['total_obs'].sum(),3))

    kstable['cum_event'] = (kstable.events).cumsum()

    kstable['cum_nonevent']=(kstable.nonevents).cumsum()

    kstable['cum_totalobs']=(kstable.total_obs).cumsum()

    kstable['cum_event_rate'] = list(map(lambda x,y: x/(x+y) if (x+y)!=0 else 0,kstable['cum_event'], kstable['cum_nonevent']))

    kstable['%cum_event']=(kstable.events / data['target'].sum()).cumsum()

    kstable['%cum_nonevent']=(kstable.nonevents / data['target0'].sum()).cumsum()

    kstable['%cum_totalobs']=round(kstable['cum_totalobs']/kstable['total_obs'].sum(),3)

    kstable['KS'] = np.round(kstable['%cum_event']-kstable['%cum_nonevent'], 3)*100

    bucket_list = data['bucket'].unique().tolist()

    print(bucket_list)

    kstable.index = bucket_list

#     [x for x in range(groups, 0,-1)]

    kstable.index.rename('Decile', inplace=True)

    kstable['true_pos'] = kstable['cum_event']

    kstable['false_pos'] = kstable['cum_nonevent']

    kstable['true_neg'] = list(map(lambda x: (kstable['nonevents'].sum())-x, kstable['false_pos']))

    kstable['false_neg'] = list(map(lambda x: (kstable['events'].sum())-x,kstable['true_pos']))

    kstable['Precision'] = list(map(lambda x,y: x/(x+y) if (x+y)!=0 else 0, kstable['true_pos'], kstable['false_pos']))

    kstable['Recall'] = list(map(lambda x,y: x/(x+y) if (x+y)!=0 else 0, kstable['true_pos'], kstable['false_neg']))

    sample_rate = round(kstable['events'].sum() / kstable['total_obs'].sum(),6)

    print(sample_rate)

    kstable['lift'] = round(kstable['cum_event_rate']/sample_rate, 2)

    # kstable['%'+amt_var_name]=(kstable[amt_var_name] / data[amt_var_name].sum())

    # kstable['%'+target_amt]=(kstable[target_amt] / data[target_amt].sum())

    # kstable['%cum_'+amt_var_name]=(kstable[amt_var_name] / data[amt_var_name].sum()).cumsum()

    # kstable['%cum_'+target_amt]=(kstable[target_amt] / data[target_amt].sum()).cumsum()

    print(kstable.head(2))

    ks = round(max(kstable['KS']),2)

    print(" \n KS is " + str(ks)+"%"+ " at decile " + str((kstable.index[kstable['KS']==max(kstable['KS'])][0])))

    return data, kstable

def cumulative_bucketing(data_train_or_oot, Target, claims_or_voids):

    data = data_train_or_oot.copy()

    print(data.shape)

    pol_list = data.groupby(['bucket'])['bucket'].count()

    print()

    df_final_result1 = pd.DataFrame(pol_list)

    df1=data.groupby(['bucket']).sum()

    df_final_result1['TOTAL SA'] = df1['SA_BASIC']

    df_final_result1['TOTAL ANP'] = df1['ANNUAL_PREMIUM']

    df_final_result1['NUMBER OF'+claims_or_voids] = df1 [Target]

    df2= data[data[Target] == 1]

    df2 = df2.groupby(['bucket']).sum()

    df_final_result1['SA'+claims_or_voids] = df2['SA_BASIC']

    df_final_result1['ANP'+claims_or_voids] = df2['ANNUAL_PREMIUM']

    df_final_result1['TOTAL SA'].fillna(0, inplace=True)

    df_final_result1['SA'+claims_or_voids].fillna(0, inplace=True)

    df_final_result1['TOTAL ANP'].fillna(0, inplace=True)

    df_final_result1['ANP'+claims_or_voids].fillna(0, inplace=True)

    final_result_asc = df_final_result1.cumsum()

    final_result_asc = final_result_asc.rename(columns={'bucket': 'No. of Policies'})

    index= pd.RangeIndex(start=1, stop=101, step=1, name='LR1')

    final_result_asc['bucket1'] = index

    final_result_asc['LR'] = "1->"+final_result_asc['bucket1'].astype(str)

    final_result_asc.sort_values("bucket1", ascending=False)

    final_result_asc["SA/ANP"] = final_result_asc["SA"+claims_or_voids]/final_result_asc["TOTAL ANP"]

    # Reverse

    df_final_result2 = df_final_result1.iloc[::-1]

    final_result_dsc = df_final_result2.cumsum()

    final_result_dsc = final_result_dsc.rename(columns={'bucket': 'No. of Policies'})

    index = pd.RangeIndex(start=100, stop=0, step=-1, name='LR1')

    final_result_dsc['bucket1'] = index

    final_result_dsc['LR'] = final_result_dsc['bucket1'].astype(str) +"->100"

    final_result_dsc["SA/ANP"]=final_result_dsc["SA"+claims_or_voids]/final_result_dsc["TOTAL ANP"]

    combined_model=pd.concat([final_result_dsc, final_result_asc]) [["LR", 'No. of Policies', 'TOTAL SA', 'TOTAL ANP', 'NUMBER OF'+claims_or_voids, 'SA'+claims_or_voids, 'ANP'+claims_or_voids, 'SA/ANP']]

    combined_model.columns=['bucket-range', 'No. of Policies', 'TOTAL SA', 'TOTAL ANP', 'NUMBER OF' +claims_or_voids,'SA'+claims_or_voids, 'ANP'+claims_or_voids, 'SA/ANP']

    combined_model['bucket-range'] = combined_model['bucket-range'].astype('O')

    return combined_model

def opt_binning_categorical (data, variable_name, target_column_name):

    df = data.copy()

    optb = OptimalBinning(name=variable_name, dtype='categorical', solver="mip", cat_cutoff = 0.05, special_codes=["MISSING", -99, "NA"])

    optb.fit(df[variable_name], df[target_column_name])

    binning_table = optb.binning_table

    display(binning_table.build())

    binning_table.plot(metric="woe")

    #cat_cutoff 0.05, special_codes=['MISSING', -99, 'NA'], special_codes=['MISSING, -99, 'NA

def opt_binning_numerical(data, varaible_name, target_column_name):

    df = data.copy()

    optb = OptimalBinning(name=variable_name, dtype='numerical', solver="cp", monotonic_trend="auto_asc_desc", special_codes= ['MISSING',-99, 'ΝΑ'])

    optb.fit(df[variable_name], df [target_column_name])

    binning_table = optb.binning_table

    display(binning_table.build())

    binning_table.plot(metric="woe")

def bucket_maker(x, input_df):
    min_prob_list = input_df['min_prob'].tolist()
    max_prob_list = [1.0]+input_df['min_prob'].tolist()[0:-1]
    min_prob_list[-1] = 0.0
    bucket_list = input_df.index.tolist()
    for i, (f,s) in enumerate(zip(min_prob_list, max_prob_list)):
        if x['prob'] > f and x['prob'] <= s:
            return bucket_list[i]
        elif x['prob'] == 0:
            return bucket_list[-1]

def ks_base_val_wamt (y,y_proba_list, model_data=None, polnum_list=[], vars_to_add=[], input_df=None, groups=20):

    data= pd.DataFrame()

    data['target'] =y

    data['prob'] =y_proba_list

    # data[amt_var_name]=amt_var_data

    # target_amt = amt_var_name+"_target"

    # data[target_amt] = data[amt_var_name]*data['target']

    data['target0'] = 1 - data['target']

    data['bucket'] = data.apply(lambda row: bucket_maker(row, input_df), axis=1)

    data['POLICY_NUMBER']=polnum_list

    for item in vars_to_add:
        data[item]=model_data[item].tolist()

    data = data.sort_values(by="bucket", ascending=False).reset_index(drop=True)

    bucket_groups = len(pd.unique(data['bucket']))

    grouped = data.groupby('bucket', as_index = False)

    kstable = pd.DataFrame()

    kstable['min_prob'] = grouped.min()['prob']

    kstable['max_prob'] = grouped.max()['prob']

    kstable['events'] = grouped.sum()['target']

    kstable['nonevents'] = grouped.sum()['target0']

    # kstable[amt_var_name] = grouped.sum()[amt_var_name]

    # kstable[target_amt] = grouped.sum()[target_amt]

    kstable = kstable.sort_values(by="min_prob", ascending=False).reset_index(drop = True)

    n = len(kstable)
    
    kstable['Decile'] = list(range(n, 0, -1))

    kstable['total_obs'] = kstable['events'] +kstable['nonevents']

    kstable['event_rate'] = list(map(lambda x,y: x/(x+y), kstable['events'], kstable['nonevents']))

    kstable['nonevent_rate'] = list(map(lambda x,y: y/(x+y), kstable['events'], kstable['nonevents']))

    kstable['%event'] = (kstable.events / data['target'].sum())

    kstable['%nonevent'] = (kstable.nonevents / data['target0'].sum())

    kstable['%total_obs'] = kstable['total_obs'].map(lambda x: round(x/kstable['total_obs'].sum(),3))

    kstable['cum_event']= (kstable.events).cumsum()

    kstable['cum_nonevent']=(kstable.nonevents).cumsum()

    kstable['cum_totalobs']=(kstable.total_obs).cumsum()

    kstable['cum_event_rate'] = list(map(lambda x,y: x/(x+y), kstable['cum_event'], kstable['cum_nonevent']))

    kstable['%cum_event']=(kstable.events / data['target'].sum()).cumsum()

    kstable['%cum_nonevent']=(kstable.nonevents / data['target0'].sum()).cumsum()

    kstable['%cum_totalobs']=round(kstable['cum_totalobs']/kstable['total_obs'].sum(),3)

    kstable['KS'] = np.round(kstable['%cum_event']-kstable['%cum_nonevent'], 3) * 100

    kstable.index = sorted(data['bucket'].unique().tolist(), reverse=True)

    kstable.index.rename('Decile', inplace=True)

    kstable['true_pos'] = kstable['cum_event']

    kstable['false_pos'] = kstable['cum_nonevent']

    kstable['true_neg'] = list(map(lambda x: (kstable ['nonevents'].sum())-x, kstable['false_pos']))

    kstable['false_neg'] = list(map(lambda x: (kstable['events'].sum())-x,kstable['true_pos']))

    kstable['Precision'] = list(map(lambda x,y: x/(x+y), kstable['true_pos'], kstable['false_pos']))

    kstable['Recall'] = list(map(lambda x,y: x/(x+y), kstable['true_pos'], kstable['false_neg']))

    sample_rate = round(kstable['events'].sum() / kstable['total_obs'].sum(),6)

    print(sample_rate)

    kstable['lift'] = round(kstable['cum_event_rate']/sample_rate, 2)

    # kstable['%'+amt_var_name] = (kstable[amt_var_name] / data [amt_var_name].sum())

    # kstable['%'+target_amt]=(kstable[target_amt] / data[target_amt].sum())

    # kstable['%cum_'+amt_var_name]=(kstable[amt_var_name] / data[amt_var_name].sum()).cumsum()

    # kstable['%cum_'+target_amt]=(kstable[target_amt] / data[target_amt].sum()).cumsum()

    print(kstable.head(2))

    ks = round(max(kstable['KS']),2)

    print(" \n KS is " + str(ks)+"%"+ " at decile " + str((kstable.index[kstable['KS']==max(kstable['KS'])][0])))

    return data, kstable

def transform_with_woe(df, woe_dict, num_features, cat_features):
    df_woe = df.copy()

    # Handle numerical features
    for feature in num_features:
        if feature not in woe_dict:
            continue

        feature_map = woe_dict[feature]
        def get_woe_value(val):
            if pd.isna(val):
                return next(item['WoE'] for item in feature_map if item['Bin'] == 'Missing')
            for bin_def in feature_map:
                bin_str = bin_def['Bin']
                woe_val = bin_def['WoE']
                if bin_str == 'Special' and val in ["MISSING", -99, "NA"]:
                    return woe_val
                if bin_str.startswith("(") or bin_str.startswith("["):
                    left_incl = bin_str[0] == "["
                    right_incl = bin_str[-1] == "]"
                    left, right = bin_str[1:-1].split(", ")
                    left = float('-inf') if left == '-inf' else float(left)
                    right = float('inf') if right == 'inf' else float(right)
                    if ((val > left) if not left_incl else (val >= left)) and \
                       ((val < right) if not right_incl else (val <= right)):
                        return woe_val
            return np.nan
        df_woe[feature] = df_woe[feature].apply(get_woe_value)

    # Handle categorical features
    for feature in cat_features:
        if feature not in woe_dict:
            continue

        feature_map = woe_dict[feature]
        def get_woe_value(val):
            if pd.isna(val):
                return next(item['WoE'] for item in feature_map if item['Bin'] == 'Missing')
            for bin_def in feature_map:
                bin_val = bin_def['Bin']
                if bin_val == 'Special' and val in ["MISSING", -99, "NA"]:
                    return bin_def['WoE']
                if bin_val.startswith("[") and bin_val.endswith("]"):
                    categories = eval(bin_val)
                    if not isinstance(categories, list):
                        categories = [categories]
                    if val in categories:
                        return bin_def['WoE']
            return np.nan
        df_woe[feature] = df_woe[feature].apply(get_woe_value)

    return df_woe


def transform_with_woe_from_file(df, woe_file_path, num_features, cat_features):
    """Loads the WOE dictionary from a joblib file and applies transformation."""
    woe_dict = joblib.load(woe_file_path)
    return transform_with_woe(df, woe_dict, num_features, cat_features)


def plot_roc_auc(
    x, y, y_train, X_train_new, log_fit,
    save_path=None, title="ROC Curves"
):
    """
    Plot ROC curves for train and OOT datasets with gradient styling.
    
    Parameters
    ----------
    x : array-like
        True labels for OOT set.
    y : array-like
        Features for OOT set.
    y_train : array-like
        True labels for training set.
    X_train_new : array-like
        Features for training set.
    log_fit : estimator
        Fitted classifier with `predict_proba`.
    save_path : str, optional
        File path to save the plot.
    title : str, default="ROC Curves"
        Title of the plot.
    """
    
    # Compute ROC curve and AUC for train
    fpr_train, tpr_train, _ = roc_curve(y_train, log_fit.predict_proba(X_train_new)[:, 1])
    auc_train = auc(fpr_train, tpr_train)
    
    # Compute ROC curve and AUC for OOT
    fpr_oot, tpr_oot, _ = roc_curve(x, log_fit.predict_proba(y)[:, 1])
    auc_oot = auc(fpr_oot, tpr_oot)
    
    # Define gradients
    insta_cmap = LinearSegmentedColormap.from_list(
        "insta_grad", ["#feda75", "#fa7e1e", "#d62976", "#962fbf", "#4f5bd5"]
    )
    teal_cmap = LinearSegmentedColormap.from_list(
        "teal_grad", ["#a7ffeb", "#26c6da", "#009688", "#004d40"]
    )
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    def plot_gradient(fpr, tpr, cmap, lw=2):
        """Draw ROC as gradient line using LineCollection."""
        points = np.array([fpr, tpr]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        lc = LineCollection(
            segments, cmap=cmap, norm=plt.Normalize(0, 1),
            linewidth=lw, alpha=1.0, capstyle='round'
        )
        lc.set_array(np.linspace(0, 1, len(segments)))
        ax.add_collection(lc)
    
    # Train ROC
    plot_gradient(fpr_train, tpr_train, insta_cmap, lw=1.3)
    # OOT ROC
    plot_gradient(fpr_oot, tpr_oot, teal_cmap, lw=1.3)
    
    # Diagonal baseline
    ax.plot([0, 1], [0, 1], linestyle='--', lw=1.2, color='gray', alpha=0.7)
    
    # Formatting
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3, linestyle="--")
    
    # Legend
    proxy_train = Line2D([0], [0], color="#d62976", lw=2)
    proxy_oot   = Line2D([0], [0], color="#009688", lw=2)
    ax.legend(
        [proxy_train, proxy_oot],
        [f"Train ROC (AUC = {auc_train:.2f})", f"OOT ROC (AUC = {auc_oot:.2f})"],
        loc="lower right", fontsize=11
    )
    
    # Save (optional)
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        print(f"ROC curve saved: {save_path}")
    
    plt.show() 


# def plot_ks_simple(kstable, output_folder, filename="ks_curve.png", title="KS Curve", show=True):
#     """
#     Simple KS curve plot with correct max distance calculation
#     """
#     # Fix the ordering for positive slope
#     ksdata = kstable.copy()
    
#     # Check which order gives positive slope for events
#     slope_asc = ksdata.sort_index()["%cum_event"].iloc[-1] - ksdata.sort_index()["%cum_event"].iloc[0]
#     slope_desc = ksdata.sort_index(ascending=False)["%cum_event"].iloc[-1] - ksdata.sort_index(ascending=False)["%cum_event"].iloc[0]
    
#     if slope_desc > slope_asc:
#         ksdata = ksdata.sort_index(ascending=False)
#     else:
#         ksdata = ksdata.sort_index(ascending=True)
    
#     # Calculate KS difference correctly
#     ks_diff = abs(ksdata["%cum_event"] - ksdata["%cum_nonevent"])
#     max_ks = ks_diff.max()
#     max_ks_idx = ks_diff.idxmax()
    
#     # Find the position in the sorted data for plotting
#     max_ks_position = list(ksdata.index).index(max_ks_idx)
    
#     # Create plot
#     plt.figure(figsize=(10, 6))
    
#     x_positions = range(len(ksdata))
    
#     # Plot the curves
#     plt.plot(x_positions, ksdata["%cum_event"], 
#              label="Cumulative Event %", color="teal", linewidth=2, marker='o')
#     plt.plot(x_positions, ksdata["%cum_nonevent"], 
#              label="Cumulative Non-Event %", color="pink", linewidth=2, marker='s')
#     plt.plot(x_positions, ks_diff, 
#              label="KS Difference", color="purple", linestyle="--", linewidth=2)
    
#     # Get the cumulative values at max KS point for vertical line
#     cum_event_at_max = ksdata.iloc[max_ks_position]["%cum_event"]
#     cum_nonevent_at_max = ksdata.iloc[max_ks_position]["%cum_nonevent"]
    
#     # Draw vertical line showing the maximum distance
#     plt.axvline(x=max_ks_position, color='black', linestyle=':', linewidth=2, alpha=0.7)
    
#     # Draw horizontal line connecting the two curves at max KS point
#     plt.plot([max_ks_position, max_ks_position], [cum_event_at_max, cum_nonevent_at_max], 
#              color='red', linewidth=1.5, alpha=0.8, label=f'Max KS Distance')
    
#     # Mark the points on both curves
#     plt.scatter(max_ks_position, cum_event_at_max, color="blue", s=100, zorder=10, edgecolors='black')
#     plt.scatter(max_ks_position, cum_nonevent_at_max, color="red", s=100, zorder=10, edgecolors='black')
    
#     # Add text annotation showing decile number and KS score
#     plt.text(max_ks_position, 0.95, f'Decile {max_ks_idx}', 
#              ha='center', va='bottom', fontsize=12,
#              bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))
    
#     plt.text(max_ks_position, 0.87, f'Max KS = {max_ks:.3f}\n({max_ks*100:.1f}%)', 
#              ha='center', va='bottom', fontsize=11,
#              bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))
    
#     plt.title(title, fontsize=14)
#     plt.xlabel("Deciles", fontsize=12)
#     plt.ylabel("Cumulative %", fontsize=12)
#     plt.legend()
#     plt.grid(True, alpha=0.3)
    
#     # Set x-axis labels to show decile numbers
#     plt.xticks(x_positions[::2], [str(idx) for idx in ksdata.index[::2]])
#     plt.ylim(0, 1.05)
    
#     # Save
#     save_path = os.path.join(output_folder, filename)
#     plt.savefig(save_path, bbox_inches="tight", dpi=300)
#     print(f"KS curve saved: {save_path}")
#     print(f"Max KS: {max_ks:.3f} ({max_ks*100:.1f}%) at decile {max_ks_idx}")
    
#     if show:
#         plt.show()
#     plt.close()
    
#     return max_ks, max_ks_idx


# def plot_ks_train_test_with_origin(train_kstable, test_kstable, output_folder, filename="ks_curve_train_test.png", 
#                        title="KS Curve: Train vs Test", show=True):
#     """
#     KS curve plots for Train and Test datasets, side by side.
#     Starts from origin, decile numbers are changed
#     Returns max KS and decile for both datasets.
#     """
#     def prepare_ksdata(kstable):
#         ksdata = kstable.copy().reset_index(drop=True)
#         start = pd.DataFrame({"%cum_event": [0], "%cum_nonevent": [0]})
#         end = pd.DataFrame({"%cum_event": [1], "%cum_nonevent": [1]})
#         ksdata = pd.concat([start, ksdata, end], ignore_index=True)
#         return ksdata
    
#     # Prepare train and test
#     train_data = prepare_ksdata(train_kstable)
#     test_data = prepare_ksdata(test_kstable)
    
#     # Compute KS stats
#     train_data["ks_diff"] = abs(train_data["%cum_event"] - train_data["%cum_nonevent"])
#     test_data["ks_diff"] = abs(test_data["%cum_event"] - test_data["%cum_nonevent"])
    
#     train_max_ks = train_data["ks_diff"].max()
#     test_max_ks = test_data["ks_diff"].max()
#     train_max_decile = train_data["ks_diff"].idxmax()
#     test_max_decile = test_data["ks_diff"].idxmax()
    
#     # Plot side-by-side
#     fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    
#     # ---- Train Plot ----
#     ax = axes[0]
#     x_vals = range(len(train_data))
#     ax.plot(x_vals, train_data["%cum_event"], label="% Cum Event", color="teal", linewidth=2, marker='o')
#     ax.plot(x_vals, train_data["%cum_nonevent"], label="% Cum Non-Event", color="skyblue", linewidth=2, marker='s')
#     ax.plot(x_vals, train_data["ks_diff"], label="KS Distance", color="darkblue", linewidth=2, linestyle="--")
    
#     # Highlight max KS train
#     ax.axvline(train_max_decile, color="darkblue", linestyle=":", linewidth=1.5)
#     ax.text(train_max_decile, train_max_ks, f"KS={train_max_ks:.3f}", 
#             color="darkblue", ha="left", va="bottom", fontsize=10)
    
#     ax.set_title("Train KS Curve", fontsize=13)
#     ax.set_xlabel("Deciles", fontsize=12)
#     ax.set_ylabel("Cumulative %", fontsize=12)
#     ax.set_xlim(0, len(train_data)-1)
#     ax.set_ylim(0, 1.05)
#     ax.set_xticks(range(len(train_data)))
#     ax.grid(True, alpha=0.3)
#     ax.legend()
    
#     # ---- Test Plot ----
#     ax = axes[1]
#     x_vals = range(len(test_data))
#     ax.plot(x_vals, test_data["%cum_event"], label="% Cum Event", color="pink", linewidth=2, marker='o')
#     ax.plot(x_vals, test_data["%cum_nonevent"], label="% Cum Non-Event", color="maroon", linewidth=2, marker='s')
#     ax.plot(x_vals, test_data["ks_diff"], label="KS Distance", color="orange", linewidth=2, linestyle="--")
    
#     # Highlight max KS test
#     ax.axvline(test_max_decile, color="orange", linestyle=":", linewidth=1.5)
#     ax.text(test_max_decile, test_max_ks, f"KS={test_max_ks:.3f}", 
#             color="orange", ha="left", va="bottom", fontsize=10)
    
#     ax.set_title("Test KS Curve", fontsize=13)
#     ax.set_xlabel("Deciles", fontsize=12)
#     ax.set_xlim(0, len(test_data)-1)
#     ax.set_ylim(0, 1.05)
#     ax.set_xticks(range(len(test_data)))
#     ax.grid(True, alpha=0.3)
#     ax.legend()
    
#     # Main Title
#     fig.suptitle(title, fontsize=15, y=1.02)
    
#     plt.tight_layout()
    
#     # Save
#     save_path = os.path.join(output_folder, filename)
#     plt.savefig(save_path, bbox_inches="tight", dpi=300)
#     print(f"KS curve saved: {save_path}")
#     print(f"Train: Max KS = {train_max_ks:.3f} at decile {train_max_decile}")
#     print(f"Test:  Max KS = {test_max_ks:.3f} at decile {test_max_decile}")
    
#     if show:
#         plt.show()
#     plt.close()
    
#     return train_max_ks, train_max_decile, test_max_ks, test_max_decile


# def plot_ks_train_test(train_kstable, test_kstable, output_folder, filename="ks_curve_train_test.png", 
#                        title="KS Curve: Train vs Test", show=True):
#     """
#     KS curve plot for Train and Test datasets with max KS distance lines.
#     One graph, 4 plots
#     Returns max KS and decile for both datasets.
#     """
#     def prepare_ksdata(kstable):
#         ksdata = kstable.copy().reset_index(drop=True)
#         start = pd.DataFrame({"%cum_event":[0], "%cum_nonevent":[0]})
#         end = pd.DataFrame({"%cum_event":[1], "%cum_nonevent":[1]})
#         ksdata = pd.concat([start, ksdata, end], ignore_index=True)
#         return ksdata
    
#     # Prepare train and test
#     train_data = prepare_ksdata(train_kstable)
#     test_data = prepare_ksdata(test_kstable)
    
#     # Compute KS stats
#     train_data["ks_diff"] = abs(train_data["%cum_event"] - train_data["%cum_nonevent"])
#     test_data["ks_diff"] = abs(test_data["%cum_event"] - test_data["%cum_nonevent"])
#     train_max_ks = train_data["ks_diff"].max()
#     test_max_ks = test_data["ks_diff"].max()
#     train_max_decile = train_data["ks_diff"].idxmax()
#     test_max_decile = test_data["ks_diff"].idxmax()
    
#     # Plot
#     plt.figure(figsize=(10, 6))
#     train_x = range(len(train_data))
#     test_x = range(len(test_data))
    
#     # Train curves
#     plt.plot(train_x, train_data["%cum_event"], label="Train - Event %", color="teal", linewidth=2, marker='o')
#     plt.plot(train_x, train_data["%cum_nonevent"], label="Train - Non-Event %", color="skyblue", linewidth=2, marker='s')
#     plt.plot(train_x, train_data["ks_diff"], label="Train - KS Distance", color="darkblue", linewidth=2, linestyle="--")
    
#     # Test curves
#     plt.plot(test_x, test_data["%cum_event"], label="Test - Event %", color="pink", linewidth=2, marker='o')
#     plt.plot(test_x, test_data["%cum_nonevent"], label="Test - Non-Event %", color="maroon", linewidth=2, marker='s')
#     plt.plot(test_x, test_data["ks_diff"], label="Test - KS Distance", color="orange", linewidth=2, linestyle="--")
    
#     # Highlight max KS train
#     plt.axvline(train_max_decile, color="darkblue", linestyle=":", linewidth=1.5)
#     plt.text(train_max_decile, train_max_ks, f"Train KS={train_max_ks:.3f}", 
#              color="darkblue", ha="left", va="bottom", fontsize=10, rotation=0)
    
#     # Highlight max KS test
#     plt.axvline(test_max_decile, color="orange", linestyle=":", linewidth=1.5)
#     plt.text(test_max_decile, test_max_ks, f"Test KS={test_max_ks:.3f}", 
#              color="orange", ha="left", va="bottom", fontsize=10, rotation=0)
    
#     # Cosmetics
#     plt.title(title, fontsize=14)
#     plt.xlabel("Deciles", fontsize=12)
#     plt.ylabel("Cumulative %", fontsize=12)
#     plt.legend()
#     plt.grid(True, alpha=0.3)
    
#     max_len = max(len(train_data), len(test_data))
#     plt.xlim(0, max_len - 1)
#     plt.ylim(0, 1.05)
#     plt.xticks(range(max_len), [str(idx) for idx in range(max_len)])
    
#     # Save
#     save_path = os.path.join(output_folder, filename)
#     plt.savefig(save_path, bbox_inches="tight", dpi=300)
#     print(f"KS curve saved: {save_path}")
#     print(f"Train: Max KS = {train_max_ks:.3f} at decile {train_max_decile}")
#     print(f"Test:  Max KS = {test_max_ks:.3f} at decile {test_max_decile}")
    
#     if show:
#         plt.show()
#     plt.close()
    
#     return train_max_ks, train_max_decile, test_max_ks, test_max_decile



def plot_ks_train_test(train_kstable, test_kstable, output_folder, filename="ks_curve_train_test.png", 
                       title="KS Curve: Train vs Test", show=True):
    """
    KS curve plots for Train and Test datasets, side by side.
    Returns max KS and decile for both datasets.
    """
    def prepare_ksdata(kstable):
        ksdata = kstable.copy().reset_index(drop=True)
        # Sort by decile in descending order (start from highest decile 10)
        ksdata = ksdata.sort_values('Decile', ascending=False).reset_index(drop=True)
        return ksdata
    
    # Prepare train and test data
    train_data = prepare_ksdata(train_kstable)
    test_data = prepare_ksdata(test_kstable)
    
    # Compute KS stats
    train_data["ks_diff"] = abs(train_data["%cum_event"] - train_data["%cum_nonevent"])
    test_data["ks_diff"] = abs(test_data["%cum_event"] - test_data["%cum_nonevent"])
    
    # Find max KS
    train_max_ks = train_data["ks_diff"].max()
    test_max_ks = test_data["ks_diff"].max()
    
    # Find the decile where max KS occurs
    train_max_idx = train_data["ks_diff"].idxmax()
    test_max_idx = test_data["ks_diff"].idxmax()
    train_max_decile = train_data.iloc[train_max_idx]["Decile"]
    test_max_decile = test_data.iloc[test_max_idx]["Decile"]
    
    # Create proper x-axis values using decile numbers
    train_x_vals = train_data["Decile"].values
    test_x_vals = test_data["Decile"].values
    
    # Plot side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    
    # ---- Train Plot ----
    ax = axes[0]
    ax.plot(train_x_vals, train_data["%cum_event"], label="% Cum Event", 
            color="teal", linewidth=2, marker='o')
    ax.plot(train_x_vals, train_data["%cum_nonevent"], label="% Cum Non-Event", 
            color="skyblue", linewidth=2, marker='s')
    ax.plot(train_x_vals, train_data["ks_diff"], label="KS Distance", 
            color="darkblue", linewidth=2, linestyle="--")
    
    # Highlight max KS train
    ax.axvline(train_max_decile, color="darkblue", linestyle=":", linewidth=1.5)
    ax.text(train_max_decile, train_max_ks + 0.02, f"KS={train_max_ks:.3f}\nDecile {int(train_max_decile)}", 
            color="darkblue", ha="center", va="bottom", fontsize=10)
    
    ax.set_title("Train KS Curve", fontsize=13)
    ax.set_xlabel("Deciles", fontsize=12)
    ax.set_ylabel("Cumulative %", fontsize=12)
    ax.set_xlim(max(train_x_vals), 1)  # Reverse x-axis to start from decile 10
    ax.set_ylim(0, 1.05)
    ax.set_xticks(train_x_vals)
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # ---- Test Plot ----
    ax = axes[1]
    ax.plot(test_x_vals, test_data["%cum_event"], label="% Cum Event", 
            color="pink", linewidth=2, marker='o')
    ax.plot(test_x_vals, test_data["%cum_nonevent"], label="% Cum Non-Event", 
            color="maroon", linewidth=2, marker='s')
    ax.plot(test_x_vals, test_data["ks_diff"], label="KS Distance", 
            color="orange", linewidth=2, linestyle="--")
    
    # Highlight max KS test
    ax.axvline(test_max_decile, color="orange", linestyle=":", linewidth=1.5)
    ax.text(test_max_decile, test_max_ks + 0.02, f"KS={test_max_ks:.3f}\nDecile {int(test_max_decile)}", 
            color="orange", ha="center", va="bottom", fontsize=10)
    
    ax.set_title("Test KS Curve", fontsize=13)
    ax.set_xlabel("Deciles", fontsize=12)
    ax.set_xlim(max(test_x_vals), 1)  # Reverse x-axis to start from decile 10
    ax.set_ylim(0, 1.05)
    ax.set_xticks(test_x_vals)
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Main Title
    fig.suptitle(title, fontsize=15, y=1.02)
    
    plt.tight_layout()
    
    # Save
    save_path = os.path.join(output_folder, filename)
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    print(f"KS curve saved: {save_path}")
    print(f"Train: Max KS = {train_max_ks:.3f} at decile {int(train_max_decile)}")
    print(f"Test:  Max KS = {test_max_ks:.3f} at decile {int(test_max_decile)}")
    
    if show:
        plt.show()
    plt.close()
    
    return train_max_ks, train_max_decile, test_max_ks, test_max_decile

def get_params_new(data, var, num_cols, cat_cols, prebinned_cols=None):

    binning_params_dict = {}
    if prebinned_cols is None:
        prebinned_cols = []

    if var in prebinned_cols:
        binning_params_dict[var] = {"dtype": "numerical", "status": "prebinned_no_binning"}

    elif var in num_cols:
        binning_params_dict[var] = {
            "dtype": "numerical",
            "solver": "mip",
            "monotonic_trend": "auto_asc_desc",
            "special_codes": ["MISSING", -99, "NA"]
        }

    elif var in cat_cols:
        binning_params_dict[var] = {
            "dtype": "categorical",
            "solver": "mip",
            "cat_cutoff": 0.05,
            "special_codes": ["MISSING", -99, "NA"]
        }

    else:
        print("No Binning")

    return binning_params_dict


def classify_risk(df, bucket_col="bucket"):
    """
    Classify rows into risk groups based on 10-bucket (decile) ranking.
    
    - Buckets 8–10 -> High Risk
    - Buckets 3-7  -> Medium Risk
    - Buckets 1–2  -> Low Risk

    Args:
        df (pd.DataFrame): Input dataframe containing a bucket column.
        bucket_col (str): Name of the bucket column. Default is 'bucket'.

    Returns:
        pd.DataFrame: DataFrame with an added 'Risk' column.
    """
    def risk_label(val):
        if val >= 8:
            return "High Risk"
        elif val >= 3:
            return "Medium Risk"
        else:
            return "Low Risk"

    df = df.copy()
    df["Risk"] = df[bucket_col].apply(risk_label)
    return df


def assign_bucket(prob, tr_ksn):
    possible_buckets = tr_ksn[tr_ksn['min_prob']<=prob]["Decile"]
    return possible_buckets.max() if not possible_buckets.empty else 100


def predict_from_csv(
    csv_path,
    model_features,
    transformer,
    model,
    assign_bucket_fn=None,
    risk_classifier_fn=None,
    bucket_params=None,
    output_path=None,
    threshold=0.05
):
    """
    Run predictions from a CSV file and optionally save results.

    Parameters
    ----------
    csv_path : str
        Path to the input CSV file.
    model_features : list[str]
        List of features required for prediction.
    transformer : object
        Transformer with a `.transform(X, ...)` method (e.g., WOE transformer).
    model : object
        Trained model with `predict_proba(X)` method.
    assign_bucket_fn : callable, optional
        Function for bucket assignment, signature: f(prob, **bucket_params).
    risk_classifier_fn : callable, optional
        Function for classifying risk, signature: f(df).
    bucket_params : dict, optional
        Extra parameters passed to `assign_bucket_fn`.
    output_path : str, optional
        If provided, save predictions to this path.
    threshold : float, default=0.5
        Threshold for converting probability into binary prediction.

    Returns
    -------
    pd.DataFrame
        DataFrame containing predictions (and optional bucket/risk columns).
    """

    # Load CSV test file
    df = pd.read_csv(csv_path)

    # Select model features
    X_test = df[model_features]

    # Apply transformation
    X_transformed = transformer.transform(X_test, metric="woe")

    # Get prediction probability
    df["prob"] = model.predict_proba(X_transformed)[:, 1]

    # Default binary prediction
    df["default_pred"] = (df["prob"] >= threshold).astype(int)

    # Assign bucket (if provided)
    if assign_bucket_fn is not None:
        params = bucket_params or {}
        df["bucket"] = df["prob"].apply(lambda p: assign_bucket_fn(p, **params))

    # Assign risk (if provided)
    if risk_classifier_fn is not None:
        df = risk_classifier_fn(df)

    # Save results if requested
    if output_path:
        df.to_csv(output_path, index=False)
        print(f"Results saved to {output_path}")

    # Dynamically build return columns
    cols_to_return = ["APPLICATION_NUMBER", "prob", "default_pred"]
    if "bucket" in df.columns:
        cols_to_return.append("bucket")
    if "Risk" in df.columns:
        cols_to_return.append("Risk")

    return df[cols_to_return]

## For testing notebook
def extract_datetime(folder_name: str):
    """
    Parse timestamp embedded in folder names like:
      .../_v39_1527_AG_auto_loan
      .../_v49_156_AG_auto_loan
      .../_v2108_1910_AG_auto_loan

    date_part after `_v` can be 2, 3, or 4 digits:
      - 4 digits: DDMM
      - 3 digits: DD M
      - 2 digits: D M

    time_part can be 3 or 4 digits:
      - 4 digits: HHMM
      - 3 digits: HMM  (e.g., 156 -> 01:56)
    """
    m = re.search(r'_v(\d{2,4})_(\d{3,4})_AG_auto_loan', folder_name)
    if not m:
        return None

    date_part, time_part = m.groups()
    # ---- date ----
    if len(date_part) == 4:
        day = int(date_part[:2])
        month = int(date_part[2:])
    elif len(date_part) == 3:
        day = int(date_part[:2])
        month = int(date_part[2])
    elif len(date_part) == 2:
        day = int(date_part[0])
        month = int(date_part[1])
    else:
        return None

    # ---- time ----
    if len(time_part) == 4:
        hour = int(time_part[:2])
        minute = int(time_part[2:])
    elif len(time_part) == 3:
        hour = int(time_part[0])
        minute = int(time_part[1:])
    else:
        return None

    # basic validation
    if not (1 <= month <= 12 and 1 <= day <= 31 and 0 <= hour <= 23 and 0 <= minute <= 59):
        return None

    try:
        return datetime(datetime.now().year, month, day, hour, minute)
    except ValueError:
        return None

## For testing notebook
def get_latest_model_files(latest_folder):
    """
    From the latest fraud model folder, return the paths for:
      - fraud_woe_*.joblib
      - trained_model_params_*.joblib
      - data_ksn_tr_*_SS.csv
    
    Args:
        latest_folder (str): Path to the latest fraud model folder.
    
    Returns:
        dict: Dictionary with keys 'woe', 'model', 'ksn'
    """
    patterns = {
        "woe": os.path.join(latest_folder, "auto_default_woe*.joblib"),
        "model": os.path.join(latest_folder, "trained_model_params_*.joblib"),
        "ksn": os.path.join(latest_folder, "data_ksn_tr_*.csv"),
    }

    results = {}
    for key, pattern in patterns.items():
        files = glob.glob(pattern)
        if not files:
            raise FileNotFoundError(f"No file found for pattern: {pattern}")
        results[key] = max(files, key=os.path.getmtime)  # pick latest if multiple

    return results
	

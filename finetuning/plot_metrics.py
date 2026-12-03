# plot_metrics.py plots results from csv in csar/metrics/.../

# To Use: python finetuning/plot_metrics.py <sll_vx>
# where x is the version number up to the run you wanna plot
#only needs a csv called comparison.csv in the folder csar/metrics/sll_vx


import json
import argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

CLASSES = ['KCHI','OCH','MAL','FEM']

DEFAULT_BASE = Path("/mnt/na1/eecs/srdesign/csar/metrics")

#simple helper functions to group bars and save plts ----------------------------------------

def grouped_bars(ax,df,val_cols,labels=None):
    #Created a grouped bar for each of the 4 classes
    number_of_models = len(df)
    bar_width = 0.8 / number_of_models
    
    # for each of the models (run 1 , baseline, etc. )
    for model_i, (_,row) in enumerate(df.iterrows()): 
        bar_pos = []

        for cluster_i in range(len(val_cols)):
            cluster_left = cluster_i -.4 
            offset = model_i * bar_width
            bar_center = cluster_left + offset + bar_width/2
            bar_pos.append(bar_center)

        bar_heights = []

        for col in val_cols: 
            value = row[col]
            bar_heights.append(value)
        
        ax.bar(bar_pos, bar_heights, width=bar_width, label=row['model'])


    ax.set_xticks(range(len(val_cols)))
    ax.set_xticklabels(labels or val_cols)
    ax.legend()

def save(fig,path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


#simple helper functions to group bars and save plts ----------------------------------------


#Plot Functions ----------------------------------------
def plot_der(df,out):

    pooled = df[df['group'] == 'all'].set_index('model')

    parts = [
            ('DER_miss', 'Missed Speech'),
            ('DER_FA', 'False Alarm'),
            ('DER_confusion', 'Confusion')

        ]  
    fig,ax =plt.subplots(figsize=(10,5))

    bottom = pd.Series(0, index=pooled.index)

#
    for col, name in parts: 
        ax.bar(pooled.index, pooled[col], bottom = bottom, label = name)
        bottom = pooled[col] + bottom 

    ax.set_title('Diarization Error Rate (DER) Pooled By Model')
    ax.set_ylabel('Percentage of Total Speech Data')
    ax.legend()

    save(fig,out / 'der_comparison.png')


def plot_class_scores(df,out):
    #F1, Percision, Recall for all the classes pooled by model
    pooled = df[df['group'] == 'all']

    scores = [
        ('F1', 'F1 Score'),
        ('P', 'Precision'),
        ('R', 'Recall')
            ]

    for col_prefix, name in scores: 
        cols = []

        #combine prefix F1,P or R with the 4 class types
        for speaker_class in CLASSES: 
            col_name = f"{col_prefix}_{speaker_class}"
            cols.append(col_name)
        
        labels = []
        #labels for 4 classes
        for speaker_class in CLASSES:
            labels.append(speaker_class)

        # For f1 theres also average for the 4 classes
        if col_prefix == 'F1':
            cols.append('AvgF1')
            labels.append('Average')
        
        fig,ax = plt.subplots(figsize=(10,5))
        grouped_bars(ax,pooled,cols,labels)
        ax.set_title(f"{name} For Each Class and Pooled by Model")

        save(fig,out / f"class_{name.lower()}_scores.png")

def plot_each_corpora_der(df,out):
    total_groups = df['group'].unique()

    groups = []

    # all group names except for all to look at individual corporas
    for group_name in total_groups: 
        if group_name != 'all':
            groups.append(group_name)

    if len(groups) >0: # safegaurd to make sure there is at least one corpora 
        
        group_rows = df[df['group'].isin(groups)]
        table = group_rows.pivot(index='group', columns='model', values='DER')

        fig,ax = plt.subplots(figsize=(10,5))
        table.plot(kind='bar',ax=ax)

        ax.set_title('Diarization Error Rate (DER) By Corpora and Each Model')
        ax.set_xlabel('Corpora')
        ax.set_ylabel('Percentage of Total Speech Data (Per Corpora)')
        ax.tick_params(axis='x', rotation=45)

        save(fig,out / 'der_by_corpora.png')

def plot_each_corpora_f1(df,out):
    total_groups = df['group'].unique()

    groups = []

    # all group names except for all to look at individual corporas
    for group_name in total_groups: 
        if group_name != 'all':
            groups.append(group_name)

    if len(groups) >0: # safegaurd to make sure there is at least one corpora 
        group_rows = df[df['group'].isin(groups)]
        table = group_rows.pivot(index='group', columns='model', values='AvgF1')

        fig,ax = plt.subplots(figsize=(10,5))
        table.plot(kind='bar',ax=ax)

        ax.set_title('F1 Score By Corpora and Each Model')
        ax.set_xlabel('Corpora')
        ax.set_ylabel('Average F1 Score (Per Corpora)')
        ax.tick_params(axis='x', rotation=45)

        save(fig,out / 'f1_by_corpora.png')

#Plot Functions ----------------------------------------


def resolve(run, base): 
    as_path = Path(run)
    if as_path.is_dir():
        return as_path
    return base / run

def main(): 
    #all arguments for run base path 
    parser = argparse.ArgumentParser(description="Plot metrics from a CSV file titled comparison.csv")
    parser.add_argument("run", help="run name (sll_v1,sll_v2, ect.) or path to run folder")
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE, help="base folder for runs of models")
    args = parser.parse_args()

    run_dir = resolve(args.run,args.base)

    csv_path = run_dir/'comparison.csv'
    if not csv_path.exists():
        print(f"ERROR: No comparison.csv file in run directory {run_dir}")
        return
    df = pd.read_csv(csv_path)

    out = run_dir / 'plots'

    #make dir or check plots dir exists
    out.mkdir(exist_ok=True, parents=True)

    plot_der(df,out)
    plot_class_scores(df,out)
    plot_each_corpora_der(df,out)
    plot_each_corpora_f1(df,out)

    print(f"Plots saved to {out}")

if __name__ == "__main__":
    main()

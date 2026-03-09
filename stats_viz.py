import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import logging

def generate_stats(df, output_path):
    """
    Generates dataset statistics and saves to JSON.
    """
    stats = {
        "total_images": len(df),
        "categories": {},
        "class_counts": {}
    }
    
    for category in df['category'].unique():
        cat_df = df[df['category'] == category]
        stats["categories"][category] = len(cat_df)
        stats["class_counts"][category] = cat_df['class'].value_counts().to_dict()
        
    with open(output_path, 'w') as f:
        json.dump(stats, f, indent=4)
    
    return stats

def plot_distributions(df, output_dir):
    """
    Plots class distributions for each category.
    """
    os.makedirs(output_dir, exist_ok=True)
    categories = df['category'].unique()
    
    plt.style.use('ggplot')
    
    for category in categories:
        plt.figure(figsize=(12, 6))
        cat_df = df[df['category'] == category]
        sns.countplot(data=cat_df, x='class', order=cat_df['class'].value_counts().index)
        plt.title(f'Class Distribution - {category.title()}')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{category}_distribution.png'))
        plt.close()

def save_manifest(df, output_path):
    """
    Saves a clean manifest CSV.
    """
    df.to_csv(output_path, index=False)

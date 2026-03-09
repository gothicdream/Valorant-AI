import os
import shutil
import logging
import pandas as pd
from sklearn.model_selection import train_test_split

def normalize_label(label):
    """
    Normalizes class labels by removing whitespace, symbols, and numbering.
    """
    import re
    # Remove numbering like '1.', '2)', symbols, and extra whitespace
    label = re.sub(r'^\d+[\s\.\)]+', '', label)
    label = re.sub(r'[^\w\s]', '', label)
    return label.strip().title()

def create_split_structure(base_path, enforced_classes):
    """
    Creates the train/val/test folder structure for each class in the enforced list.
    """
    splits = ['train', 'val', 'test']
    for category, classes in enforced_classes.items():
        for cls_name in classes:
            for split in splits:
                path = os.path.join(base_path, category, split, cls_name)
                os.makedirs(path, exist_ok=True)

def restructure_dataset(df, source_dir, target_dir, mapping, enforced_classes, split_ratio=(0.7, 0.15, 0.15)):
    """
    Restructures the dataset into the defined categories and split.
    mapping: dict mapping raw labels to (category, normalized_name)
    """
    # Create structure
    create_split_structure(target_dir, enforced_classes)
    
    processed_data = []

    for index, row in df.iterrows():
        raw_path = os.path.join(os.path.dirname(source_dir), row['image_path'])
        raw_label = row['tag']
        
        # Check if label is in our mapping
        if raw_label in mapping:
            category, clean_name = mapping[raw_label]
            if clean_name in enforced_classes[category]:
                processed_data.append({
                    'source': raw_path,
                    'category': category,
                    'class': clean_name
                })

    # Convert to DF for easy splitting
    p_df = pd.DataFrame(processed_data)
    
    for (category, class_name), group in p_df.groupby(['category', 'class']):
        # Split per class to ensure balance
        train, temp = train_test_split(group, test_size=(1 - split_ratio[0]), random_state=42)
        val, test = train_test_split(temp, test_size=0.5, random_state=42)
        
        splits = {'train': train, 'val': val, 'test': test}
        
        for split_name, split_df in splits.items():
            dest_folder = os.path.join(target_dir, category, split_name, class_name)
            os.makedirs(dest_folder, exist_ok=True)
            
            for idx, item in split_df.iterrows():
                dest_path = os.path.join(dest_folder, os.path.basename(item['source']))
                try:
                    shutil.copy2(item['source'], dest_path)
                except Exception as e:
                    logging.error(f"Failed to copy {item['source']} to {dest_path}: {e}")

    return p_df

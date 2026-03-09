import os
import logging
import pandas as pd
import cleaner
import restructure
import stats_viz
from tqdm import tqdm

# --- CONFIGURATION ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(SCRIPT_DIR, "Data")
SOURCE_IMAGES = os.path.join(DATA_ROOT, "valorant_images")
DATASET_CSV = os.path.join(DATA_ROOT, "valorant_dataset.csv")
TARGET_DIR = os.path.join(SCRIPT_DIR, "dataset_clean")
REPORTS_DIR = os.path.join(SCRIPT_DIR, "reports")

MIN_RES = (128, 128)
SPLIT = (0.7, 0.15, 0.15)

ENFORCED_CLASSES = {
    "agents": ["Jett", "Sage", "Phoenix", "Reyna", "Omen", "Sova", "Raze", "Killjoy", "Cypher", "Breach", "Brimstone", 
               "Astra", "Harbor", "Fade", "Neon", "Skye", "Yoru", "Kayo", "Deadlock", "Iso", "Gekko", "Chamber"],
    "weapons": ["Vandal", "Phantom", "Operator", "Sheriff", "Spectre", "Guardian", "Bulldog", "Classic", "Frenzy", 
                "Ghost", "Stinger", "Marshal", "Ares", "Odin", "Judge", "Bucky", "Knife"],
    "maps": ["Ascent", "Bind", "Haven", "Split", "Icebox", "Breeze", "Fracture", "Pearl", "Lotus", "Sunset"]
}

# --- LOGGING SETUP ---
os.makedirs(REPORTS_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(REPORTS_DIR, "pipeline.log")),
        logging.StreamHandler()
    ]
)

def build_mapping(df):
    """
    Maps raw tags to categories and normalized names.
    """
    mapping = {}
    for tag in df['tag'].unique():
        norm = restructure.normalize_label(tag)
        found = False
        for cat, classes in ENFORCED_CLASSES.items():
            if norm in [c.title() for c in classes]:
                mapping[tag] = (cat, norm)
                found = True
                break
        if not found:
            logging.warning(f"Tag '{tag}' (normalized: '{norm}') could not be matched to a category.")
    return mapping

def main():
    logging.info("Starting Valorant Dataset Pipeline...")
    
    if not os.path.exists(DATASET_CSV):
        logging.error(f"CSV manifest not found at {DATASET_CSV}")
        return

    df = pd.read_csv(DATASET_CSV)
    logging.info(f"Loaded CSV with {len(df)} entries.")

    # 1. Clean & Validate
    valid_images = []
    skipped_corrupt = 0
    skipped_res = 0
    
    logging.info("Step 1: Cleaning & Validating images...")
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        img_path = os.path.join(DATA_ROOT, row['image_path'])
        if not os.path.exists(img_path):
            continue
            
        is_valid, reason = cleaner.validate_image(img_path, min_resolution=MIN_RES)
        if is_valid:
            valid_images.append(img_path)
        else:
            if "resolution" in reason.lower():
                skipped_res += 1
            else:
                skipped_corrupt += 1

    logging.info(f"Validation complete. Valid: {len(valid_images)}, Corrupt: {skipped_corrupt}, Low-res: {skipped_res}")

    # 2. Duplicate Detection
    logging.info("Step 2: Detecting duplicates...")
    duplicates = cleaner.find_duplicates(valid_images)
    logging.info(f"Found {len(duplicates)} duplicates.")
    clean_images = [img for img in valid_images if img not in duplicates]

    # Filter original DF to keep only clean images
    clean_paths_rel = [os.path.relpath(p, DATA_ROOT) for p in clean_images]
    df_clean = df[df['image_path'].isin(clean_paths_rel)].copy()

    # 3. Restructuring
    logging.info("Step 3: Restructuring dataset...")
    mapping = build_mapping(df_clean)
    processed_df = restructure.restructure_dataset(df_clean, SOURCE_IMAGES, TARGET_DIR, mapping, ENFORCED_CLASSES, split_ratio=SPLIT)

    # 4. Stats & Reports
    logging.info("Step 4: Generating statistics and visualizations...")
    stats = stats_viz.generate_stats(processed_df, os.path.join(REPORTS_DIR, "dataset_summary.json"))
    stats_viz.plot_distributions(processed_df, REPORTS_DIR)
    stats_viz.save_manifest(processed_df, os.path.join(REPORTS_DIR, "clean_manifest.csv"))

    logging.info(f"Pipeline complete! Clean dataset available at: {TARGET_DIR}")
    logging.info(f"Reports and visualizations available at: {REPORTS_DIR}")

if __name__ == "__main__":
    main()

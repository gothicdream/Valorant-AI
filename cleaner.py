import os
import hashlib
from PIL import Image
import logging

def validate_image(image_path, min_resolution=(100, 100)):
    """
    Validates if an image file is corrupt or has low resolution.
    Returns (is_valid, reason)
    """
    try:
        with Image.open(image_path) as img:
            img.verify() # Verify it's an image
        
        # Need to re-open for size check after verify()
        with Image.open(image_path) as img:
            width, height = img.size
            if width < min_resolution[0] or height < min_resolution[1]:
                return False, f"Low resolution: {width}x{height}"
            return True, None
    except Exception as e:
        return False, str(e)

def calculate_hash(image_path):
    """
    Calculates SHA-256 hash of a file to detect duplicates.
    """
    hash_sha256 = hashlib.sha256()
    try:
        with open(image_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()
    except Exception as e:
        logging.error(f"Error hashing {image_path}: {e}")
        return None

def find_duplicates(image_paths):
    """
    Identifies duplicate images using content hashing.
    Returns a set of image paths to remove.
    """
    hashes = {}
    duplicates = []
    
    for path in image_paths:
        file_hash = calculate_hash(path)
        if file_hash:
            if file_hash in hashes:
                duplicates.append(path)
            else:
                hashes[file_hash] = path
    
    return set(duplicates)

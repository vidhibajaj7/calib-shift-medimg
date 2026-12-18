import os
import sys
import time
from urllib.error import URLError
from wilds import get_dataset

def main():
    raw_dir = os.path.join("data", "raw")
    os.makedirs(raw_dir, exist_ok=True)
    
    print(" Fetching Camelyon17-WILDS dataset...")
    
    max_retries = 5
    for attempt in range(max_retries):
        try:
            # This triggers the WILDS downloader with download=True
            dataset = get_dataset(dataset="camelyon17", root_dir=raw_dir, download=True)
            print("\n Dataset ready!")
            print(f"Metadata columns: {dataset.metadata_fields}")
            
            for split in ["train", "id_val", "val", "test"]:
                subset = dataset.get_subset(split)
                print(f"  - Split '{split}': {len(subset):,} patches")
            break # Success!
            
        except (URLError, Exception) as e:
            print(f"\n Download failed/interrupted on attempt {attempt + 1}/{max_retries}: {e}")
            if attempt < max_retries - 1:
                print("Sleeping for 10 seconds before retrying...")
                time.sleep(10)
            else:
                print("\n Max retries reached. Please check your internet connection or try downloading manually from Stanford's website.")
                sys.exit(1)

if __name__ == "__main__":
    main()

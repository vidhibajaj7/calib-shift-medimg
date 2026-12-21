from pathlib import Path
import numpy as np
import pandas as pd


def main():
    print("=" * 72)
    print("  STEP 1: SLIDE & HOSPITAL OVERLAP AUDIT (CAMELYON17-WILDS)")
    print("=" * 72)

    # 1. Check cached NPZ slide overlap if available
    logits_dir = Path("outputs/logits")
    id_npz = logits_dir / "id_val_logits_seed42.npz"
    ood_npz = logits_dir / "ood_test_logits_seed42.npz"

    if id_npz.exists() and ood_npz.exists():
        id_data = np.load(id_npz)
        ood_data = np.load(ood_npz)

        id_slides = np.unique(id_data["slides"])
        ood_slides = np.unique(ood_data["slides"])
        id_hosps = np.unique(id_data["hospitals"])
        ood_hosps = np.unique(ood_data["hospitals"])

        print(f"[ID Val]   Patches: {len(id_data['labels']):,} | Unique Slides: {len(id_slides)} | Hospitals: {id_hosps.tolist()}")
        print(f"[OOD Test] Patches: {len(ood_data['labels']):,} | Unique Slides: {len(ood_slides)} | Hospitals: {ood_hosps.tolist()}")
        overlap_id_ood = set(id_slides).intersection(set(ood_slides))
        print(f"Slide overlap between ID Val and OOD Test: {len(overlap_id_ood)} slides")

        # Per-slide patch & class breakdown in OOD Test (critical for slide-disjoint H3)
        print("\n--- OOD Test Per-Slide Class Distribution ---")
        for s in ood_slides:
            mask = ood_data["slides"] == s
            n_patches = int(mask.sum())
            pos_rate = float(ood_data["labels"][mask].mean()) * 100
            print(f"  Slide {s:>3d}: {n_patches:>6,d} patches | Tumor prevalence: {pos_rate:5.1f}%")

    # 2. Check raw metadata.csv for Train vs. ID_Val slide overlap
    meta_path = Path("data/raw/camelyon17_v1.0/metadata.csv")
    if meta_path.exists():
        df = pd.read_csv(meta_path)
        # WILDS split mapping: 0=train, 1=id_val, 2=test, 3=val (ood_val)
        train_df = df[df["split"] == 0]
        id_val_df = df[df["split"] == 1]

        train_slides = set(train_df["slide"].unique())
        id_val_slides = set(id_val_df["slide"].unique())
        shared_slides = train_slides.intersection(id_val_slides)

        print("\n--- Raw Metadata Audit: Train vs. ID_Val ---")
        print(f"  Train unique slides  : {len(train_slides)}")
        print(f"  ID_Val unique slides : {len(id_val_slides)}")
        print(f"  Shared slides        : {len(shared_slides)} -> {sorted(list(shared_slides))}")
        if len(shared_slides) > 0:
            print("  [!] WARNING: WILDS id_val is a patch-level random split from the SAME slides as train!")
            print("      In-domain accuracy and ECE are optimistic due to same-slide patch similarity.")
            print("      We must also cache and report OOD_Val (split=3, slide-disjoint hospital) as a clean reference.")
        else:
            print("  [OK] Train and ID_Val are slide-disjoint.")
    print("=" * 72)


if __name__ == "__main__":
    main()

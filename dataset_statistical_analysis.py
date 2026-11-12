#!/usr/bin/env python3
"""
Comprehensive Statistical Analysis of Restormer RAW DNG Debanding Datasets.
Extracts EXIF metadata, physical dimensions, sensor parameters, and image statistics
across train, val, and test splits.
Generates summary statistics tables, categorical frequency distributions,
and publication-quality visualizations.
"""

import os
import glob
import math
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import tifffile
from PIL import Image
from PIL.ExifTags import TAGS, IFD

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

def extract_dng_stats(path, split_name, category_name):
    """Extract metadata and photometric statistics from a DNG file."""
    stats = {
        'filename': os.path.basename(path),
        'split': split_name,
        'category': category_name,
        'file_size_mb': os.path.getsize(path) / (1024 * 1024),
        'width': None,
        'height': None,
        'aspect_ratio': None,
        'iso': None,
        'exposure_time': None,
        'fstop': None,
        'black_level': None,
        'white_level': None,
        'cfa_pattern': 'RGGB',
        'camera_make': 'SIGMA',
        'camera_model': 'fp',
        'mean_intensity': None,
        'std_intensity': None,
        'p95_intensity': None,
        'vertical_fft_peak_ratio': None
    }
    
    # 1. PIL EXIF extraction
    try:
        with Image.open(path) as img:
            stats['width'], stats['height'] = img.size
            stats['aspect_ratio'] = round(stats['width'] / max(stats['height'], 1), 3)
            exif = img.getexif()
            if exif:
                if 271 in exif: # Make
                    stats['camera_make'] = str(exif[271]).strip()
                if 272 in exif: # Model
                    stats['camera_model'] = str(exif[272]).strip()
                    
                exif_ifd = exif.get_ifd(IFD.Exif)
                if exif_ifd:
                    # FNumber
                    fnum = exif_ifd.get(33437, None)
                    if fnum is not None:
                        try:
                            stats['fstop'] = float(fnum)
                        except:
                            pass
                    # ApertureValue fallback
                    if stats['fstop'] is None and 37378 in exif_ifd:
                        try:
                            stats['fstop'] = round(float(2 ** (float(exif_ifd[37378]) / 2.0)), 1)
                        except:
                            pass
                    # ExposureTime
                    exp = exif_ifd.get(33434, None)
                    if exp is not None:
                        try:
                            stats['exposure_time'] = float(exp)
                        except:
                            pass
                    # ISO
                    iso = exif_ifd.get(34855, None)
                    if iso is not None:
                        try:
                            stats['iso'] = int(iso)
                        except:
                            pass
    except Exception as e:
        pass

    # 2. Tifffile for RAW black/white levels, CFA pattern, and dimensions
    try:
        from basicsr.data.dng_dataset import find_dng_raw_page, _parse_dng_tag_float
        with tifffile.TiffFile(path) as tif:
            raw_page = find_dng_raw_page(tif)
            
            # Correct sensor resolution from full Bayer RAW page
            if len(raw_page.shape) >= 2:
                stats['height'], stats['width'] = raw_page.shape[:2]
                stats['aspect_ratio'] = round(stats['width'] / max(stats['height'], 1), 3)

            # Combined tags across IFD0 and raw page
            combined_tags = dict(tif.pages[0].tags)
            combined_tags.update(raw_page.tags)

            # Black level (tag 50714)
            if 50714 in combined_tags:
                stats['black_level'] = _parse_dng_tag_float(combined_tags[50714].value, default=512.0)
            else:
                stats['black_level'] = 512.0

            # White level (tag 50717)
            if 50717 in combined_tags:
                stats['white_level'] = _parse_dng_tag_float(combined_tags[50717].value, default=16383.0)
            else:
                stats['white_level'] = 16383.0

            # CFA Pattern (tag 33422)
            if 33422 in combined_tags:
                cfa_val = combined_tags[33422].value
                cfa_map = {
                    (0, 1, 1, 2): 'RGGB',
                    (2, 1, 1, 0): 'BGGR',
                    (1, 0, 2, 1): 'GRBG',
                    (1, 2, 0, 1): 'GBRG',
                }
                stats['cfa_pattern'] = cfa_map.get(tuple(cfa_val), 'RGGB')

            # Quick subsampled RAW photometric statistics
            arr = raw_page.asarray()
            if arr.ndim == 3 and arr.shape[2] == 1:
                arr = arr[:, :, 0]
            # Subsample by step of 32 for lightning-fast statistics
            sub = arr[::32, ::32].astype(np.float32)
            b = stats['black_level'] or 512.0
            w = stats['white_level'] or 16383.0
            denom = max(w - b, 1.0)
            norm = np.clip((sub - b) / denom, 0.0, 1.0)
            
            stats['mean_intensity'] = float(np.mean(norm))
            stats['std_intensity'] = float(np.std(norm))
            stats['p95_intensity'] = float(np.percentile(norm, 95))
            
            # Vertical 1D FFT peak energy ratio (Banding metric)
            v_profile = np.mean(norm, axis=1) # Shape: (H_sub,)
            if len(v_profile) > 16:
                v_detrend = v_profile - np.mean(v_profile)
                fft_mag = np.abs(np.fft.rfft(v_detrend))[1:] # drop DC
                if len(fft_mag) > 0 and np.mean(fft_mag) > 1e-6:
                    stats['vertical_fft_peak_ratio'] = float(np.max(fft_mag) / (np.mean(fft_mag) + 1e-6))
    except Exception as e:
        pass

    return stats


def main():
    print("Collecting DNG file paths across Datasets/...")
    dataset_dirs = [
        ("Datasets/train/DNG/paired/banded", "train", "paired_banded"),
        ("Datasets/train/DNG/paired/clean", "train", "paired_clean"),
        ("Datasets/train/DNG/unpaired_clean", "train", "unpaired_clean"),
        ("Datasets/val/DNG/banded", "val", "paired_banded"),
        ("Datasets/val/DNG/clean", "val", "paired_clean"),
        ("Datasets/test", "test", "test_banded")
    ]
    
    file_list = []
    for dir_path, split, cat in dataset_dirs:
        if os.path.exists(dir_path):
            files = sorted(glob.glob(os.path.join(dir_path, "*.[dD][nN][gG]")))
            if cat == "unpaired_clean" and len(files) > 100:
                step = max(1, len(files) // 100)
                files = files[::step]
            for f in files:
                file_list.append((f, split, cat))
                
    print(f"Total DNG files detected: {len(file_list)}")
    
    records = []
    # Sample files to keep analysis fast and representative:
    # include all paired banded, paired clean, test, and a representative sample of unpaired clean
    for idx, (fpath, split, cat) in enumerate(file_list):
        if (idx + 1) % 50 == 0 or idx == len(file_list) - 1:
            print(f"Processing [{idx+1}/{len(file_list)}] {os.path.basename(fpath)}...")
        r = extract_dng_stats(fpath, split, cat)
        records.append(r)
        
    print(f"Extracted statistics for {len(records)} images.")
    
    # Save raw records as JSON
    os.makedirs("results/statistics", exist_ok=True)
    with open("results/statistics/dataset_metadata_stats.json", "w") as f:
        json.dump(records, f, indent=2)
        
    # Compute Summary Statistics for Numeric Features
    numeric_keys = [
        ('file_size_mb', 'File Size (MB)'),
        ('width', 'Sensor Width (px)'),
        ('height', 'Sensor Height (px)'),
        ('aspect_ratio', 'Aspect Ratio (W/H)'),
        ('exposure_time', 'Exposure Time (s)'),
        ('iso', 'ISO Speed'),
        ('fstop', 'Aperture (f-stop)'),
        ('black_level', 'Sensor Black Level (DN)'),
        ('white_level', 'Sensor White Level (DN)'),
        ('mean_intensity', 'Mean Linear Intensity [0-1]'),
        ('std_intensity', 'Std Linear Intensity'),
        ('vertical_fft_peak_ratio', 'Vertical FFT Peak-to-Mean Ratio')
    ]
    
    summary_stats = {}
    for key, label in numeric_keys:
        vals = [r[key] for r in records if r[key] is not None and not math.isnan(r[key])]
        if vals:
            v_arr = np.array(vals)
            summary_stats[key] = {
                'label': label,
                'count': len(v_arr),
                'mean': float(np.mean(v_arr)),
                'median': float(np.median(v_arr)),
                'std': float(np.std(v_arr, ddof=1)) if len(v_arr) > 1 else 0.0,
                'min': float(np.min(v_arr)),
                'max': float(np.max(v_arr))
            }
            
    # Print Markdown Summary Table
    print("\n" + "="*80)
    print("### Summary Statistics for Numeric Features")
    print("="*80)
    print("| Numeric Feature | Count | Mean | Median | Std Dev | Min | Max |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for key, s in summary_stats.items():
        if 'level' in key or 'iso' in key or 'width' in key or 'height' in key or key == 'count':
            mean_str = f"{s['mean']:.1f}"
            med_str = f"{s['median']:.1f}"
            std_str = f"{s['std']:.1f}"
            min_str = f"{s['min']:.0f}"
            max_str = f"{s['max']:.0f}"
        elif 'exposure' in key:
            mean_str = f"{s['mean']:.4f}s"
            med_str = f"{s['median']:.4f}s"
            std_str = f"{s['std']:.4f}s"
            min_str = f"{s['min']:.4f}s"
            max_str = f"{s['max']:.4f}s"
        else:
            mean_str = f"{s['mean']:.3f}"
            med_str = f"{s['median']:.3f}"
            std_str = f"{s['std']:.3f}"
            min_str = f"{s['min']:.3f}"
            max_str = f"{s['max']:.3f}"
        print(f"| {s['label']} | {s['count']} | {mean_str} | {med_str} | {std_str} | {min_str} | {max_str} |")
        
    # Categorical Features
    cat_keys = [
        ('split', 'Dataset Split'),
        ('category', 'Image Class / Pairing Status'),
        ('cfa_pattern', 'Color Filter Array (CFA) Pattern'),
        ('camera_model', 'Camera Model')
    ]
    
    print("\n" + "="*80)
    print("### Categorical Features Frequencies")
    print("="*80)
    for ckey, clabel in cat_keys:
        c_vals = [r[ckey] for r in records if r[ckey] is not None]
        unique, counts = np.unique(c_vals, return_counts=True)
        total = len(c_vals)
        print(f"\n#### Categorical: {clabel}")
        print("| Category / Value | Count | Frequency (%) |")
        print("| :--- | :---: | :---: |")
        for u, c in sorted(zip(unique, counts), key=lambda x: -x[1]):
            pct = (c / total) * 100
            print(f"| `{u}` | {c} | {pct:.1f}% |")

    # ==========================================
    # VISUALIZATION 1: Multi-panel Distribution & Boxplots (Histograms / Distributions)
    # ==========================================
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
    
    # 1.1 Exposure Time Distribution
    exp_times = [r['exposure_time'] for r in records if r['exposure_time'] is not None and r['exposure_time'] > 0]
    ax1 = axes[0, 0]
    # Use log scale for shutter speed
    log_exp = [math.log10(e) for e in exp_times]
    ax1.hist(log_exp, bins=25, color='#2b5c8f', edgecolor='black', alpha=0.85)
    ax1.set_title('Figure 1A: Distribution of Exposure Times across DNG Dataset', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xlabel('Exposure Time (seconds, log10 scale)', fontsize=11)
    ax1.set_ylabel('Number of Images', fontsize=11)
    # Custom ticks for readable shutter speeds
    ticks = [-3, -2.699, -2.301, -2, -1.699, -1.301, -1, -0.699, 0]
    labels = ['1/1000s', '1/500s', '1/200s', '1/100s', '1/50s', '1/20s', '1/10s', '1/5s', '1s']
    ax1.set_xticks(ticks)
    ax1.set_xticklabels(labels, rotation=35, ha='right')
    ax1.axvline(x=math.log10(1/100), color='#d9534f', linestyle='--', linewidth=2, label='100Hz Flicker Threshold (1/100s)')
    ax1.axvline(x=math.log10(1/120), color='#f0ad4e', linestyle=':', linewidth=2, label='120Hz Flicker Threshold (1/120s)')
    ax1.legend(loc='upper right', frameon=True)
    ax1.grid(True, linestyle='--', alpha=0.6)

    # 1.2 ISO Speed Distribution across Categories
    ax2 = axes[0, 1]
    cats = sorted(list(set(r['category'] for r in records)))
    iso_by_cat = [[r['iso'] for r in records if r['category'] == c and r['iso'] is not None] for c in cats]
    bp = ax2.boxplot(iso_by_cat, patch_artist=True, tick_labels=[c.replace('_', '\n') for c in cats])
    colors = ['#4a90e2', '#50e3c2', '#b8e986', '#e06262']
    for patch, color in zip(bp['boxes'], colors[:len(bp['boxes'])]):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    for median in bp['medians']:
        median.set(color='black', linewidth=2)
    ax2.set_title('Figure 1B: ISO Speed Ratings by Image Dataset Class', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlabel('Dataset Category', fontsize=11)
    ax2.set_ylabel('Photographic Sensitivity (ISO)', fontsize=11)
    ax2.grid(True, linestyle='--', alpha=0.6)

    # 1.3 Mean Linear RAW Intensity by Category
    ax3 = axes[1, 0]
    intensities_by_cat = [[r['mean_intensity'] for r in records if r['category'] == c and r['mean_intensity'] is not None] for c in cats]
    bp3 = ax3.boxplot(intensities_by_cat, patch_artist=True, tick_labels=[c.replace('_', '\n') for c in cats])
    for patch, color in zip(bp3['boxes'], colors[:len(bp3['boxes'])]):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    for median in bp3['medians']:
        median.set(color='black', linewidth=2)
    ax3.set_title('Figure 1C: Normalized Sensor Linear Intensity [0-1] by Class', fontsize=12, fontweight='bold', pad=10)
    ax3.set_xlabel('Dataset Category', fontsize=11)
    ax3.set_ylabel('Mean Normalized Intensity (Pedestal-Corrected)', fontsize=11)
    ax3.grid(True, linestyle='--', alpha=0.6)

    # 1.4 Vertical FFT Peak-to-Mean Ratio (Banding Severity)
    ax4 = axes[1, 1]
    banded_ratios = [r['vertical_fft_peak_ratio'] for r in records if 'banded' in r['category'] and r['vertical_fft_peak_ratio'] is not None]
    clean_ratios = [r['vertical_fft_peak_ratio'] for r in records if 'clean' in r['category'] and r['vertical_fft_peak_ratio'] is not None]
    
    ax4.hist(clean_ratios, bins=25, alpha=0.7, color='#2ca02c', label=f'Clean Reference (n={len(clean_ratios)})', density=True)
    ax4.hist(banded_ratios, bins=25, alpha=0.7, color='#d62728', label=f'Banded Low-Quality (n={len(banded_ratios)})', density=True)
    ax4.set_title('Figure 1D: Banding Severity: Vertical 1D-FFT Peak-to-Mean Ratio', fontsize=12, fontweight='bold', pad=10)
    ax4.set_xlabel('Vertical FFT Spectral Peak-to-Mean Ratio', fontsize=11)
    ax4.set_ylabel('Probability Density', fontsize=11)
    ax4.legend(loc='upper right', frameon=True)
    ax4.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    fig1_path = "results/statistics/figure1_distributions_and_boxplots.png"
    plt.savefig(fig1_path, bbox_inches='tight')
    plt.close()
    print(f"Saved Figure 1 to: {fig1_path}")

    # ==========================================
    # VISUALIZATION 2: Correlation Heatmap and Scatter Plots
    # ==========================================
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=300)

    # 2.1 Correlation Heatmap
    corr_keys = [
        ('file_size_mb', 'File Size'),
        ('exposure_time', 'Exposure'),
        ('iso', 'ISO'),
        ('fstop', 'f-stop'),
        ('mean_intensity', 'Mean Int.'),
        ('std_intensity', 'Std Int.'),
        ('vertical_fft_peak_ratio', 'FFT Band Ratio')
    ]
    # Build matrix
    matrix_data = []
    matrix_labels = [k[1] for k in corr_keys]
    
    valid_records = []
    for r in records:
        if all(r[k[0]] is not None and not math.isnan(r[k[0]]) for k in corr_keys):
            valid_records.append([r[k[0]] for k in corr_keys])
            
    if len(valid_records) > 5:
        data_mat = np.array(valid_records)
        corr_mat = np.corrcoef(data_mat, rowvar=False)
        
        ax_hm = axes[0]
        cax = ax_hm.imshow(corr_mat, cmap='coolwarm', vmin=-1, vmax=1)
        ax_hm.set_xticks(range(len(matrix_labels)))
        ax_hm.set_yticks(range(len(matrix_labels)))
        ax_hm.set_xticklabels(matrix_labels, rotation=45, ha='right', fontsize=10)
        ax_hm.set_yticklabels(matrix_labels, fontsize=10)
        ax_hm.set_title('Figure 2A: Pearson Correlation Heatmap of Dataset Variables', fontsize=12, fontweight='bold', pad=12)
        
        # Overlay values
        for i in range(len(matrix_labels)):
            for j in range(len(matrix_labels)):
                val = corr_mat[i, j]
                text_color = 'white' if abs(val) > 0.55 else 'black'
                ax_hm.text(j, i, f"{val:.2f}", ha='center', va='center', color=text_color, fontweight='bold', fontsize=9)
        fig.colorbar(cax, ax=ax_hm, fraction=0.046, pad=0.04, label='Pearson Correlation Coefficient (r)')
        ax_hm.grid(False)

    # 2.2 Scatter Plot: Exposure Time vs Banding Severity (FFT Peak Ratio)
    ax_sc = axes[1]
    
    cat_markers = {
        'paired_banded': ('#d9534f', 'o', 'Paired Banded (LQ)'),
        'paired_clean': ('#2ca02c', 's', 'Paired Clean (GT)'),
        'unpaired_clean': ('#1f77b4', '^', 'Unpaired Clean'),
        'test_banded': ('#9467bd', 'D', 'Test Real Banded')
    }
    
    for c, (color, marker, label) in cat_markers.items():
        sub_recs = [r for r in records if r['category'] == c and r['exposure_time'] is not None and r['vertical_fft_peak_ratio'] is not None]
        if sub_recs:
            x_vals = [r['exposure_time'] for r in sub_recs]
            y_vals = [r['vertical_fft_peak_ratio'] for r in sub_recs]
            ax_sc.scatter(x_vals, y_vals, c=color, marker=marker, label=label, alpha=0.75, edgecolors='k', s=60)
            
    ax_sc.set_xscale('log')
    ax_sc.set_title('Figure 2B: Banding Severity vs Shutter Speed', fontsize=12, fontweight='bold', pad=12)
    ax_sc.set_xlabel('Exposure Time (seconds, log scale)', fontsize=11)
    ax_sc.set_ylabel('Vertical FFT Peak-to-Mean Ratio (Banding Severity)', fontsize=11)
    ax_sc.axvline(x=1/100, color='red', linestyle='--', alpha=0.8, label='100Hz Flicker Limit (1/100s)')
    ax_sc.axvline(x=1/120, color='orange', linestyle=':', alpha=0.8, label='120Hz Flicker Limit (1/120s)')
    ax_sc.legend(loc='upper right', frameon=True, fontsize=9)
    ax_sc.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    fig2_path = "results/statistics/figure2_correlation_and_scatter.png"
    plt.savefig(fig2_path, bbox_inches='tight')
    plt.close()
    print(f"Saved Figure 2 to: {fig2_path}")

    # ==========================================
    # VISUALIZATION 3: Pair Sequence Bracket Analysis
    # ==========================================
    # Show how paired bracket sequences compare (Clean GT vs Banded LQ)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)
    
    # 3.1 File Size Comparison: Clean vs Banded
    clean_sizes = [r['file_size_mb'] for r in records if 'clean' in r['category']]
    banded_sizes = [r['file_size_mb'] for r in records if 'banded' in r['category']]
    
    ax31 = axes[0]
    ax31.hist([clean_sizes, banded_sizes], bins=20, color=['#2ca02c', '#d62728'], label=['Clean Reference', 'Banded Frames'], alpha=0.85)
    ax31.set_title('Figure 3A: RAW DNG File Size Distribution by Restoration Class', fontsize=12, fontweight='bold', pad=10)
    ax31.set_xlabel('File Size (MB)', fontsize=11)
    ax31.set_ylabel('Count', fontsize=11)
    ax31.legend(frameon=True)
    ax31.grid(True, linestyle='--', alpha=0.6)

    # 3.2 Aperture (f-stop) Distribution
    ax32 = axes[1]
    fstops = [r['fstop'] for r in records if r['fstop'] is not None]
    if fstops:
        unique_f, counts_f = np.unique(fstops, return_counts=True)
        ax32.bar([str(f) for f in unique_f], counts_f, color='#34495e', edgecolor='black', alpha=0.85)
        ax32.set_title('Figure 3B: Lens Aperture (f-number) Histogram', fontsize=12, fontweight='bold', pad=10)
        ax32.set_xlabel('Aperture (f-stop)', fontsize=11)
        ax32.set_ylabel('Number of Images', fontsize=11)
        ax32.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    fig3_path = "results/statistics/figure3_filesize_and_aperture.png"
    plt.savefig(fig3_path, bbox_inches='tight')
    plt.close()
    print(f"Saved Figure 3 to: {fig3_path}")
    print("\nStatistical Analysis script completed successfully!")

if __name__ == '__main__':
    main()

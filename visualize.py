import os
import glob
import warnings

import numpy as np
import pandas as pd
import xlrd
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

warnings.filterwarnings('ignore')

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'NHS Hospital Admissions')

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_PATH = os.path.join(OUTPUT_DIR, 'nhs_visualization.png')

BG_COLOR = '#0d1117'

CHAPTER_MAP = {
    'A': 'Infectious & Parasitic Diseases',
    'B': 'Infectious & Parasitic Diseases',
    'C': 'Neoplasms',
    'D0': 'Neoplasms', 'D1': 'Neoplasms', 'D2': 'Neoplasms',
    'D3': 'Neoplasms', 'D4': 'Neoplasms',
    'D5': 'Blood & Immune Disorders', 'D6': 'Blood & Immune Disorders',
    'D7': 'Blood & Immune Disorders', 'D8': 'Blood & Immune Disorders',
    'D9': 'Blood & Immune Disorders',
    'E': 'Endocrine & Metabolic',
    'F': 'Mental & Behavioural',
    'G': 'Nervous System',
    'H0': 'Eye Disorders', 'H1': 'Eye Disorders', 'H2': 'Eye Disorders',
    'H3': 'Eye Disorders', 'H4': 'Eye Disorders', 'H5': 'Eye Disorders',
    'H6': 'Ear Disorders', 'H7': 'Ear Disorders',
    'H8': 'Ear Disorders', 'H9': 'Ear Disorders',
    'I': 'Circulatory System',
    'J': 'Respiratory System',
    'K': 'Digestive System',
    'L': 'Skin & Subcutaneous',
    'M': 'Musculoskeletal',
    'N': 'Genitourinary System',
    'O': 'Pregnancy & Childbirth',
    'P': 'Perinatal Conditions',
    'Q': 'Congenital Anomalies',
    'R': 'Symptoms & Signs',
    'S': 'Injury & Poisoning', 'T': 'Injury & Poisoning',
    'V': 'External Causes', 'W': 'External Causes',
    'X': 'External Causes', 'Y': 'External Causes',
    'Z': 'Health Status Factors',
}

CHAPTER_ORDER = [
    'Infectious & Parasitic Diseases', 'Neoplasms', 'Blood & Immune Disorders',
    'Endocrine & Metabolic', 'Mental & Behavioural', 'Nervous System',
    'Eye Disorders', 'Ear Disorders', 'Circulatory System', 'Respiratory System',
    'Digestive System', 'Skin & Subcutaneous', 'Musculoskeletal',
    'Genitourinary System', 'Pregnancy & Childbirth', 'Perinatal Conditions',
    'Congenital Anomalies', 'Symptoms & Signs', 'Injury & Poisoning',
    'Health Status Factors', 'Other'
]

CHAPTER_COLORS = {
    'Infectious & Parasitic Diseases': '#ff6b6b',
    'Neoplasms':                        '#ffa07a',
    'Blood & Immune Disorders':         '#ffcc5c',
    'Endocrine & Metabolic':            '#88d8b0',
    'Mental & Behavioural':             '#a29bfe',
    'Nervous System':                   '#6c5ce7',
    'Eye Disorders':                    '#00cec9',
    'Ear Disorders':                    '#74b9ff',
    'Circulatory System':               '#fd79a8',
    'Respiratory System':               '#81ecec',
    'Digestive System':                 '#55efc4',
    'Skin & Subcutaneous':              '#ffeaa7',
    'Musculoskeletal':                  '#fab1a0',
    'Genitourinary System':             '#74b9ff',
    'Pregnancy & Childbirth':           '#ff7675',
    'Perinatal Conditions':             '#dfe6e9',
    'Congenital Anomalies':             '#b2bec3',
    'Symptoms & Signs':                 '#636e72',
    'Injury & Poisoning':               '#e17055',
    'Health Status Factors':            '#00b894',
    'Other':                            '#6c757d',
}


def get_chapter(description):
    """
    Given a diagnosis description string (e.g. 'J60-J70 Lung diseases...'),
    return the ICD-10 chapter name by matching the leading letter(s).
    """
    if not description or not isinstance(description, str):
        return 'Other'
    code = description.strip()
    if len(code) < 1:
        return 'Other'
    two = code[:2].upper()
    one = code[0].upper()
    return CHAPTER_MAP.get(two, CHAPTER_MAP.get(one, 'Other'))

def load_all_years(data_dir):
    """
    Load NHS HES summary data from all year folders.
    Returns a tidy DataFrame with columns:
        year, description, chapter, admissions, emergency, male,
        waiting_list, mean_los
    """
    records = []
    year_folders = sorted(os.listdir(data_dir))

    for year in year_folders:
        folder = os.path.join(data_dir, year)
        if not os.path.isdir(folder):
            continue

        
        files = (glob.glob(os.path.join(folder, '*sum*.xls')) +
                 glob.glob(os.path.join(folder, '*diag-07*.xls')))

        for filepath in files:
            try:
                wb = xlrd.open_workbook(filepath)
                sh = wb.sheet_by_index(0)

                
                header_row = None
                for i in range(sh.nrows):
                    row_vals = sh.row_values(i)
                    if any('Admissions' in str(c) or 'admissions' in str(c)
                           for c in row_vals):
                        header_row = i
                        break
                if header_row is None:
                    continue

                cols = sh.row_values(header_row)

                
                def find_col(keywords):
                    for idx, col in enumerate(cols):
                        if any(k.lower() in str(col).lower() for k in keywords):
                            return idx
                    return None

                adm_idx = find_col(['Admissions', 'admissions']) or 2
                emg_idx = find_col(['Emergency', 'emergency']) or 4
                mal_idx = find_col(['Male', 'male']) or 3
                wl_idx  = find_col(['Waiting', 'waiting']) or 5
                los_idx = find_col(['Mean length', 'mean length']) or 8

                
                for r in range(header_row + 2, sh.nrows):
                    row = sh.row_values(r)
                    desc = str(row[0]).strip()
                    if not desc or desc.lower() == 'total':
                        continue

                    def safe(idx):
                        """Safely extract a float from a cell."""
                        try:
                            return float(row[idx]) if row[idx] != '' else np.nan
                        except (ValueError, IndexError):
                            return np.nan

                    records.append({
                        'year':         int(year),
                        'description':  desc,
                        'chapter':      get_chapter(desc),
                        'admissions':   safe(adm_idx),
                        'emergency':    safe(emg_idx),
                        'male':         safe(mal_idx),
                        'waiting_list': safe(wl_idx),
                        'mean_los':     safe(los_idx),
                    })

            except Exception as e:
                print(f"  Warning: could not parse {filepath}: {e}")

    df = pd.DataFrame(records)
    print(f"Loaded {len(df)} rows across {df['year'].nunique()} years.")
    return df

def process_data(df):
    """
    Compute the percentage change in admissions vs the 1998 baseline.
    Returns:
        heat_matrix  - DataFrame (rows=categories, cols=years 1999-2009)
        chapters_sorted - Series mapping description -> chapter (sorted)
        years_cols   - list of year column integers
    """
    
    counts = df.groupby('description')['year'].count()
    common = counts[counts >= 10].index
    df = df[df['description'].isin(common)].copy()

    pivot = df.pivot_table(
        index='description', columns='year',
        values='admissions', aggfunc='first'
    )
    pivot = pivot.dropna(thresh=8)  

    baseline = pivot[1998]
    pct = pivot.div(baseline, axis=0).subtract(1).multiply(100)

    years_cols = [c for c in pct.columns if c != 1998]
    pct = pct[years_cols]

    desc_chapter = df.drop_duplicates('description').set_index('description')['chapter']
    pct['chapter'] = pct.index.map(desc_chapter)
    pct['chapter_order'] = pct['chapter'].map(
        {c: i for i, c in enumerate(CHAPTER_ORDER)}
    ).fillna(99)
    pct['mean_change'] = pct[years_cols].mean(axis=1)
    pct = pct.sort_values(['chapter_order', 'mean_change'])

    chapters_sorted = pct['chapter']
    heat_matrix = pct[years_cols].clip(-100, 250) 

    print(f"Heatmap: {heat_matrix.shape[0]} categories x {heat_matrix.shape[1]} years")
    return heat_matrix, chapters_sorted, years_cols

def shorten(text, max_len=50):
    """Truncate a long diagnosis description for axis labels."""
    return text[:max_len] + '…' if len(text) > max_len else text


def draw_visualization(heat_matrix, chapters_sorted, years_cols):
    """
    Render and save the full multi-panel visualization.
    """
    fig = plt.figure(figsize=(26, 30), facecolor=BG_COLOR)

    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[5, 1],
        width_ratios=[3, 1],
        hspace=0.08, wspace=0.35,
        left=0.18, right=0.96,
        top=0.93, bottom=0.07
    )
    ax_heat = fig.add_subplot(gs[0, 0])
    ax_bar  = fig.add_subplot(gs[0, 1])
    ax_line = fig.add_subplot(gs[1, :])

    for ax in [ax_heat, ax_bar, ax_line]:
        ax.set_facecolor(BG_COLOR)

    cmap = LinearSegmentedColormap.from_list(
        'nhs_diverging',
        ['#c0392b', '#e74c3c', '#f39c12', '#f1c40f', '#27ae60', '#1abc9c'],
        N=512
    )
    norm = TwoSlopeNorm(vmin=-100, vcenter=0, vmax=250)

    im = ax_heat.imshow(
        heat_matrix.values,
        aspect='auto',
        norm=norm,
        cmap=cmap,
        interpolation='nearest'
    )

    labels = [shorten(d, 50) for d in heat_matrix.index]
    ax_heat.set_yticks(range(len(labels)))
    ax_heat.set_yticklabels(
        labels, fontsize=5.5, color='#c9d1d9',
        fontfamily='DejaVu Sans Mono'
    )

    year_labels = [
        f"'{str(int(y))[2:]}-'{str(int(y)+1)[2:]}"
        for y in years_cols
    ]
    ax_heat.set_xticks(range(len(years_cols)))
    ax_heat.set_xticklabels(
        year_labels, rotation=40, ha='right',
        fontsize=8.5, color='#c9d1d9', fontweight='bold'
    )

    n_years = len(years_cols)
    current_chap = None
    chap_start = 0
    for i, (desc, chap) in enumerate(chapters_sorted.items()):
        if chap != current_chap:
            if current_chap is not None:
                ax_heat.axhline(i - 0.5, color='#30363d', linewidth=1.2)
                mid = (chap_start + i - 1) / 2
                color = CHAPTER_COLORS.get(current_chap, '#cccccc')
                ax_heat.annotate(
                    current_chap,
                    xy=(1.01, mid / len(labels)),
                    xycoords=('axes fraction', 'axes fraction'),
                    fontsize=6, color=color, fontweight='bold', va='center'
                )
            current_chap = chap
            chap_start = i

    if current_chap:
        mid = (chap_start + len(chapters_sorted) - 1) / 2
        color = CHAPTER_COLORS.get(current_chap, '#cccccc')
        ax_heat.annotate(
            current_chap,
            xy=(1.01, mid / len(labels)),
            xycoords=('axes fraction', 'axes fraction'),
            fontsize=6, color=color, fontweight='bold', va='center'
        )

    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.012, pad=0.18, aspect=50)
    cbar.set_label(
        '% Change in Admissions vs 1998 Baseline',
        color='#8b949e', fontsize=8, labelpad=8
    )
    cbar.ax.yaxis.set_tick_params(color='#8b949e', labelsize=7)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color='#8b949e')

    j60_rows = [i for i, d in enumerate(heat_matrix.index) if 'J60' in d]
    if j60_rows and 2009 in years_cols:
        r = j60_rows[0]
        c_idx = list(years_cols).index(2009)
        ax_heat.annotate(
            '⚠ Lung diseases\n+261% by 2009',
            xy=(c_idx, r), xytext=(c_idx - 4, r - 5),
            fontsize=7, color='#f1c40f', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='#f1c40f', lw=1.2)
        )

    ax_heat.set_title(
        '% Change in NHS Hospital Admissions from 1998 Baseline\n'
        'All ICD-10 Summary Categories · 1999–2010 · England · '
        'All Ages · All Genders · Summary Level',
        color='white', fontsize=10, fontweight='bold', pad=12, loc='left'
    )
    ax_heat.set_xlabel('Financial Year', color='#8b949e', fontsize=9)
    ax_heat.set_ylabel(
        'ICD-10 Primary Diagnosis Category (Summary Level)',
        color='#8b949e', fontsize=9
    )
    for sp in ax_heat.spines.values():
        sp.set_edgecolor('#30363d')

    final_change = heat_matrix[2009].dropna().sort_values()
    top_both = pd.concat([final_change.nsmallest(8), final_change.nlargest(8)])
    short_labels = [shorten(d, 30) for d in top_both.index]
    bar_colors = ['#e74c3c' if v < 0 else '#27ae60' for v in top_both.values]

    bars = ax_bar.barh(
        range(len(top_both)), top_both.values,
        color=bar_colors, alpha=0.85, height=0.7
    )
    ax_bar.set_yticks(range(len(top_both)))
    ax_bar.set_yticklabels(short_labels, fontsize=6.5, color='#c9d1d9')
    ax_bar.axvline(0, color='#8b949e', linewidth=0.8)
    ax_bar.set_xlabel('% Change vs 1998', color='#8b949e', fontsize=8)
    ax_bar.set_title(
        'Top 8 Biggest\nGains & Losses by 2009',
        color='white', fontsize=9, fontweight='bold'
    )
    for bar, val in zip(bars, top_both.values):
        ax_bar.text(
            val + (5 if val >= 0 else -5),
            bar.get_y() + bar.get_height() / 2,
            f'{val:.0f}%', va='center',
            ha='left' if val >= 0 else 'right',
            fontsize=6, color='#c9d1d9'
        )

    for sp in ax_bar.spines.values():
        sp.set_edgecolor('#30363d')
    ax_bar.tick_params(colors='#8b949e')

    highlight_categories = {
        'J60-J70 Lung diseases due to external agents':          '#f1c40f',
        'E15-E90 Endocrine nutritional and metabolic diseases':  '#74b9ff',
        'I10-I15 Hypertensive diseases':                         '#ff6b6b',
        'F70-F79 Mental retardation':                            '#a29bfe',
        'R95-R99 Ill-defined & unknown causes of mortality':     '#888888',
    }

    for desc, color in highlight_categories.items():
        row = heat_matrix[heat_matrix.index == desc]
        if not row.empty:
            ax_line.plot(
                range(len(years_cols)), row.values[0],
                color=color, linewidth=2, marker='o', markersize=4,
                label=shorten(desc, 38)
            )

    ax_line.axhline(0, color='#8b949e', linewidth=0.8, linestyle='--', alpha=0.6)
    ax_line.set_xticks(range(len(years_cols)))
    ax_line.set_xticklabels(
        year_labels, rotation=30, ha='right',
        fontsize=8, color='#c9d1d9'
    )
    ax_line.set_ylabel('% Change vs 1998', color='#8b949e', fontsize=8)
    ax_line.set_title(
        'Selected Category Trends (complementary line chart to verify heatmap patterns)',
        color='#8b949e', fontsize=8, style='italic'
    )
    ax_line.legend(
        fontsize=6.5, framealpha=0.2, labelcolor='white',
        facecolor='#161b22', edgecolor='#30363d',
        loc='upper left', ncol=2
    )
    ax_line.tick_params(colors='#8b949e')
    for sp in ax_line.spines.values():
        sp.set_edgecolor('#30363d')

    fig.text(
        0.5, 0.965,
        'NHS England Hospital Admissions Change Analysis (1998–2010)',
        ha='center', va='center', fontsize=16,
        color='white', fontweight='bold'
    )
    fig.text(
        0.5, 0.955,
        'Source: NHS Information Centre, Hospital Episode Statistics  ·  '
        'Visualization: COMP4037 CW2',
        ha='center', va='center', fontsize=9, color='#8b949e'
    )

    plt.savefig(
        OUTPUT_PATH, dpi=150, bbox_inches='tight',
        facecolor=BG_COLOR, edgecolor='none'
    )
    print(f"Visualization saved to: {OUTPUT_PATH}")

if __name__ == '__main__':
    print("Step 1: Loading data...")
    df = load_all_years(DATA_DIR)

    print("\nStep 2: Processing data...")
    heat_matrix, chapters_sorted, years_cols = process_data(df)

    print("\nStep 3: Drawing visualization...")
    draw_visualization(heat_matrix, chapters_sorted, years_cols)

    print("\nDone! Open output/nhs_visualization.png to view your result.")

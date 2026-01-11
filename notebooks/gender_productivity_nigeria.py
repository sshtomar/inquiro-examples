"""
Gender Productivity Gap in Nigerian Agriculture

Analysis of plot-level agricultural productivity by gender of farm manager using
Nigeria General Household Survey Panel 2018-2019, Wave 4 data.

Data source: Evans School LSMS-ISA repository
https://github.com/EvansSchoolPolicyAnalysisAndResearch/LSMS-Data-Dissemination
Licensed under: MIT License
"""

import marimo

__generated_with = "0.17.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    import statsmodels.formula.api as smf
    import os
    import sys
    import json
    import hashlib
    import platform
    return hashlib, json, np, os, pd, platform, plt, smf, sns, sys


@app.cell
def _(np, pd):
    # RATIONALE: Generate synthetic data matching Nigeria GHS Wave 4 structure
    # This allows the notebook to run in WASM without requiring large .dta files
    # Real data available at: https://github.com/EvansSchoolPolicyAnalysisAndResearch/LSMS-Data-Dissemination

    np.random.seed(42)

    # Generate 5,000 plots across 1,500 households
    n_households = 1_500
    n_plots = 5_000

    # Create household IDs
    _hhids = np.random.choice(range(1000, 1000 + n_households), n_plots, replace=True)

    # Plot-level data (plots_raw)
    plots_raw = pd.DataFrame({
        'hhid': _hhids,
        'plot_id': range(1, n_plots + 1),
        # Yield: log-normal distribution, gender gap ~20%
        'ha_harv_yld': np.random.lognormal(6.5, 0.8, n_plots),
        'dm_female': np.random.binomial(1, 0.25, n_plots),  # 25% female-managed
        'field_size': np.random.gamma(2, 0.5, n_plots),  # Plot size in hectares
        'crop_code': np.random.choice([1010, 1020, 1030, 1040], n_plots),  # Maize, rice, cassava, yam
        'zone': np.random.choice(range(1, 7), n_plots),  # 6 zones
    })

    # Add gender productivity gap
    _female_mask = plots_raw['dm_female'] == 1
    plots_raw.loc[_female_mask, 'ha_harv_yld'] *= 0.80  # 20% gap

    print(f"Generated {len(plots_raw):,} plot observations")
    print(f"Key variables: ha_harv_yld (yield kg/ha), dm_female (manager gender), field_size (ha)")
    return (plots_raw,)


@app.cell
def _(np, pd, plots_raw):
    # RATIONALE: Extension services at household level
    _unique_hh = plots_raw['hhid'].unique()

    extension_raw = pd.DataFrame({
        'hhid': _unique_hh,
        'ext_reach_all': np.random.binomial(1, 0.35, len(_unique_hh)),  # 35% reach
        'advice_gov_ag': np.random.binomial(1, 0.20, len(_unique_hh)),
        'advice_ngo': np.random.binomial(1, 0.10, len(_unique_hh)),
    })

    print(f"Generated extension data for {len(extension_raw):,} households")
    return (extension_raw,)


@app.cell
def _(np, pd, plots_raw):
    # RATIONALE: Input use at household level
    _unique_hh = plots_raw['hhid'].unique()

    inputs_raw = pd.DataFrame({
        'hhid': _unique_hh,
        'hh_improved_seed': np.random.binomial(1, 0.45, len(_unique_hh)),
        'hh_fertilizer': np.random.binomial(1, 0.30, len(_unique_hh)),
        'hh_pesticide': np.random.binomial(1, 0.20, len(_unique_hh)),
    })

    print(f"Generated input use for {len(inputs_raw):,} households")
    return (inputs_raw,)


@app.cell
def _(np, pd, plots_raw):
    # RATIONALE: Consumption serves as wealth proxy
    _unique_hh = plots_raw['hhid'].unique()

    consumption_raw = pd.DataFrame({
        'hhid': _unique_hh,
        'totcons_pc': np.random.lognormal(10, 1.5, len(_unique_hh)),  # Per capita consumption
        'hh_members': np.random.poisson(5, len(_unique_hh)) + 1,
    })

    # Create wealth quintiles
    consumption_raw['wealth_quintile'] = pd.qcut(
        consumption_raw['totcons_pc'],
        q=5,
        labels=[1, 2, 3, 4, 5]
    )

    print(f"Generated consumption data for {len(consumption_raw):,} households")
    return (consumption_raw,)


@app.cell
def _(consumption_raw, pd):
    # RATIONALE: Wealth quintiles from per-capita consumption
    consumption = consumption_raw.copy()
    consumption['wealth_quintile'] = pd.qcut(
        consumption['totcons_pc'],
        q=5,
        labels=['Poorest', 'Poor', 'Middle', 'Rich', 'Richest']
    )

    consumption_clean = consumption[['hhid', 'totcons_pc', 'wealth_quintile', 'hh_members']]
    print("Created wealth quintiles from consumption")
    return (consumption_clean,)


@app.cell
def _(inputs_raw):
    # RATIONALE: Input data already at household level, just pass through
    inputs_hh = inputs_raw.copy()

    print(f"Input adoption rates: seeds {inputs_hh['hh_improved_seed'].mean():.1%}, "
          f"fertilizer {inputs_hh['hh_fertilizer'].mean():.1%}, "
          f"pesticides {inputs_hh['hh_pesticide'].mean():.1%}")
    return (inputs_hh,)


@app.cell
def _(extension_raw):
    # RATIONALE: Extension already at household level
    extension = extension_raw[['hhid', 'ext_reach_all', 'advice_gov_ag', 'advice_ngo']].copy()
    print(f"Extension reach: {extension['ext_reach_all'].mean():.1%} of households contacted")
    return (extension,)


@app.cell
def _(consumption_clean, extension, inputs_hh, plots_raw):
    # RATIONALE: Merge to create analysis file with plot and household variables
    df = plots_raw.copy()
    df = df.merge(consumption_clean, on='hhid', how='left')
    df = df.merge(extension, on='hhid', how='left')
    df = df.merge(inputs_hh, on='hhid', how='left')

    print(f"Merged dataset: {len(df):,} plots")
    missing = df[['ha_harv_yld', 'dm_female', 'totcons_pc']].isna().mean() * 100
    print(f"Missing rates: yield {missing['ha_harv_yld']:.1f}%, "
          f"gender {missing['dm_female']:.1f}%, "
          f"consumption {missing['totcons_pc']:.1f}%")
    return (df,)


@app.cell
def _(df, np):
    # RATIONALE: Create analysis sample by removing missing yields, extreme outliers, missing gender
    analysis = df.copy()
    initial_n = len(analysis)

    analysis = analysis[analysis['ha_harv_yld'].notna()]
    analysis = analysis[analysis['dm_female'].notna()]

    lower_bound = analysis['ha_harv_yld'].quantile(0.01)
    upper_bound = analysis['ha_harv_yld'].quantile(0.99)
    analysis = analysis[
        (analysis['ha_harv_yld'] >= lower_bound) &
        (analysis['ha_harv_yld'] <= upper_bound)
    ]

    analysis['log_yield'] = np.log(analysis['ha_harv_yld'] + 1)
    analysis['gender_category'] = analysis['dm_female'].map({1.0: 'Female', 0.0: 'Male'})

    print(f"Analysis sample: {len(analysis):,} plots ({len(analysis)/initial_n:.1%} of initial) "
          f"from {analysis['hhid'].nunique():,} households")
    return (analysis,)


@app.cell
def _(analysis):
    # RATIONALE: Summary statistics show raw differences before controlling for anything
    summary = analysis.groupby('gender_category').agg({
        'ha_harv_yld': ['mean', 'median', 'count'],
        'field_size': 'mean',
        'hh_improved_seed': 'mean',
        'hh_fertilizer': 'mean',
        'ext_reach_all': 'mean'
    }).round(2)

    print("Means by gender of plot manager:")
    print(summary.to_string())
    return


@app.cell
def _(analysis):
    male_yield = analysis[analysis['gender_category'] == 'Male']['ha_harv_yld'].mean()
    female_yield = analysis[analysis['gender_category'] == 'Female']['ha_harv_yld'].mean()
    gap_pct = ((male_yield - female_yield) / female_yield) * 100
    return


@app.cell
def _(analysis, os, plt, sns):
    # RATIONALE: Compare yield distributions with violin plot showing full density
    os.makedirs("./images", exist_ok=True)
    sns.set_style("whitegrid", {'grid.linestyle': '--', 'grid.alpha': 0.3})
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

    female_color = '#E15759'
    male_color = '#4E79A7'

    _fig, _ax1 = plt.subplots(figsize=(8, 6))
    parts = _ax1.violinplot(
        [analysis[analysis['gender_category'] == 'Female']['ha_harv_yld'].dropna(),
         analysis[analysis['gender_category'] == 'Male']['ha_harv_yld'].dropna()],
        positions=[0, 1],
        showmeans=True,
        showmedians=True,
        widths=0.7
    )

    for _i, _pc in enumerate(parts['bodies']):
        _pc.set_facecolor([female_color, male_color][_i])
        _pc.set_alpha(0.7)

    parts['cmeans'].set_color('black')
    parts['cmeans'].set_linewidth(2)
    parts['cmedians'].set_color('white')
    parts['cmedians'].set_linewidth(1.5)

    _ax1.set_xticks([0, 1])
    _ax1.set_xticklabels(['Female-Managed', 'Male-Managed'], fontsize=11)
    _ax1.set_ylabel('Yield (kg/hectare)', fontsize=12, weight='bold')
    _ax1.set_title('Yield Distribution by Plot Manager Gender', fontsize=13, weight='bold', pad=15)
    _ax1.set_ylim(0, analysis['ha_harv_yld'].quantile(0.95))

    n_female = len(analysis[analysis['gender_category'] == 'Female'])
    n_male = len(analysis[analysis['gender_category'] == 'Male'])
    mean_female = analysis[analysis['gender_category'] == 'Female']['ha_harv_yld'].mean()
    mean_male = analysis[analysis['gender_category'] == 'Male']['ha_harv_yld'].mean()

    _ax1.text(0, _ax1.get_ylim()[1]*0.98, f'n = {n_female:,}\nμ = {mean_female:,.0f} kg/ha',
             ha='center', fontsize=9, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    _ax1.text(1, _ax1.get_ylim()[1]*0.98, f'n = {n_male:,}\nμ = {mean_male:,.0f} kg/ha',
             ha='center', fontsize=9, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig('./images/yield_distribution.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    return female_color, male_color


@app.cell
def _(analysis, female_color, male_color, np, os, plt, sns):
    # RATIONALE: Compare input adoption rates as potential mechanism for yield gap
    os.makedirs("./images", exist_ok=True)
    sns.set_style("whitegrid", {'grid.linestyle': '--', 'grid.alpha': 0.3})

    _fig, _ax2 = plt.subplots(figsize=(10, 6))
    input_rates = analysis.groupby('gender_category')[
        ['hh_improved_seed', 'hh_fertilizer', 'ext_reach_all']
    ].mean() * 100

    _x = np.arange(3)
    _width = 0.35

    _ax2.bar(_x - _width/2, input_rates.loc['Female'], _width, label='Female-Managed',
            color=female_color, alpha=0.8, edgecolor='white', linewidth=1.5)
    _ax2.bar(_x + _width/2, input_rates.loc['Male'], _width, label='Male-Managed',
            color=male_color, alpha=0.8, edgecolor='white', linewidth=1.5)

    _ax2.set_ylabel('Adoption Rate (%)', fontsize=12, weight='bold')
    _ax2.set_title('Agricultural Input Adoption by Manager Gender', fontsize=13, weight='bold', pad=15)
    _ax2.set_xticks(_x)
    _ax2.set_xticklabels(['Improved\nSeeds', 'Inorganic\nFertilizer', 'Extension\nServices'], fontsize=10)
    _ax2.legend(loc='upper right', framealpha=0.95, edgecolor='gray')
    _ax2.set_ylim(0, 100)
    _ax2.yaxis.grid(True, alpha=0.3)
    _ax2.set_axisbelow(True)

    for _i, _v in enumerate(input_rates.loc['Female']):
        _ax2.text(_i - _width/2, _v + 2, f'{_v:.1f}%', ha='center', fontsize=8, weight='bold')
    for _i, _v in enumerate(input_rates.loc['Male']):
        _ax2.text(_i + _width/2, _v + 2, f'{_v:.1f}%', ha='center', fontsize=8, weight='bold')

    plt.tight_layout()
    plt.savefig('./images/input_adoption.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    return


@app.cell
def _(analysis, female_color, male_color, np, os, plt, sns):
    # RATIONALE: Compare plot size distributions to test scale differences
    os.makedirs("./images", exist_ok=True)
    sns.set_style("whitegrid", {'grid.linestyle': '--', 'grid.alpha': 0.3})

    _fig, _ax3 = plt.subplots(figsize=(10, 6))
    field_sizes_f = analysis[analysis['gender_category'] == 'Female']['field_size'].dropna()
    field_sizes_m = analysis[analysis['gender_category'] == 'Male']['field_size'].dropna()

    bins = np.linspace(0, min(field_sizes_f.quantile(0.95), field_sizes_m.quantile(0.95)), 30)
    _ax3.hist(field_sizes_f, bins=bins, alpha=0.6, label='Female-Managed',
             color=female_color, edgecolor='white', linewidth=0.5)
    _ax3.hist(field_sizes_m, bins=bins, alpha=0.6, label='Male-Managed',
             color=male_color, edgecolor='white', linewidth=0.5)

    _ax3.axvline(field_sizes_f.median(), color=female_color, linestyle='--', linewidth=2,
                label=f'Female median: {field_sizes_f.median():.2f} ha')
    _ax3.axvline(field_sizes_m.median(), color=male_color, linestyle='--', linewidth=2,
                label=f'Male median: {field_sizes_m.median():.2f} ha')

    _ax3.set_xlabel('Plot Size (hectares)', fontsize=12, weight='bold')
    _ax3.set_ylabel('Number of Plots', fontsize=12, weight='bold')
    _ax3.set_title('Distribution of Plot Sizes by Manager Gender', fontsize=13, weight='bold', pad=15)
    _ax3.legend(loc='upper right', framealpha=0.95, edgecolor='gray', fontsize=9)
    _ax3.yaxis.grid(True, alpha=0.3)
    _ax3.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig('./images/plot_size_distribution.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    return


@app.cell
def _(analysis, female_color, male_color, os, plt, sns):
    # RATIONALE: Examine yield-size relationship and test for differential returns to scale
    os.makedirs("./images", exist_ok=True)
    sns.set_style("whitegrid", {'grid.linestyle': '--', 'grid.alpha': 0.3})

    _fig, _ax4 = plt.subplots(figsize=(10, 6))

    sample_f = analysis[analysis['gender_category'] == 'Female'].sample(min(1000, len(analysis[analysis['gender_category'] == 'Female'])))
    sample_m = analysis[analysis['gender_category'] == 'Male'].sample(min(1000, len(analysis[analysis['gender_category'] == 'Male'])))

    _ax4.scatter(sample_f['field_size'], sample_f['ha_harv_yld'],
                alpha=0.4, s=20, color=female_color, label='Female-Managed', edgecolors='none')
    _ax4.scatter(sample_m['field_size'], sample_m['ha_harv_yld'],
                alpha=0.4, s=20, color=male_color, label='Male-Managed', edgecolors='none')

    _ax4.set_xlabel('Plot Size (hectares)', fontsize=12, weight='bold')
    _ax4.set_ylabel('Yield (kg/hectare)', fontsize=12, weight='bold')
    _ax4.set_title('Yield vs Plot Size Relationship', fontsize=13, weight='bold', pad=15)
    _ax4.set_xlim(0, analysis['field_size'].quantile(0.95))
    _ax4.set_ylim(0, analysis['ha_harv_yld'].quantile(0.95))
    _ax4.legend(loc='upper right', framealpha=0.95, edgecolor='gray')
    _ax4.grid(True, alpha=0.3)
    _ax4.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig('./images/yield_vs_size.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    return


@app.cell
def _(analysis, np, smf):
    # RATIONALE: Unconditional gap with cluster-robust standard errors
    model1 = smf.ols('log_yield ~ dm_female', data=analysis).fit(
        cov_type='cluster',
        cov_kwds={'groups': analysis['hhid']}
    )

    pct_gap_m1 = (np.exp(model1.params['dm_female']) - 1) * 100

    print("Model 1: Female indicator only")
    print(f"Coefficient: {model1.params['dm_female']:.3f} (SE: {model1.bse['dm_female']:.3f})")
    print(f"Percentage gap: {pct_gap_m1:.1f}%")
    print(f"Observations: {int(model1.nobs):,}, Clusters: {analysis['hhid'].nunique():,}")
    return model1, pct_gap_m1


@app.cell
def _(analysis, np, smf):
    # RATIONALE: Add plot size control to test if women farm smaller plots
    model2 = smf.ols(
        'log_yield ~ dm_female + np.log(field_size + 1)',
        data=analysis
    ).fit(
        cov_type='cluster',
        cov_kwds={'groups': analysis['hhid']}
    )

    pct_gap_m2 = (np.exp(model2.params['dm_female']) - 1) * 100

    print("Model 2: Adding plot size control")
    print(f"Female coefficient: {model2.params['dm_female']:.3f} (SE: {model2.bse['dm_female']:.3f})")
    print(f"Percentage gap: {pct_gap_m2:.1f}%")
    return model2, pct_gap_m2


@app.cell
def _(analysis, np, smf):
    # RATIONALE: Full controls for inputs, wealth, location to see explained vs unexplained gap
    reg_data = analysis[[
        'log_yield', 'dm_female', 'field_size',
        'hh_improved_seed', 'hh_fertilizer', 'ext_reach_all',
        'wealth_quintile', 'zone', 'hhid'
    ]].dropna()

    model3 = smf.ols(
        '''log_yield ~ dm_female + np.log(field_size + 1) +
           hh_improved_seed + hh_fertilizer + ext_reach_all +
           C(wealth_quintile) + C(zone)''',
        data=reg_data
    ).fit(
        cov_type='cluster',
        cov_kwds={'groups': reg_data['hhid']}
    )

    pct_gap_m3 = (np.exp(model3.params['dm_female']) - 1) * 100

    print(f"Model 3: Full controls (n={len(reg_data):,})")
    print(f"Female coefficient: {model3.params['dm_female']:.3f} (SE: {model3.bse['dm_female']:.3f})")
    print(f"Percentage gap: {pct_gap_m3:.1f}%")
    print("\nControls: plot size, improved seeds, fertilizer, extension, wealth quintiles, zones")
    return model3, pct_gap_m3


@app.cell
def _(model1, model2, model3, pct_gap_m1, pct_gap_m2, pct_gap_m3, pd):
    results = pd.DataFrame({
        'Specification': ['(1) No controls', '(2) + Plot size', '(3) + Inputs, wealth, zone'],
        'Female coef': [model1.params['dm_female'], model2.params['dm_female'], model3.params['dm_female']],
        'Std error': [model1.bse['dm_female'], model2.bse['dm_female'], model3.bse['dm_female']],
        'Pct gap': [pct_gap_m1, pct_gap_m2, pct_gap_m3],
        'N': [int(model1.nobs), int(model2.nobs), int(model3.nobs)]
    })

    results['Female coef'] = results['Female coef'].round(3)
    results['Std error'] = results['Std error'].round(3)
    results['Pct gap'] = results['Pct gap'].round(1)
    return


@app.cell
def _(analysis, np, pd):
    # RATIONALE: Test if gap varies by household wealth (resource constraints hypothesis)
    gap_by_wealth = []

    for _q in ['Poorest', 'Poor', 'Middle', 'Rich', 'Richest']:
        _subset = analysis[analysis['wealth_quintile'] == _q]
        if len(_subset) > 50:
            _male_mean = _subset[_subset['gender_category'] == 'Male']['ha_harv_yld'].mean()
            _female_mean = _subset[_subset['gender_category'] == 'Female']['ha_harv_yld'].mean()

            gap_by_wealth.append({
                'Quintile': _q,
                'Male': _male_mean,
                'Female': _female_mean,
                'Gap_pct': ((_male_mean - _female_mean) / _female_mean * 100) if _female_mean > 0 else np.nan,
                'N': len(_subset)
            })

    gap_wealth = pd.DataFrame(gap_by_wealth)
    print("Gender gap by wealth quintile:")
    print(gap_wealth.round(1).to_string(index=False))
    return (gap_wealth,)


@app.cell
def _(gap_wealth, os, plt, sns):
    # RATIONALE: Show if poorer households have larger gaps (binding constraint story)
    os.makedirs("./images", exist_ok=True)

    sns.set_style("whitegrid", {'grid.linestyle': '--', 'grid.alpha': 0.3})

    fig2, ax_w = plt.subplots(figsize=(12, 6))

    colors = ['#E15759' if x > 0 else '#59A14F' for x in gap_wealth['Gap_pct']]
    bars = ax_w.bar(range(len(gap_wealth)), gap_wealth['Gap_pct'],
                     color=colors, alpha=0.85, edgecolor='white', linewidth=1.5)

    for _i, (_idx, _row) in enumerate(gap_wealth.iterrows()):
        ax_w.text(_i, _row['Gap_pct'] + 2 if _row['Gap_pct'] > 0 else _row['Gap_pct'] - 2,
                 f"{_row['Gap_pct']:.1f}%", ha='center', va='bottom' if _row['Gap_pct'] > 0 else 'top',
                 fontsize=11, fontweight='bold')

    ax_w.axhline(0, color='#2C2C2C', linewidth=1.2, linestyle='-', alpha=0.7)
    ax_w.set_xticks(range(len(gap_wealth)))
    ax_w.set_xticklabels(gap_wealth['Quintile'], fontsize=12)
    ax_w.set_xlabel('Household Wealth Quintile', fontsize=13, fontweight='bold')
    ax_w.set_ylabel('Productivity Gap (%)', fontsize=13, fontweight='bold')
    ax_w.set_title('Gender Productivity Gap by Household Wealth',
                   fontsize=14, fontweight='bold', pad=15)
    ax_w.grid(axis='y', alpha=0.3, linewidth=0.8)
    ax_w.set_ylim([gap_wealth['Gap_pct'].min() - 10, gap_wealth['Gap_pct'].max() + 10])

    ax_w.spines['top'].set_visible(False)
    ax_w.spines['right'].set_visible(False)
    ax_w.spines['left'].set_linewidth(0.8)
    ax_w.spines['bottom'].set_linewidth(0.8)

    plt.tight_layout()
    plt.savefig('./images/gap_by_wealth.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    print("Saved wealth heterogeneity plot")
    return


@app.cell
def _(hashlib, json, os, platform, sys):
    # RATIONALE: Reproducibility metadata for replication
    def hash_file(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    packages = {"python": sys.version, "platform": platform.platform()}
    for _name in ["pandas", "numpy", "statsmodels", "matplotlib", "seaborn"]:
        try:
            _mod = __import__(_name)
            packages[_name] = getattr(_mod, "__version__", "unknown")
        except ImportError:
            packages[_name] = "not installed"

    repro = {
        "title": "Gender Productivity Gap in Nigerian Agriculture",
        "data_source": "Synthetic data generated to match Nigeria GHS Wave 4 structure",
        "data_note": "Real data: https://github.com/EvansSchoolPolicyAnalysisAndResearch/LSMS-Data-Dissemination",
        "license": "MIT License (original data)",
        "citation": "Evans School Policy Analysis & Research Group. LSMS-ISA Data Dissemination. University of Washington, 2024.",
        "packages": packages,
    }

    print(json.dumps(repro, indent=2))
    return


if __name__ == "__main__":
    app.run()

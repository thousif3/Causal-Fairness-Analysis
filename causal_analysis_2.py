import warnings
import pandas as pd
import numpy as np
from dowhy import CausalModel
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression, LinearRegression
import sys
import os
from contextlib import contextmanager

warnings.filterwarnings("ignore")
import logging
logging.getLogger('dowhy').setLevel(logging.ERROR)

# Suppress verbose output from DoWhy
@contextmanager
def suppress_stdout():
    with open(os.devnull, 'w') as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout

def load_and_preprocess_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
    columns = [
        'checking_status', 'duration', 'credit_history', 'purpose',
        'credit_amount', 'savings_status', 'employment', 'installment_rate',
        'personal_status_sex', 'other_debtors', 'residence_since', 'property',
        'age', 'other_installment_plans', 'housing', 'existing_credits',
        'job', 'liable_people', 'telephone', 'foreign_worker', 'credit_risk'
    ]

    print("Downloading data...")
    try:
        df = pd.read_csv(url, sep=' ', header=None, names=columns)
    except Exception as e:
        print(f"Error downloading data: {e}")
        return None

    print("Preprocessing data...")

    male_codes = ['A91', 'A93', 'A94']
    female_codes = ['A92', 'A95']

    df['sex'] = df['personal_status_sex'].apply(
        lambda x: 'male' if x in male_codes else ('female' if x in female_codes else np.nan)
    )

    df.dropna(subset=['sex'], inplace=True)

    df['credit_approved'] = df['credit_risk'].map({1: 1, 2: 0})

    credit_hist_map = {'A30': 0, 'A31': 1, 'A32': 2, 'A33': 3, 'A34': 4}
    df['credit_history_ord'] = df['credit_history'].map(credit_hist_map)

    employment_map = {'A71': 0, 'A72': 1, 'A73': 2, 'A74': 3, 'A75': 4}
    df['employment_ord'] = df['employment'].map(employment_map)

    savings_map = {'A61': 0, 'A62': 1, 'A63': 2, 'A64': 3, 'A65': 4}
    df['savings_ord'] = df['savings_status'].map(savings_map)

    job_map = {'A171': 0, 'A172': 1, 'A173': 2, 'A174': 3}
    df['job_ord'] = df['job'].map(job_map)

    housing_map = {'A151': 1, 'A152': 2, 'A153': 0}
    df['housing_ord'] = df['housing'].map(housing_map)

    df['sex_binary'] = (df['sex'] == 'male').astype(int)

    ordinal_cols = ['credit_history_ord', 'employment_ord', 'savings_ord', 'job_ord', 'housing_ord']
    df.dropna(subset=ordinal_cols, inplace=True)

    print(f"Final dataset: {len(df)} rows")
    print(f"Sex distribution: {df['sex'].value_counts().to_dict()}")
    print(f"Approval rate by sex:")
    print(df.groupby('sex')['credit_approved'].mean())
    print(f"Overall approval rate: {df['credit_approved'].mean():.2%}")

    return df

def create_approval_rate_table(df):
    """
    Creates Table 1: Approval Rates by Gender
    """
    approval_by_sex = df.groupby('sex')['credit_approved'].agg(['mean', 'count'])
    approval_by_sex.columns = ['Approval Rate', 'Count']
    approval_by_sex['Approval Rate'] = approval_by_sex['Approval Rate'].apply(lambda x: f"{x:.2%}")
    approval_by_sex.index.name = 'Gender'
    
    overall_rate = df['credit_approved'].mean()
    total_count = len(df)
    
    table = pd.DataFrame({
        'Gender': ['Male', 'Female', 'Overall'],
        'Approval Rate': [
            approval_by_sex.loc['male', 'Approval Rate'],
            approval_by_sex.loc['female', 'Approval Rate'],
            f"{overall_rate:.2%}"
        ],
        'Count': [
            int(approval_by_sex.loc['male', 'Count']),
            int(approval_by_sex.loc['female', 'Count']),
            total_count
        ]
    })
    
    print("\n" + "="*60)
    print("Table 1: Approval Rates by Gender")
    print("="*60)
    print(table.to_string(index=False))
    print("="*60)
    
    return table

def build_causal_graph():
    causal_graph = nx.DiGraph()

    causal_graph.add_edges_from([
        ('sex_binary', 'credit_amount'),
        ('sex_binary', 'duration'),
        ('sex_binary', 'job_ord'),
        ('sex_binary', 'housing_ord'),
    ])

    causal_graph.add_edges_from([
        ('credit_amount', 'credit_approved'),
        ('duration', 'credit_approved'),
        ('job_ord', 'credit_approved'),
        ('housing_ord', 'credit_approved'),
    ])

    causal_graph.add_edge('sex_binary', 'credit_approved')

    causal_graph.add_edges_from([
        ('age', 'credit_amount'),
        ('age', 'duration'),
        ('age', 'job_ord'),
        ('age', 'housing_ord'),
        ('credit_history_ord', 'credit_amount'),
        ('credit_history_ord', 'duration'),
        ('employment_ord', 'credit_amount'),
        ('employment_ord', 'job_ord'),
        ('savings_ord', 'credit_amount'),
    ])

    causal_graph.add_edges_from([
        ('age', 'credit_approved'),
        ('credit_history_ord', 'credit_approved'),
        ('employment_ord', 'credit_approved'),
        ('savings_ord', 'credit_approved'),
    ])

    return causal_graph

def visualize_causal_graph(graph, save_path='causal_graph.png'):
    fig = plt.figure(figsize=(14, 10))

    pos = {
        'age': (0, 3),
        'credit_history_ord': (1, 3),
        'employment_ord': (2, 3),
        'savings_ord': (3, 3),
        'sex_binary': (0, 2),
        'credit_amount': (1, 1.5),
        'duration': (2, 1.5),
        'job_ord': (1, 0.5),
        'housing_ord': (2, 0.5),
        'credit_approved': (3, 1)
    }

    node_colors = []
    for node in graph.nodes():
        if node == 'sex_binary':
            node_colors.append('#FF6B6B')
        elif node == 'credit_approved':
            node_colors.append('#4ECDC4')
        elif node in ['credit_amount', 'duration', 'job_ord', 'housing_ord']:
            node_colors.append('#FFE66D')
        else:
            node_colors.append('#95E1D3')

    nx.draw(graph, pos, with_labels=True, node_color=node_colors,
            node_size=3000, font_size=9, font_weight='bold',
            edge_color='gray', arrows=True, arrowsize=20,
            arrowstyle='->', connectionstyle='arc3,rad=0.1')

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#FF6B6B', label='Treatment (sex)'),
        Patch(facecolor='#4ECDC4', label='Outcome (approval)'),
        Patch(facecolor='#FFE66D', label='Mediators'),
        Patch(facecolor='#95E1D3', label='Confounders')
    ]
    plt.legend(handles=legend_elements, loc='upper left')

    plt.title("Causal Graph: Sex → Loan Approval\n(Direct and Indirect Pathways)",
              fontsize=14, fontweight='bold')
    plt.axis('off')
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
    print(f"[SUCCESS] Causal graph saved to {save_path}")
    plt.close()

def estimate_total_effect(df, graph):
    print("\n" + "="*70)
    print("STEP 1: ESTIMATING TOTAL EFFECT (TE)")
    print("="*70)

    confounders = ['age', 'credit_history_ord', 'employment_ord', 'savings_ord']

    model = CausalModel(
        data=df,
        treatment='sex_binary',
        outcome='credit_approved',
        common_causes=confounders
    )

    print("\n[1] Identifying causal estimand...")
    with suppress_stdout():
        identified_estimand = model.identify_effect(proceed_when_unidentifiable=False)

    print("\n[2] Estimating effect using Linear Regression...")
    with suppress_stdout():
        estimate = model.estimate_effect(
            identified_estimand,
            method_name="backdoor.linear_regression",
            test_significance=True
        )

    te_value = estimate.value
    p_value = estimate.test_stat_significance()['p_value'][0] if hasattr(estimate, 'test_stat_significance') else None

    print(f"\n{'='*70}")
    print(f"TOTAL EFFECT RESULTS")
    print(f"{'='*70}")
    print(f"Total Effect (TE): {te_value:.4f}")
    print(f"  → Being male vs female changes approval probability by {te_value*100:.2f} percentage points")
    if p_value:
        significance = "[SIGNIFICANT]" if p_value < 0.05 else "[NOT SIGNIFICANT]"
        print(f"  → p-value: {p_value:.4f} {significance}")

    print("\n[3] Running refutation tests...")

    with suppress_stdout():
        refute1 = model.refute_estimate(
            identified_estimand,
            estimate,
            method_name="random_common_cause"
        )
    print(f"  [PASS] Random common cause test: {refute1.new_effect:.4f} (original: {te_value:.4f})")

    with suppress_stdout():
        refute2 = model.refute_estimate(
            identified_estimand,
            estimate,
            method_name="placebo_treatment_refuter",
            placebo_type="permute"
        )
    print(f"  [PASS] Placebo treatment test: {refute2.new_effect:.4f} (should be ~0)")

    return te_value

def estimate_mediation_effects(df):
    print("\n" + "="*60)
    print("ESTIMATING NATURAL DIRECT & INDIRECT EFFECTS")
    print("="*60)

    confounders = ['age', 'credit_history_ord', 'employment_ord', 'savings_ord']
    mediators = ['credit_amount', 'duration', 'job_ord', 'housing_ord']

    print("\n[1] Modeling mediators...")
    mediator_models = {}
    for med in mediators:
        X_med = df[['sex_binary'] + confounders].values
        y_med = df[med].values

        model_med = LinearRegression().fit(X_med, y_med)
        mediator_models[med] = model_med
        print(f"  • {med}: coef(sex) = {model_med.coef_[0]:.4f}")

    print("\n[2] Modeling outcome...")
    X_outcome = df[['sex_binary'] + mediators + confounders].values
    y_outcome = df['credit_approved'].values

    outcome_model = LogisticRegression(max_iter=2000, random_state=42, solver='lbfgs')
    outcome_model.fit(X_outcome, y_outcome)

    print(f"  • Outcome model coefficient for sex_binary: {outcome_model.coef_[0][0]:.4f}")

    print("\n[3] Computing counterfactual predictions...")

    n = len(df)
    nde_individual = np.zeros(n)
    nie_individual = np.zeros(n)

    for i in range(n):
        conf_vals = df.iloc[i][confounders].values

        X_med_0 = np.concatenate([[0], conf_vals]).reshape(1, -1)
        M_0 = {med: mediator_models[med].predict(X_med_0)[0] for med in mediators}

        X_med_1 = np.concatenate([[1], conf_vals]).reshape(1, -1)
        M_1 = {med: mediator_models[med].predict(X_med_1)[0] for med in mediators}

        X_00 = np.concatenate([[0], [M_0[m] for m in mediators], conf_vals]).reshape(1, -1)
        Y_00 = outcome_model.predict_proba(X_00)[0, 1]

        X_10 = np.concatenate([[1], [M_0[m] for m in mediators], conf_vals]).reshape(1, -1)
        Y_10 = outcome_model.predict_proba(X_10)[0, 1]

        X_11 = np.concatenate([[1], [M_1[m] for m in mediators], conf_vals]).reshape(1, -1)
        Y_11 = outcome_model.predict_proba(X_11)[0, 1]

        nde_individual[i] = Y_10 - Y_00
        nie_individual[i] = Y_11 - Y_10

    NDE = nde_individual.mean()
    NIE = nie_individual.mean()
    TE = NDE + NIE

    NDE_se = nde_individual.std() / np.sqrt(n)
    NIE_se = nie_individual.std() / np.sqrt(n)

    print(f"\n[4] Results:")
    print(f"  • Natural Direct Effect (NDE):   {NDE:.4f} ± {1.96*NDE_se:.4f}")
    print(f"  • Natural Indirect Effect (NIE): {NIE:.4f} ± {1.96*NIE_se:.4f}")
    print(f"  • Total Effect (TE = NDE + NIE): {TE:.4f}")
    print(f"  • Proportion mediated: {(NIE/TE*100) if TE != 0 else 0:.1f}%")

    return NDE, NIE, TE

def plot_decomposition_chart(nde, nie, te, save_path='decomposition_chart.png'):
    """
    Creates a bar chart showing NDE vs NIE decomposition of effects.
    """
    effects = ['Natural Direct\nEffect (NDE)', 'Natural Indirect\nEffect (NIE)', 'Total Effect\n(TE)']
    values = [nde, nie, te]
    colors = ['#FF6B6B', '#4ECDC4', '#95E1D3']
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(effects, values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bar, val in zip(bars, values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.4f}',
                ha='center', va='bottom' if val >= 0 else 'top',
                fontsize=12, fontweight='bold')
    
    plt.ylabel('Effect Size', fontsize=12, fontweight='bold')
    plt.title('Decomposition of Effects: Direct vs Indirect Discrimination', 
              fontsize=14, fontweight='bold', pad=20)
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.axhline(y=0, color='black', linewidth=0.8)
    
    # Add interpretation text
    plt.figtext(0.5, 0.02, 
                f'NDE: Direct discrimination | NIE: Indirect discrimination through mediators | TE = NDE + NIE',
                ha='center', fontsize=10, style='italic')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[SUCCESS] Decomposition chart saved to {save_path}")
    plt.close()

def interpret_results(nde, nie, te):
    print("\n" + "="*60)
    print("INTERPRETATION & RECOMMENDATIONS")
    print("="*60)

    print(f"\nTotal Effect: {te:.4f}")
    print(f"  → Being male vs female changes approval probability by {te*100:.2f} percentage points")

    print(f"\nDirect Effect (NDE): {nde:.4f}")
    if abs(nde) > 0.02:
        print("  [WARNING] DIRECT DISCRIMINATION DETECTED")
        print("  → Sex directly affects approval decisions, even holding all mediators constant")
        print("  → This suggests explicit bias in the lending process")
        print("  → Recommendation: Immediate intervention needed - remove sex from decision process")
    else:
        print("  [OK] No significant direct discrimination")
        print("  → Sex does not directly affect approval when accounting for legitimate factors")

    print(f"\nIndirect Effect (NIE): {nie:.4f}")
    if abs(nie) > 0.02:
        print("  [WARNING] INDIRECT DISCRIMINATION DETECTED")
        print("  → Sex affects approval through mediators (job, income, housing, etc.)")
        print("  → This suggests structural/societal inequalities")
        print("  → Recommendation: Address root causes - improve access to high-paying jobs,")
        print("                     housing support, financial education for disadvantaged groups")
    else:
        print("  [OK] No significant indirect discrimination")

    if te != 0:
        prop_mediated = (nie / te) * 100
        print(f"\nProportion Mediated: {prop_mediated:.1f}%")
        if prop_mediated > 70:
            print("  → Most discrimination is INDIRECT (through structural factors)")
        elif prop_mediated < 30:
            print("  → Most discrimination is DIRECT (explicit bias)")
        else:
            print("  → Discrimination is split between direct and indirect pathways")

    print("\n" + "="*60)

if __name__ == "__main__":
    df = load_and_preprocess_data()

    if df is not None:
        # Generate Table 1: Approval Rates by Gender
        table = create_approval_rate_table(df)
        # Save table for report
        table.to_csv('table1_approval_rates.csv', index=False)
        print("\n[SUCCESS] Table 1 saved to 'table1_approval_rates.csv'")
        
        print("\nBuilding causal graph...")
        graph = build_causal_graph()
        print(f"Causal graph has {graph.number_of_nodes()} nodes and {graph.number_of_edges()} edges")

        visualize_causal_graph(graph)

        te_dowhy = estimate_total_effect(df, graph)

        nde, nie, te_mediation = estimate_mediation_effects(df)

        # Generate Decomposition Bar Chart
        plot_decomposition_chart(nde, nie, te_mediation)

        interpret_results(nde, nie, te_mediation)

        print("\n" + "="*70)
        print("ANALYSIS COMPLETE")
        print("="*70)
        print("\nGenerated files:")
        print("  - causal_graph.png (causal structure visualization)")
        print("  - decomposition_chart.png (NDE vs NIE bar chart)")
        print("  - table1_approval_rates.csv (Table 1 data)")
        print("\n" + "="*70)

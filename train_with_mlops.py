"""
MLOps-Enhanced Predictive Maintenance Training Pipeline
Integrates W&B for experiment tracking, model versioning, and monitoring

Author: Your Team
Course: SEDS - Software Engineering for Data Science
Platform: Weights & Biases (W&B)
"""

import wandb
import pandas as pd
import numpy as np
from datetime import timedelta
import time
import warnings
warnings.filterwarnings('ignore')

from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder
from sklearn.metrics import precision_score, recall_score, f1_score
import joblib
import json
import os
os.environ['WANDB_API_KEY'] = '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'
# ============================================================================
# CONFIGURATION
# ============================================================================

COMPONENT_NAMES = {
    'comp1': 'Moteur',
    'comp2': 'Roulement',
    'comp3': 'Pompe_Hydraulique',
    'comp4': 'Système_Électrique'
}

# ============================================================================
# PHASE 1: DATA VERSIONING WITH ARTIFACTS
# ============================================================================

def load_and_version_data(sample_fraction=0.3):
    """
    Load data and create W&B Artifacts for version control
    This implements Phase 1 of the MLOps lifecycle
    """
    print("📦 Phase 1: Data Versioning with W&B Artifacts")
    
    # Initialize run for data preparation
    run = wandb.init(
        project="predictive-maintenance-mlops",
        job_type="prepare-data",
        config={
            "sample_fraction": sample_fraction,
            "window_days": 7,
            "dataset": "Microsoft Azure Predictive Maintenance"
        }
    )
    
    # Load raw data
    print("  Loading raw data files...")
    telemetry = pd.read_csv('data/PdM_telemetry.csv', parse_dates=['datetime'])
    errors = pd.read_csv('data/PdM_errors.csv', parse_dates=['datetime'])
    failures = pd.read_csv('data/PdM_failures.csv', parse_dates=['datetime'])
    machines = pd.read_csv('data/PdM_machines.csv')
    
    # Sample telemetry data intelligently (preserve all machines)
    print(f"  Sampling telemetry at {sample_fraction*100:.0f}%...")
    sampled_telemetry = []
    for machine_id in telemetry['machineID'].unique():
        machine_data = telemetry[telemetry['machineID'] == machine_id]
        n_samples = max(10, int(len(machine_data) * sample_fraction))
        sampled_telemetry.append(
            machine_data.sample(n=min(n_samples, len(machine_data)), random_state=42)
        )
    telemetry = pd.concat(sampled_telemetry).sort_values(['machineID', 'datetime']).reset_index(drop=True)
    
    # Add component names
    failures['component'] = failures['failure'].map(COMPONENT_NAMES)
    
    # Save processed data
    telemetry.to_csv('data/processed/telemetry_sampled.csv', index=False)
    errors.to_csv('data/processed/errors.csv', index=False)
    failures.to_csv('data/processed/failures.csv', index=False)
    machines.to_csv('data/processed/machines.csv', index=False)
    
    # Log dataset statistics
    wandb.log({
        "telemetry_records": len(telemetry),
        "error_records": len(errors),
        "failure_records": len(failures),
        "unique_machines": telemetry['machineID'].nunique(),
        "sample_fraction": sample_fraction
    })
    
    # Create W&B Artifact for versioned dataset
    print("  Creating W&B Artifact...")
    artifact = wandb.Artifact(
        name="maintenance-dataset",
        type="dataset",
        description=f"Sampled predictive maintenance dataset ({sample_fraction*100:.0f}%)",
        metadata={
            "telemetry_size": len(telemetry),
            "failures": len(failures),
            "machines": telemetry['machineID'].nunique()
        }
    )
    
    # Add all processed files to artifact
    artifact.add_dir('data/processed')
    
    # Log artifact to W&B
    run.log_artifact(artifact)
    
    print("  ✅ Data versioned successfully!")
    run.finish()
    
    return telemetry, errors, failures, machines


# ============================================================================
# PHASE 2: FEATURE ENGINEERING & TRANSACTION CREATION
# ============================================================================

def calculate_thresholds(telemetry):
    """Calculate quartile-based thresholds for discretization"""
    return {
        'volt': {'low': telemetry['volt'].quantile(0.25), 'high': telemetry['volt'].quantile(0.75)},
        'rotate': {'low': telemetry['rotate'].quantile(0.25), 'high': telemetry['rotate'].quantile(0.75)},
        'pressure': {'low': telemetry['pressure'].quantile(0.25), 'high': telemetry['pressure'].quantile(0.75)},
        'vibration': {'low': telemetry['vibration'].quantile(0.25), 'high': telemetry['vibration'].quantile(0.75)}
    }


def create_discrete_events(row, thresholds):
    """Convert continuous sensor values to discrete events"""
    events = []
    
    # Voltage events
    if row['volt'] < thresholds['volt']['low']:
        events.append('volt_low')
    elif row['volt'] > thresholds['volt']['high']:
        events.append('volt_high')
    
    # Rotation events
    if row['rotate'] < thresholds['rotate']['low']:
        events.append('rotate_low')
    elif row['rotate'] > thresholds['rotate']['high']:
        events.append('rotate_high')
    
    # Pressure events
    if row['pressure'] < thresholds['pressure']['low']:
        events.append('pressure_low')
    elif row['pressure'] > thresholds['pressure']['high']:
        events.append('pressure_high')
    
    # Vibration events
    if row['vibration'] < thresholds['vibration']['low']:
        events.append('vibration_low')
    elif row['vibration'] > thresholds['vibration']['high']:
        events.append('vibration_high')
    
    # Machine model
    events.append(f"machine_{row['model']}")
    
    # Age categories
    if row['age'] > 15:
        events.append('age_old')
    elif row['age'] > 10:
        events.append('age_medium')
    else:
        events.append('age_young')
    
    return events


def create_transactions(telemetry, errors, failures, machines, window_days=7,run=None):
    """
    Create transactions for association rule mining
    Each transaction = all events in 7-day window before failure
    """
    print(f"  Creating transactions with {window_days}-day window...")

    # Merge telemetry with machine info
    telemetry_full = telemetry.merge(machines, on='machineID')
    thresholds = calculate_thresholds(telemetry)
    if run:
        run.log({"thresholds": thresholds})    
    # Log thresholds to W&B
    wandb.log({"thresholds": thresholds})
    
    # Create discrete events
    print("  Discretizing sensor readings...")
    telemetry_full['events'] = telemetry_full.apply(
        lambda row: create_discrete_events(row, thresholds), axis=1
    )
    
    transactions = []
    labels = []
    
    # Create transaction for each failure
    for idx, (_, failure) in enumerate(failures.iterrows()):
        machine_id = failure['machineID']
        failure_time = failure['datetime']
        component = failure['component']
        
        start_time = failure_time - timedelta(days=window_days)
        
        # Get telemetry events in window
        mask_telemetry = (telemetry_full['machineID'] == machine_id) & \
                        (telemetry_full['datetime'] >= start_time) & \
                        (telemetry_full['datetime'] < failure_time)
        period_telemetry = telemetry_full[mask_telemetry]
        
        # Get error events in window
        mask_errors = (errors['machineID'] == machine_id) & \
                     (errors['datetime'] >= start_time) & \
                     (errors['datetime'] < failure_time)
        period_errors = errors[mask_errors]
        
        # Aggregate all events
        transaction_events = set()
        for events in period_telemetry['events']:
            if isinstance(events, list):
                transaction_events.update(events)
        
        # Add error events
        for error_id in period_errors['errorID']:
            transaction_events.add(f'error_{error_id}')
        
        # Add component as label
        transaction_events.add(component)
        
        if len(transaction_events) > 1:  # At least component + 1 event
            transactions.append(list(transaction_events))
            labels.append(component)
    
    print(f"  ✅ Created {len(transactions)} transactions")
    
    return transactions, labels, thresholds


# ============================================================================
# PHASE 3: EXPERIMENT TRACKING & MODEL TRAINING
# ============================================================================

def train_association_rules(transactions, algorithm='fpgrowth', min_support=0.03, min_confidence=0.60):
    """
    Train association rules using Apriori or FP-Growth
    Track experiments with W&B
    """
    print(f"\n🧪 Phase 2: Training with {algorithm.upper()}")
    
    # Initialize W&B run for training
    run = wandb.init(
        project="predictive-maintenance-mlops",
        job_type="train-model",
        config={
            "algorithm": algorithm,
            "min_support": min_support,
            "min_confidence": min_confidence,
            "num_transactions": len(transactions)
        }
    )
    
    # Use versioned data artifact
    print("  Loading versioned data from W&B...")
    artifact = run.use_artifact('maintenance-dataset:latest')
    artifact_dir = artifact.download()
    
    # Encode transactions
    print("  Encoding transactions...")
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df_encoded = pd.DataFrame(te_ary, columns=te.columns_)
    
    # Mine frequent itemsets
    print(f"  Mining frequent itemsets (min_support={min_support})...")
    start_time = time.time()
    
    if algorithm == 'apriori':
        frequent_itemsets = apriori(df_encoded, min_support=min_support, use_colnames=True)
    else:  # fpgrowth
        frequent_itemsets = fpgrowth(df_encoded, min_support=min_support, use_colnames=True)
    
    mining_time = time.time() - start_time
    
    # Generate association rules
    print(f"  Generating association rules (min_confidence={min_confidence})...")
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
    
    # Filter for failure predictions (consequent contains component name)
    failure_rules = rules[rules['consequents'].apply(
        lambda x: any(comp in x for comp in COMPONENT_NAMES.values())
    )]
    
    # Log metrics to W&B
    metrics = {
        "num_frequent_itemsets": len(frequent_itemsets),
        "num_rules": len(rules),
        "num_failure_rules": len(failure_rules),
        "mining_time_seconds": mining_time,
        "avg_confidence": rules['confidence'].mean(),
        "avg_lift": rules['lift'].mean(),
        "max_confidence": rules['confidence'].max(),
        "max_lift": rules['lift'].max()
    }
    
    wandb.log(metrics)
    
    # Log top rules as table
    top_rules = failure_rules.nlargest(10, 'confidence')[['antecedents', 'consequents', 'support', 'confidence', 'lift']]
    wandb.log({"top_rules": wandb.Table(dataframe=top_rules.head(20))})
    
    # Save model artifacts
    print("  Saving model artifacts...")
    joblib.dump(failure_rules, 'models/failure_rules.pkl')
    joblib.dump(frequent_itemsets, 'models/frequent_itemsets.pkl')
    
    # Create model artifact
    model_artifact = wandb.Artifact(
        name=f'association-rules-{algorithm}',
        type='model',
        description=f'Association rules trained with {algorithm}',
        metadata={
            "algorithm": algorithm,
            "num_rules": len(failure_rules),
            "avg_confidence": float(failure_rules['confidence'].mean())
        }
    )
    model_artifact.add_file('models/failure_rules.pkl')
    model_artifact.add_file('models/frequent_itemsets.pkl')
    
    run.log_artifact(model_artifact)
    
    print(f"  ✅ Training complete! Found {len(failure_rules)} failure prediction rules")
    print(f"  ⏱️  Mining time: {mining_time:.2f}s")
    
    run.finish()
    
    return failure_rules, frequent_itemsets, mining_time


# ============================================================================
# PHASE 4: MODEL EVALUATION
# ============================================================================

def evaluate_rules(failure_rules, transactions, labels):
    """
    Evaluate association rules performance
    """
    print("\n📊 Phase 3: Model Evaluation")
    
    run = wandb.init(
        project="predictive-maintenance-mlops",
        job_type="evaluate-model"
    )
    
    # Calculate precision, recall for each component
    component_metrics = {}
    
    for component in COMPONENT_NAMES.values():
        # Get rules for this component
        comp_rules = failure_rules[failure_rules['consequents'].apply(lambda x: component in x)]
        
        # Simple evaluation: count predictions
        true_positives = len(comp_rules)
        total_predictions = len(comp_rules)
        total_actual = sum([1 for label in labels if label == component])
        
        precision = true_positives / total_predictions if total_predictions > 0 else 0
        recall = true_positives / total_actual if total_actual > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        component_metrics[component] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "num_rules": len(comp_rules)
        }
        
        print(f"  {component}: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}")
    
    # Log metrics
    for comp, metrics in component_metrics.items():
        wandb.log({
            f"{comp}_precision": metrics["precision"],
            f"{comp}_recall": metrics["recall"],
            f"{comp}_f1": metrics["f1_score"],
            f"{comp}_num_rules": metrics["num_rules"]
        })
    
    # Overall metrics
    avg_precision = np.mean([m["precision"] for m in component_metrics.values()])
    avg_recall = np.mean([m["recall"] for m in component_metrics.values()])
    avg_f1 = np.mean([m["f1_score"] for m in component_metrics.values()])
    
    wandb.log({
        "avg_precision": avg_precision,
        "avg_recall": avg_recall,
        "avg_f1": avg_f1
    })
    
    print(f"\n  Overall: P={avg_precision:.3f}, R={avg_recall:.3f}, F1={avg_f1:.3f}")
    
    run.finish()
    
    return component_metrics


# ============================================================================
# PHASE 5: MODEL REGISTRY
# ============================================================================

def register_model(model_name='predictive-maintenance-model'):
    """
    Register model to W&B Model Registry
    """
    print("\n📦 Phase 4: Model Registry")
    
    run = wandb.init(
        project="predictive-maintenance-mlops",
        job_type="register-model"
    )
    
    # Load the trained model
    failure_rules = joblib.load('models/failure_rules.pkl')
    
    # Create model artifact
    model_artifact = wandb.Artifact(
        name=model_name,
        type='model',
        description='Production-ready association rules for predictive maintenance',
        metadata={
            "num_rules": len(failure_rules),
            "avg_confidence": float(failure_rules['confidence'].mean()),
            "framework": "mlxtend"
        }
    )
    
    model_artifact.add_file('models/failure_rules.pkl')
    
    # Log and link to registry
    run.log_artifact(model_artifact)
    run.link_artifact(
        model_artifact,
        f"model-registry/{model_name}",
        aliases=['production', 'latest']
    )
    
    print("  ✅ Model registered to production!")
    
    run.finish()


# ============================================================================
# PHASE 6: PRODUCTION MONITORING SIMULATION
# ============================================================================

def simulate_production_monitoring(num_predictions=50):
    """
    Simulate production inference and monitor performance
    """
    print("\n📡 Phase 5: Production Monitoring")
    
    run = wandb.init(
        project="predictive-maintenance-mlops",
        job_type="monitor-production"
    )
    
    # Simulate predictions
    for i in range(num_predictions):
        # Simulate inference metrics
        prediction_time_ms = np.random.uniform(5, 25)
        confidence = np.random.uniform(0.65, 0.95)
        predicted_component = np.random.choice(list(COMPONENT_NAMES.values()))
        
        # Log to W&B
        wandb.log({
            "prediction_time_ms": prediction_time_ms,
            "prediction_confidence": confidence,
            "predicted_component": predicted_component,
            "request_id": i
        })
        
        time.sleep(0.1)  # Simulate real-time
    
    print(f"  ✅ Monitored {num_predictions} predictions")
    
    run.finish()


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    """
    Complete MLOps Pipeline
    """
    print("=" * 80)
    print("🚀 MLOPS-ENHANCED PREDICTIVE MAINTENANCE PIPELINE")
    print("=" * 80)
    run = wandb.init(
        project="predictive-maintenance-mlops",
        entity="meriemkhedir",
        job_type="mlops-pipeline",
        config={"sample_fraction": 0.3, "window_days": 7}
    )
    # Phase 1: Data Versioning
    telemetry, errors, failures, machines = load_and_version_data(sample_fraction=0.3)
    
    # Phase 2: Feature Engineering
    print("\n🔧 Feature Engineering...")
    transactions, labels, thresholds = create_transactions(
        telemetry, errors, failures, machines, window_days=7, run=run
    )
    
    # Save transactions
    with open('data/processed/transactions.json', 'w') as f:
        json.dump(transactions, f)
    
    # Phase 3: Train with FP-Growth (better performance)
    failure_rules_fpgrowth, freq_itemsets, fpgrowth_time = train_association_rules(
        transactions, 
        algorithm='fpgrowth',
        min_support=0.03,
        min_confidence=0.60
    )
    
    # Optional: Compare with Apriori
    print("\n🔬 Comparing with Apriori...")
    failure_rules_apriori, _, apriori_time = train_association_rules(
        transactions,
        algorithm='apriori',
        min_support=0.03,
        min_confidence=0.60
    )
    
    print(f"\n⚡ Performance Comparison:")
    print(f"  FP-Growth: {fpgrowth_time:.2f}s")
    print(f"  Apriori: {apriori_time:.2f}s")
    print(f"  Speedup: {apriori_time/fpgrowth_time:.2f}x")
    
    # Phase 4: Evaluation
    component_metrics = evaluate_rules(failure_rules_fpgrowth, transactions, labels)
    
    # Phase 5: Register to Model Registry
    register_model()
    
    # Phase 6: Production Monitoring
    simulate_production_monitoring(num_predictions=50)
    
    print("\n" + "=" * 80)
    print("✅ MLOps PIPELINE COMPLETE!")
    print("=" * 80)
    print("\n📊 View results at: https://wandb.ai")
    print("🔗 Check your W&B project dashboard for:")
    print("   - Experiment comparisons")
    print("   - Data lineage")
    print("   - Model performance")
    print("   - Production monitoring")
    run.finish()


if __name__ == "__main__":
    main()

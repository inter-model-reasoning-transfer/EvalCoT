import os
import pandas as pd
from pathlib import Path

## Copy all the Sender Model's Folder to Compile Results to keep them separate from other folders

# Define the folder structure and files
base_folder = "CompileResults"
models = [p.name for p in Path(base_folder).iterdir() if p.is_dir()]
datasets = [
    "cot_arc.csv", 
    "cot_commonsense_qa.csv", 
    "cot_gsm8k.csv", 
    "cot_svamp.csv",
]

def clean_accuracy_column(series):
    """
    Converts the 'COT Accuracy' column to strict 1 (correct) and 0 (incorrect) integers.
    """
    s = series.astype(str).str.strip().str.lower()
    return s.map({'true': 1, 'false': 0, '1': 1, '0': 0, '1.0': 1, '0.0': 0}).fillna(0)

# List to hold stats for the terminal output
stats_records = []

for dataset in datasets:
    dataset_name = dataset.replace("eval_", "").replace(".csv", "").upper()
    
    # Dictionary to hold the dataframes for the current dataset
    model_dfs = {}
    missing_file = False
    
    # Load data for all models
    for model in models:
        file_path = os.path.join(base_folder, model, dataset)
        if os.path.exists(file_path):
            model_dfs[model] = pd.read_csv(file_path)
        else:
            print(f"Warning: Missing file {file_path}")
            missing_file = True
            break
            
    # If any model is missing this dataset, skip to the next dataset
    if missing_file or len(model_dfs) != 4:
        continue
        
    # --- 1. BUILD THE 10-COLUMN DATAFRAME & ACCURACY TRACKER ---
    
    # Initialize the base dataframe with Question and Answer from the first model
    first_model = models[0]
    combined_data = pd.DataFrame({
        'Question': model_dfs[first_model]['Question'],
        'Answer': model_dfs[first_model]['Answer']
    })
    
    # DataFrame strictly for calculating accuracies (1s and 0s)
    accuracy_df = pd.DataFrame()
    
    # Dictionary to store individual stats for this row
    row_stats = {"Dataset": dataset_name}
    
    for model in models:
        df = model_dfs[model]
        
        # Add the two required columns for each model
        combined_data[f'{model}_COT Result'] = df['COT Result']
        combined_data[f'{model}_COT Part Only'] = df['COT Part Only']
        
        # Extract and clean accuracy for calculations
        clean_acc = clean_accuracy_column(df['COT Accuracy'])
        accuracy_df[model] = clean_acc
        
        # Record individual accuracy
        row_stats[model] = clean_acc.mean() * 100

    # --- 2. CALCULATE COMBINED STATS ---
    
    total_questions = len(combined_data)
    
    # Find rows where sum of accuracies == 4 (all 4 models are correct)
    all_correct_mask = (accuracy_df.sum(axis=1) == 4)
    all_correct_count = all_correct_mask.sum()
    combined_accuracy = (all_correct_count / total_questions) * 100 if total_questions > 0 else 0
    
    row_stats['Total Qs'] = total_questions
    row_stats['All-Correct Qs'] = all_correct_count
    row_stats['Combined Acc'] = combined_accuracy
    
    stats_records.append(row_stats)
    
    # --- 3. FILTER AND SAVE THE NEW CSV ---
    
    # Filter the combined dataframe to only include rows where all models were correct
    all_correct_df = combined_data[all_correct_mask]
    
    # Save the new CSV into CompileResults
    output_filename = f"common_correct_{dataset}"
    output_filepath = os.path.join(base_folder, output_filename)
    all_correct_df.to_csv(output_filepath, index=False)
    print(f"Created: {output_filepath} (Rows: {all_correct_count})")

# --- 4. PRINT STATS TO TERMINAL ---

# Create final stats DataFrame
stats_df = pd.DataFrame(stats_records)

# Format numerical columns
for col in models + ['Combined Acc']:
    stats_df[col] = stats_df[col].apply(lambda x: f"{x:.2f}%")

# Print beautifully
print("\n" + "="*95)
print("ACCURACY & NEW CSV EXPORT STATS (Based on 'COT Accuracy')")
print("="*95)
# Rearranging columns for a neat terminal display
display_cols = ['Dataset'] + models + ['Total Qs', 'All-Correct Qs', 'Combined Acc']
print(stats_df[display_cols].to_string(index=False))
print("="*95 + "\n")
print(f"✅ Success! 5 new CSV files have been saved inside the '{base_folder}' directory.")

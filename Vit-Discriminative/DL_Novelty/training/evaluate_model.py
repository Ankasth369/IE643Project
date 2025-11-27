# evaluate_model.py
import os
import time
import glob
import numpy as np
import torch
import torch.nn as nn
# CRITICAL IMPORTS: SubsetRandomSampler and pickle
from torch.utils.data import DataLoader, SubsetRandomSampler
from tqdm import tqdm
import pickle 

# --- Import Project Modules ---
try:
    from src.utils.data_loader import TimeSeriesDataset
    from src.utils.metrics import (
        point_adjust_f1_score, 
        calculate_auprc, 
        calculate_auroc,
        find_best_point_adjust_f1_threshold  
    )
    from models.ViTAdapterModel import ViTAdapterAnomalyModel # Assumes final Discriminative ViT
except ImportError as e:
    print(f"Module Import Error: {e}")
    print("Please ensure your project structure is correct and added to sys.path if needed.")
    exit()

# Set this to your Kaggle environment's working directory if needed
KAGGLE_WORKING_DIR = "" 

# --- Configuration Constants ---
BASE_PROCESSED_PATH = os.path.join(KAGGLE_WORKING_DIR, "data/processed/")
CHECKPOINT_DIR = os.path.join(KAGGLE_WORKING_DIR, "models/trained_weights/")
LOG_DIR = os.path.join(KAGGLE_WORKING_DIR, "logs/")
LOG_FILE_PATH = os.path.join(LOG_DIR, "evaluation_metrics_discriminative_final.txt") 
INDEX_SAVE_DIR = os.path.join(KAGGLE_WORKING_DIR, "data/splits/") 

# Evaluation parameters
STEP_SIZE = 12 
BATCH_SIZE = 32 # Base training batch size
NUM_WORKERS = 2 
OUTPUT_SPATIAL_SIZE_DEFAULT = 224

# --- New constant for safer inference batch size ---
INFERENCE_BATCH_MULTIPLIER = 1 # Use 1 to revert to original 32, or 2 for 64.

def run_evaluation_job(test_data_path: str, model_weights_path: str, job_name: str):
    """
    Runs the final evaluation using the Validation Set indices for objective thresholding.
    """
    start_job_time = time.time()
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # --- DUAL-GPU CHECK AND DEVICE SETUP ---
    is_parallel = (torch.cuda.device_count() > 1)
    if is_parallel:
        # Use cuda:0 as the primary device for DataParallel control
        device = torch.device("cuda:0")
        print(f"Using {torch.cuda.device_count()} GPUs. Running inference with DataParallel.")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using device: {device}")
    else:
        device = torch.device("cpu")
        print(f"Using device: {device}")
        
    # Set the safe inference batch size
    # NOTE: MIT-BIH uses 2x, others use 4x.
    if job_name == "MIT-BIH_test":
        batch_multiplier = 2 
    elif job_name == "Financial_test":
        batch_multiplier = 4 
    else: 
        batch_multiplier = 4
        
    INFERENCE_BATCH_SIZE = BATCH_SIZE * batch_multiplier
    print(f"INFO: Using dynamic inference batch size: {INFERENCE_BATCH_SIZE} (Base {BATCH_SIZE} x {batch_multiplier})")
        
    # Extract training job name (e.g., 'SMD_test' -> 'SMD_train')
    train_job_name = job_name.replace('_test', '_train')

    # --- 1. Load Model (Discriminative ViT) ---
    print(f"Loading model from {model_weights_path}...")
    try:
        checkpoint = torch.load(model_weights_path, map_location=device)
        TIME_WINDOW_LEN = checkpoint.get('time_window_len', 96)
        MAX_VARS = checkpoint.get('max_vars', 38)
        
        model = ViTAdapterAnomalyModel(time_window_len=TIME_WINDOW_LEN, max_vars=MAX_VARS).to(device)
        
        # Determine the correct state_dict structure
        model_state_dict = checkpoint['model_state_dict']
        
        # --- CRITICAL FIX: Handle 'module.' prefix mismatch ---
        keys_are_unwrapped = not any(k.startswith('module.') for k in model_state_dict.keys())
        
        if is_parallel and keys_are_unwrapped:
            # Running parallel but checkpoint is serial. Wrap checkpoint keys.
            print("INFO: Checkpoint appears to be serial (unwrapped). Adding 'module.' prefix for DataParallel inference.")
            model_state_dict = {'module.' + k: v for k, v in model_state_dict.items()}
        elif not is_parallel and not keys_are_unwrapped:
            # Running serial but checkpoint is parallel. Unwrap checkpoint keys.
            print("INFO: Checkpoint appears to be parallel (wrapped). Removing 'module.' prefix for serial inference.")
            model_state_dict = {k.replace('module.', ''): v for k, v in model_state_dict.items()}
        # --- END FIX ---
        
        # If current inference is parallel, wrap the model (this doesn't affect key names unless using state_dict)
        if is_parallel:
            model = nn.DataParallel(model)

        # Now model is wrapped/unwrapped, and state_dict keys are prepared to match model's structure
        model.load_state_dict(model_state_dict)
        model.eval()
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # --- 2. Load Validation Indices (CRITICAL FIX) ---
    index_file = os.path.join(INDEX_SAVE_DIR, f"{train_job_name}_indices.pkl")
    
    try:
        with open(index_file, 'rb') as f:
            indices_data = pickle.load(f)
        val_indices = indices_data['val_indices']
        print(f"INFO: Loaded {len(val_indices)} validation indices for threshold search.")
    except Exception as e:
        print(f"ERROR: Could not load validation indices from {index_file}: {e}. Cannot perform objective threshold search.")
        return 
        
    # --- 3. Prepare Validation Data (Load Training Data Source) ---
    # We must load the TRAINING data source to match the data distribution and indices.
    train_data_path_for_val = test_data_path.replace("_test", "_train")
    if 'financial_test.csv' in train_data_path_for_val:
          train_data_path_for_val = train_data_path_for_val.replace("financial_test.csv", "financial_train.csv")
          
    try:
        # Load the full training dataset
        val_threshold_dataset = TimeSeriesDataset(
            data_path=train_data_path_for_val,
            window_size=TIME_WINDOW_LEN, step_size=STEP_SIZE,
            max_vars=MAX_VARS, output_spatial_size=OUTPUT_SPATIAL_SIZE_DEFAULT,
            train_mode=False 
        )
    except Exception as e:
        print(f"ERROR: Could not load training data for validation set: {e}")
        return
        
    # Create DataLoader for the Validation Split only
    val_sampler = SubsetRandomSampler(val_indices)
    # Use the dynamic INFERENCE_BATCH_SIZE
    val_loader = DataLoader(val_threshold_dataset, batch_size=INFERENCE_BATCH_SIZE, sampler=val_sampler, num_workers=NUM_WORKERS)
    
    # --- 4. Run Inference on Validation Set (Find Threshold) ---
    print("Running inference on Validation Set to determine optimal threshold...")
    y_scores_val = []
    y_true_val = []
    sigmoid = nn.Sigmoid()
    
    with torch.no_grad():
        for i, (image_tensors, target_tensors, labels, num_vars_batch) in enumerate(tqdm(val_loader, desc=f"Threshold Search")):
            image_tensors = image_tensors.to(device)
            
            # Model returns logits, get sigmoid score
            logits = model(image_tensors)
            scores = sigmoid(logits)
            
            y_scores_val.extend(scores.cpu().numpy())
            y_true_val.extend(labels.cpu().numpy())
            
    # Find the optimal threshold that maximizes PA-F1 on the Validation Set
    best_threshold, pa_f1_val, pa_precision_val, pa_recall_val = find_best_point_adjust_f1_threshold(np.array(y_scores_val), np.array(y_true_val))
    print(f"INFO: Optimal threshold found on Validation Set: {best_threshold:.6f}")


    # --- 5. Prepare Test Data (Final Metrics) ---
    print(f"Loading Test Data for final metrics from {test_data_path}...")
    try:
        test_dataset = TimeSeriesDataset(
            data_path=test_data_path, window_size=TIME_WINDOW_LEN, step_size=STEP_SIZE,
            max_vars=MAX_VARS, output_spatial_size=OUTPUT_SPATIAL_SIZE_DEFAULT, train_mode=False 
        )
    except Exception as e:
        print(f"Error loading test data: {e}")
        return
        
    # Use the dynamic INFERENCE_BATCH_SIZE
    test_loader = DataLoader(test_dataset, batch_size=INFERENCE_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    
    
    # --- 6. Run Inference on Test Set (Final Score Generation) ---
    y_true_pointwise = test_dataset.labels.astype(int)
    y_scores_pointwise = np.zeros_like(y_true_pointwise, dtype=float)
    point_counts = np.zeros_like(y_true_pointwise, dtype=int)
    
    inference_start_time = time.time()
    with torch.no_grad():
        for i, (image_tensors, target_tensors, labels, num_vars_batch) in enumerate(tqdm(test_loader, desc=f"Test Inference")):
            
            image_tensors = image_tensors.to(device)
            
            # Model takes the image tensor (Discriminative)
            logits = model(image_tensors) 
            window_scores_batch = sigmoid(logits).cpu().numpy() # Score is Sigmoid(Logit)
            
            # Reconstruct point-wise scores (Same logic as original code)
            batch_start_index = i * INFERENCE_BATCH_SIZE # Adjust batch index 
            
            for j in range(len(window_scores_batch)):
                window_score = window_scores_batch[j]
                window_start, window_end = test_dataset.indices[batch_start_index + j]
                y_scores_pointwise[window_start:window_end] += window_score
                point_counts[window_start:window_end] += 1

    inference_end_time = time.time()
    
    # Average scores for overlapping windows
    point_counts[point_counts == 0] = 1
    y_scores = y_scores_pointwise / point_counts
    y_true = y_true_pointwise
    
    # --- 7. Calculate Final Metrics (Apply THRESHOLD from Validation Set) ---
    
    from sklearn.metrics import f1_score, precision_score, recall_score
    
    # Apply the objective threshold found on the Validation Set to the Test Scores
    y_pred_at_best_pa_threshold = (y_scores > best_threshold).astype(int)
    
    pa_f1, pa_precision, pa_recall = point_adjust_f1_score(y_true, y_pred_at_best_pa_threshold)
    
    best_f1 = f1_score(y_true, y_pred_at_best_pa_threshold, zero_division=0)
    precision = precision_score(y_true, y_pred_at_best_pa_threshold, zero_division=0)
    recall = recall_score(y_true, y_pred_at_best_pa_threshold, zero_division=0)
    
    auroc = calculate_auroc(y_scores, y_true)
    auprc = calculate_auprc(y_scores, y_true)

    # --- 8. Log Results ---
    job_end_time = time.time()
    
    log_output = f"""
    =================================================
    Anomaly Detection Evaluation Results (DISCRIMINATIVE - UNBIASED)
    Model: {os.path.basename(model_weights_path)}
    Architecture: ViT-Base-16 (Weighted Sampling)
    Objective: Discriminative (BCE)
    Dataset: {job_name}
    Timestamp: {time.ctime()}
    =================================================
    
    [Execution Summary]
    Total Evaluation Time: {job_end_time - start_job_time:.2f}s
    Inference Time: {inference_end_time - inference_start_time:.2f}s
    Total Time Points: {len(y_true)}
    Total Windows: {len(test_dataset)}
    
    [Overall Performance (Point-wise)]
    Area Under ROC Curve (AUC-ROC): {auroc:.6f}
    Area Under PR Curve (AUC-PR): {auprc:.6f}
    
    [Metrics @ Objective PA-F1 Threshold ({best_threshold:.6f} from Validation Set)]
    Point-Adjusted F1 (PA-F1):    {pa_f1:.6f}
    Point-Adjusted Precision: {pa_precision:.6f}
    Point-Adjusted Recall:    {pa_recall:.6f}
    
    (Standard Metrics at this threshold)
    Standard F1-Score:    {best_f1:.6f}
    Standard Precision: {precision:.6f}
    Standard Recall:    {recall:.6f}
    
    =================================================
    """
    
    print(log_output)
    
    try:
        with open(LOG_FILE_PATH, 'a') as f:
            f.write(log_output)
        print(f"Results appended to {LOG_FILE_PATH}")
    except Exception as e:
        print(f"Error writing to log file: {e}")


if __name__ == "__main__":
    
    # --- Define All Evaluation Jobs ---
    evaluation_jobs = [
         # {
         #     "name": "SMD_test",
         #     "path": os.path.join(BASE_PROCESSED_PATH, "SMD_test/"),
         #     "model": os.path.join(CHECKPOINT_DIR, "adapter_smd_disc_stable.pth")
         # },
         # {
         #     "name": "Financial_test", 
         #     "path": os.path.join(BASE_PROCESSED_PATH, "Financial", "financial_test.csv"),
         #     "model": os.path.join(CHECKPOINT_DIR, "adapter_financial_disc.pth")
         # },
         {
             "name": "MIT-BIH_test", 
             "path": os.path.join(BASE_PROCESSED_PATH, "MIT-BIH_test/"),
             "model": os.path.join(CHECKPOINT_DIR, "adapter_mitbih_disc.pth")
         }
    ]

    # --- Run All Jobs Sequentially ---
    for job in evaluation_jobs:
        print("\n" + "="*50)
        print(f"STARTING DISCRIMINATIVE UNBIASED EVALUATION JOB: {job['name']}")
        print(f"  -> Model: {job['model']}")
        print(f"  -> Data: {job['path']}")
        print("="*50 + "\n")
              
        run_evaluation_job(
            test_data_path=job['path'],
            model_weights_path=job['model'],
            job_name=job['name']
        )
        
        print(f"\nFINISHED EVALUATION JOB: {job['name']}\n")

    print("All evaluation jobs complete.")
# train_model.py
import torch
import torch.nn as nn
import torch.optim as optim
# Removed SubsetRandomSampler and WeightedRandomSampler
from torch.utils.data import DataLoader, Subset 
import numpy as np
import os
import time
from sklearn.model_selection import KFold
import pickle 

try:
    from src.utils.data_loader import TimeSeriesDataset  
    from models.ViTAdapterModel import ViTAdapterAnomalyModel
    from src.utils.metrics import point_adjust_f1_score, calculate_auprc
except ImportError:
    print("Error: Could not import project modules.")
    print("If running in Kaggle, make sure your .py files are in /kaggle/working/")
    print("You may need to add: import sys; sys.path.append('/kaggle/working/')")
    exit()

# KAGGLE_WORKING_DIR = "/kaggle/working/" 
KAGGLE_WORKING_DIR = "" 

BASE_PROCESSED_PATH = os.path.join(KAGGLE_WORKING_DIR, "data/processed/")
INDEX_SAVE_DIR = os.path.join(KAGGLE_WORKING_DIR, "data/splits/") 

# Per-dataset subsampling rates
DATASET_SUBSET_PERCENT = {
    "SMD_train": 1.0,       
    "Financial": 0.6,       
    "MIT-BIH": 0.2          
}

# Model & Training parameters (GLOBAL)
TIME_WINDOW_LEN = 96
STEP_SIZE = 48
BATCH_SIZE = 32 
NUM_EPOCHS = 10 
# --- BASELINE LEARNING RATE ---
BASE_LEARNING_RATE = 1e-4 
VALIDATION_SPLIT = 0.2 # Using 20% for robust thresholding
RANDOM_SEED = 42 
MAX_VARS = 38 
OUTPUT_SPATIAL_SIZE_DEFAULT = 224
NUM_WORKERS = 2 
WEIGHT_DECAY = 1e-5 
# --- BASELINE GRADIENT CLIPPING ---
BASE_MAX_GRAD_NORM = 1.0 

# --- BASE REGULARIZATION PARAMETERS ---
BASE_POS_WEIGHT_DAMPENER = 1.0 
BASE_DROPOUT_RATE = 0.1 

CHECKPOINT_DIR = os.path.join(KAGGLE_WORKING_DIR, "models/trained_weights/")


def run_training_job(train_data_path: str, use_data_subset_percent: float, checkpoint_name: str, job_name: str):
    
    # --- DUAL-GPU CHECK AND DEVICE SETUP ---
    is_parallel = (torch.cuda.device_count() > 1)
    if is_parallel:
        # Use cuda:0 as the primary device, DataParallel handles distribution
        device = torch.device("cuda:0")
        print(f"Using {torch.cuda.device_count()} GPUs. Training with DataParallel.")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using device: {device}")
    else:
        device = torch.device("cpu")
        print(f"Using device: {device}")

    # --------------------------------------------------------------------------
    # --- STEP 1: CONDITIONAL HYPERPARAMETER SETTING ---
    # --------------------------------------------------------------------------
    lr = BASE_LEARNING_RATE
    max_grad_norm = BASE_MAX_GRAD_NORM
    dampener = BASE_POS_WEIGHT_DAMPENER
    dropout = BASE_DROPOUT_RATE
    
    if job_name == "Financial_train":
        # Financial: 90% Majority. Extreme settings for bias breaking.
        dampener = 0.01          
        dropout = 0.7            
        lr = 1e-5                
        max_grad_norm = 0.5      
        print(f"INFO: Applying EXTREME regularization for Financial data: LR={lr}, Dropout={dropout}, GradNorm={max_grad_norm}.")
    elif job_name == "MIT-BIH_train":
        # MIT-BIH: Minority Anomaly. Soften penalty and use ultra-low LR for stability.
        dampener = 0.5           # Softened penalty(1.0 to 0.5)
        dropout = 0.1
        lr = 1e-5                
        max_grad_norm = 0.5      
        print(f"INFO: Applying ultra-stable inverse weight for MIT-BIH data: LR={lr}, Dropout={dropout}, Dampener={dampener}.")
    else: 
        # Default for SMD_train (Clean/Normal-only)
        print("INFO: Applying baseline unweighted setup for clean/default job.")

    
    # ... [Data Loading and Chronological Split Logic] ...
    print(f"Loading data from {train_data_path}...")
    try:
        train_dataset = TimeSeriesDataset(
            data_path=train_data_path,
            window_size=TIME_WINDOW_LEN,
            step_size=STEP_SIZE,
            max_vars=MAX_VARS, 
            output_spatial_size=OUTPUT_SPATIAL_SIZE_DEFAULT, 
            train_mode=True,
            file_subsample_percent=use_data_subset_percent
        )
    except Exception as e:
        print(f"Error loading dataset {job_name}: {e}")
        return 

    dataset_size = len(train_dataset)
    all_indices = list(range(dataset_size))
    
    subset_indices = all_indices
    print(f"--- INFO: Using 100% of windows from the {use_data_subset_percent * 100:.1f}% subsampled files. ---")
    print(f"Total windows to be used: {len(subset_indices)}")
    
    # CHRONOLOGICAL SPLIT LOGIC
    split_point = int(np.floor((1 - VALIDATION_SPLIT) * len(subset_indices)))
    
    if split_point == 0 and len(subset_indices) > 1:
        split_point = 1
    
    if split_point == 0:
        print(f"--- WARNING: Not enough data for validation split. Training on all {len(subset_indices)} samples. ---")
        train_indices = subset_indices
        val_indices = []
    else:
        # Chronological Split: Train on first part (older data), Validate on last part (newer data).
        train_indices = subset_indices[:split_point] 
        val_indices = subset_indices[split_point:] 
        
    print(f"--- INFO: Chronological Split: Train on {len(train_indices)} windows, Validate on {len(val_indices)} windows. ---")
    
    # CRITICAL FIX: SAVE THE TRAINING AND VALIDATION INDICES TO DISK
    os.makedirs(INDEX_SAVE_DIR, exist_ok=True)
    index_file = os.path.join(INDEX_SAVE_DIR, f"{job_name}_indices.pkl")
    
    try:
        with open(index_file, 'wb') as f:
            pickle.dump({'train_indices': train_indices, 'val_indices': val_indices}, f)
        print(f"INFO: Saved train/val indices to {index_file}")
    except Exception as e:
        print(f"ERROR: Could not save indices to disk: {e}")
        return
    
    # --- CALCULATE AND DAMPEN LOSS WEIGHTS ---
    all_window_labels = []
    for start, end in train_dataset.indices: 
        window_label = 1 if np.sum(train_dataset.labels[start:end]) > 0 else 0
        all_window_labels.append(window_label)
        
    train_subset_labels = np.array([all_window_labels[i] for i in train_indices])
    
    total_samples = len(train_subset_labels)
    positive_count = np.sum(train_subset_labels == 1) 
    negative_count = total_samples - positive_count
    
    print(f"Training set window counts: Anomaly (Pos=1)={positive_count}, Normal (Neg=0)={negative_count}")
    
    # Calculate the theoretical pos_weight
    if positive_count > 0:
        theoretical_pos_weight = negative_count / positive_count 
    else:
        theoretical_pos_weight = 1.0 

    # Apply conditional dampening factor
    pos_weight_value = theoretical_pos_weight * dampener
    pos_weight_tensor = torch.tensor([pos_weight_value], dtype=torch.float32).to(device)
    
    print(f"INFO: Theoretical Pos Weight (Neg/Pos): {theoretical_pos_weight:.2f}")
    print(f"INFO: Applied Dampener (Conditional): {dampener}")
    print(f"INFO: Final Positive Class Weight (pos_weight): {pos_weight_value:.4f}")
    
    # --- DataLoader Creation (Sequential, No Random Samplers) ---
    train_subset = torch.utils.data.Subset(train_dataset, train_indices)
    val_subset = torch.utils.data.Subset(train_dataset, val_indices)
    
    # DataParallel handles the primary device (cuda:0). Data is moved there by default.
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    
    print(f"Data loaded: {len(train_indices)} training windows, {len(val_indices)} validation windows.")

    # --- Model Initialization ---
    model = ViTAdapterAnomalyModel(
        time_window_len=TIME_WINDOW_LEN,
        max_vars=MAX_VARS,
        dropout_rate=dropout # Use conditional dropout
    ).to(device)
    
    # --- WRAP MODEL FOR DUAL-GPU ---
    if is_parallel:
        model = nn.DataParallel(model)

    # Note: freeze_vit_backbone must be called on the *unwrapped* model 
    # to ensure parameters are correctly accessed.
    (model.module if is_parallel else model).freeze_vit_backbone()

    # --- Loss function (DAMPENED WEIGHTED BCE) ---
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor) 
    
    # Optimizer only trains adapter and head layers
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=lr, # Use conditional learning rate
        weight_decay=WEIGHT_DECAY
    )

    start_epoch = 0
    best_val_loss = float('inf')
    # --- CHECKPOINT Naming Fix ---
    checkpoint_base_name = checkpoint_name.split(".pth")[0]
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{checkpoint_base_name}.pth")
    # ---
    
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from: {checkpoint_path}")
        try:
            # Use appropriate state_dict based on wrapper
            checkpoint = torch.load(checkpoint_path, map_location=device)
            (model.module if is_parallel else model).load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_val_loss = checkpoint['best_val_loss']
            print(f"Successfully resumed from checkpoint. Starting at Epoch {start_epoch}.")
        except Exception as e:
            print(f"Error loading checkpoint: {e}. Starting training from scratch.")
            start_epoch = 0
            best_val_loss = float('inf')
    else:
        print(f"No checkpoint found at {checkpoint_path}. Starting training from scratch.")

    print(f"--- Starting FINAL REGULARIZED TRAINING for {job_name} ---")
    start_time_total = time.time()
    
    for epoch in range(start_epoch, NUM_EPOCHS):
        epoch_start_time = time.time()
        model.train()
        total_train_loss = 0.0
        
        # --- Training loop ---
        for i, (image_batch, original_window_batch, labels, num_vars_batch) in enumerate(train_loader):
            
            image_batch = image_batch.to(device)
            target = labels.to(device).float().unsqueeze(1) 
            
            optimizer.zero_grad()
            
            raw_logits = model(image_batch) 
            logits = raw_logits.view(-1, 1)
            
            loss = criterion(logits, target)
            
            loss.backward()
            
            # --- Gradient Clipping for Stability (Uses conditional max_grad_norm) ---
            # Clipping must be called on all model parameters, regardless of wrapper
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm) 
            
            optimizer.step()
            
            total_train_loss += loss.item()
            
            if (i + 1) % 100 == 0:
                print(f"  Epoch [{epoch+1}/{NUM_EPOCHS}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.6f}")

        if len(train_loader) > 0:
            avg_train_loss = total_train_loss / len(train_loader)
        else:
            avg_train_loss = 0.0

        avg_val_loss = 0.0
        if len(val_loader) > 0:
            model.eval()
            total_val_loss = 0.0
            with torch.no_grad():
                # --- Validation loop ---
                for image_batch, original_window_batch, labels, num_vars_batch in val_loader:
                    
                    image_batch = image_batch.to(device)
                    
                    target = labels.to(device).float().unsqueeze(1)
                    
                    raw_logits = model(image_batch)
                    logits = raw_logits.view(-1, 1)
                    
                    loss = criterion(logits, target)
                    total_val_loss += loss.item()

            if len(val_loader) > 0:
                avg_val_loss = total_val_loss / len(val_loader)
        
        epoch_end_time = time.time()
        
        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] | Time: {epoch_end_time - epoch_start_time:.2f}s | "
              f"Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")

        if avg_val_loss < best_val_loss:
            print(f"  Val loss improved ({best_val_loss:.6f} -> {avg_val_loss:.6f}). Saving model to {checkpoint_path}")
            best_val_loss = avg_val_loss
            try:
                # Save state_dict from the unwrapped model (.module) if DataParallel is used
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': (model.module if is_parallel else model).state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_val_loss': best_val_loss,
                    'time_window_len': TIME_WINDOW_LEN,
                    'max_vars': MAX_VARS
                }, checkpoint_path)
            except Exception as e:
                print(f"  [ERROR] Could not save checkpoint: {e}")
        
    total_training_time = time.time() - start_time_total
    print(f"--- Training Finished for {job_name} ---")
    print(f"Total training time: {total_training_time:.2f} seconds")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Model saved to: {checkpoint_path}")


if __name__ == "__main__":
    
    # --- Jobs: All jobs are uncommented to demonstrate conditional setup ---
    training_jobs = [
         {
             "name": "SMD_train",
             "path": os.path.join(BASE_PROCESSED_PATH, "SMD_train/"),
             "percent": DATASET_SUBSET_PERCENT.get("SMD_train", 1.0), 
             "checkpoint": "adapter_smd_disc_stable.pth" # Checkpoint base name
         },
         {
             "name": "Financial_train",
             "path": os.path.join(BASE_PROCESSED_PATH, "Financial", "financial_train.csv"),
             "percent": DATASET_SUBSET_PERCENT.get("Financial", 0.6),
             "checkpoint": "adapter_financial_disc.pth" # NEW CHECKPOINT NAME
         },
         {
             "name": "MIT-BIH_train",
             "path": os.path.join(BASE_PROCESSED_PATH, "MIT-BIH_train/"),
             "percent": DATASET_SUBSET_PERCENT.get("MIT-BIH", 0.2), 
             "checkpoint": "adapter_mitbih_disc.pth" # NEW CHECKPOINT NAME
         }
    ]

    for job in training_jobs:
        print("\n" + "="*50)
        print(f"STARTING FINAL REGULARIZED TRAINING JOB: {job['name']}")
        print(f"  -> Path: {job['path']}")
        print(f"  -> Subsample: {job['percent']*100}%")
        print("="*50 + "\n")
        
        run_training_job(
            train_data_path=job['path'],
            use_data_subset_percent=job['percent'],
            checkpoint_name=job['checkpoint'],
            job_name=job['name']
        )
        
        print(f"\nFINISHED TRAINING JOB: {job['name']}\n")

    print("All training jobs complete.")
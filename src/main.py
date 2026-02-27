import torch
from torch.utils.data import DataLoader
import os

# Import components from your provided files
from dataset import NTIRETrainDataset, get_transforms
from models import CLIPDetector
from train import train_model
from inference import predict

def main():
    # --- 1. Configuration ---
    # Update these paths if your data is stored somewhere else
    DATA_DIR = "../data/train" 
    TEST_DIR = "../data/val_images"
    OUTPUT_CSV = "predictions.csv"
    MODEL_SAVE_PATH = "checkpoints/best_model.pth"
    
    BATCH_SIZE = 16
    EPOCHS = 10
    
    # Automatically select the best device (Apple Silicon, NVIDIA GPU, or CPU)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    # Create checkpoints directory if it doesn't exist
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

    # --- 2. Prepare Datasets and Dataloaders ---
    print("\nPreparing datasets...")
    train_transform, val_transform = get_transforms()  #
    
    # We will use shards 0-4 for training and shard 5 for validation
    train_dataset = NTIRETrainDataset(shard_dir=DATA_DIR, shard_nums=[0, 1, 2, 3, 4], transform=train_transform)  #
    val_dataset = NTIRETrainDataset(shard_dir=DATA_DIR, shard_nums=[5], transform=val_transform)  #

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # --- 3. Initialize Model ---
    print("\nInitializing model...")
    model = CLIPDetector(freeze_backbone=True)  #

    # --- 4. Train the Model ---
    print("\nStarting training phase...")
    trained_model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=EPOCHS,
        device=device,
        save_path=MODEL_SAVE_PATH,
        accumulation_steps=2  #
    )

    # --- 5. Run Inference on Test Data ---
    print("\nStarting inference phase...")
    predict(
        model_path=MODEL_SAVE_PATH,
        test_images_dir=TEST_DIR,
        output_csv=OUTPUT_CSV,
        device=device,
        batch_size=BATCH_SIZE  #
    )

if __name__ == "__main__":
    main()
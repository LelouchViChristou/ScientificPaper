import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from model import TransformerAutoencoder, SimpleAutoencoder, RecurrentAutoencoder
import random

def pad_array_and_create_mask(data, max_sequences=8, n_features=384):
    """
    Pad the input numpy array to have a uniform shape (max_sequences, n_features)
    and create a mask indicating original data vs padding.

    Parameters:
    - data: List of NumPy arrays with shape (variable, n_features)
    - max_sequences: The target number of sequences for padding/truncation
    - n_features: The number of features per sequence

    Returns:
    - padded_data: NumPy array with shape (n_samples, max_sequences, n_features)
    - mask: NumPy array with shape (n_samples, max_sequences, n_features), indicating original data (1) vs padding (0)
    """
    
    # Determine the number of samples
    n_samples = len(data)
    
    # Initialize arrays for padded data and the mask
    padded_data = np.zeros((n_samples, max_sequences, n_features))
    mask = np.zeros((n_samples, max_sequences, n_features))
    
    # Pad data and create mask
    for i, sample in enumerate(data):
        n_sequences = sample.shape[0]
        padded_data[i, :n_sequences, :] = sample[:max_sequences, :]
        mask[i, :n_sequences, :] = 1  # Mark original data as 1
    
    return padded_data, mask

class SequencesDataset(Dataset):
    def __init__(self, data, masks):
        """
        Custom dataset for padded sequences and masks.

        Parameters:
        - data: The padded data as a numpy array with shape (n_samples, max_sequences, n_features).
        - masks: The corresponding masks as a numpy array with shape (n_samples, max_sequences, n_features).
        """
        self.data = torch.tensor(data, dtype=torch.float32)  # Convert data to PyTorch tensors
        self.masks = torch.tensor(masks, dtype=torch.float32)  # Convert masks to PyTorch tensors

    def __len__(self):
        """Returns the number of samples in the dataset."""
        return len(self.data)

    def __getitem__(self, idx):
        """
        Returns a sample and its corresponding mask from the dataset.

        Parameters:
        - idx: The index of the sample to return.
        """
        sample = self.data[idx]
        mask = self.masks[idx]
        return sample, mask

def process_partition(file_path):
    df = pd.read_pickle(file_path)
    medoids_list = df['medoids'].apply(lambda x: np.array(x)).to_numpy()
    padded_data, mask = pad_array_and_create_mask(medoids_list)
    return padded_data, mask

def train_on_partition(model, optimizer, criterion, device, dataloader,lambda_l1=1e-4):
    model.train()
    total_loss = 0
    for data, mask in dataloader:
        data, mask = data.to(device), mask.to(device)
        optimizer.zero_grad()
        output = model(data)
        output_masked = output * mask
        data_masked = data * mask        
        loss = criterion(output_masked, data_masked)
        # Calculate L1 penalty
        l1_penalty = sum(p.abs().sum() for p in model.parameters())
        # Add L1 penalty to the original loss
        total_loss_with_l1 = loss + lambda_l1 * l1_penalty
        loss.backward()

        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using {device} device")

    model_choice = 'transformer'  # transformer  simple  recurrent

    if model_choice == 'transformer':
        model = TransformerAutoencoder(embed_dim=384, num_heads=4, dim_feedforward=2048, num_layers=3, seq_length=8, dropout=0.2).to(device)
        model_base_path = '/media/lenos/Datasets/ScientificPaper/TransformerModel_best_validation.pth'
    elif model_choice == 'simple':
        model = SimpleAutoencoder().to(device)
        model_base_path = '/media/lenos/Datasets/ScientificPaper/SimpleAutoencoder_best_validation.pth'
    elif model_choice == 'recurrent':
        model = RecurrentAutoencoder(seq_len=8, n_features=384, embedding_dim=128).to(device)
        model_base_path = '/media/lenos/Datasets/ScientificPaper/LstmModel_best_validation.pth'


    # Load the pre-trained model
    model.load_state_dict(torch.load(model_base_path))
    model.train()  # Make sure the model is in training mode


    model_save_path = model_base_path.rsplit('/', 1)
    model_save_path[-1] = 'finetuned_' + model_save_path[-1]
    model_save_path = '/'.join(model_save_path)

    # Dataset choice for training data
    dataset_choice = 'both'  # Options for training: '8-cluster', '4-cluster', 'both'
    partition_files = []


    # Always process both sets of validation data
    padded_data_val_8, mask_val_8 = process_partition("processed_partitions_4_clusters_arxiv/partition_4_processed.pkl")
    validation_dataset_8 = SequencesDataset(padded_data_val_8, mask_val_8)
    validation_dataloader_8 = DataLoader(validation_dataset_8, batch_size=256, shuffle=False)

    padded_data_val_4, mask_val_4 = process_partition("processed_partitions_8_clusters_arxiv/partition_4_processed.pkl")
    validation_dataset_4 = SequencesDataset(padded_data_val_4, mask_val_4)
    validation_dataloader_4 = DataLoader(validation_dataset_4, batch_size=256, shuffle=False)

    # Conditionally add partition files based on dataset choice for training
    if dataset_choice in ['8-cluster', 'both']:
        partition_files.extend([
            f'processed_partitions_4_clusters_arxiv/partition_{i}_processed.pkl' for i in range(5, 7)
        ])
    if dataset_choice in ['4-cluster', 'both']:
        partition_files.extend([
            f'processed_partitions_8_clusters_arxiv/partition_{i}_processed.pkl' for i in range(5, 7)
        ])
    

    num_epochs = 10
    best_loss = float('inf')
    patience = 5
    no_improvement = 0
    improvement_threshold = 1e-5
    optimizer = optim.Adam(model.parameters(), lr=0.0001)  
    criterion = nn.MSELoss()
    
    
    def validate(model, criterion, device, dataloader):
        model.eval()  # Set the model to evaluation mode
        total_loss = 0
        with torch.no_grad():  
            for data, mask in dataloader:
                data, mask = data.to(device), mask.to(device)
                output = model(data)
                output_masked = output * mask
                data_masked = data * mask
                loss = criterion(output_masked, data_masked)
                total_loss += loss.item()
        return total_loss / len(dataloader)

    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        epoch_loss = 0.0
        random.shuffle(partition_files)
        for file_path in partition_files:
            print(f"Processing {file_path}")
            padded_data, mask = process_partition(file_path)
            dataset = SequencesDataset(padded_data, mask)
            dataloader = DataLoader(dataset, batch_size=256, shuffle=True)
            loss = train_on_partition(model, optimizer, criterion, device, dataloader)
            epoch_loss += loss
        epoch_loss /= len(partition_files)
        print(f'Epoch Loss: {epoch_loss:.4f}')

        # Validation phase for 8-cluster data
        validation_loss_8 = validate(model, criterion, device, validation_dataloader_8)
        print(f'Validation Loss (8-cluster): {validation_loss_8:.4f}')

        # Validation phase for 4-cluster data
        validation_loss_4 = validate(model, criterion, device, validation_dataloader_4)
        print(f'Validation Loss (4-cluster): {validation_loss_4:.4f}')

        # Calculate the average of the two validation losses
        avg_validation_loss = (validation_loss_8 + validation_loss_4) / 2
        print(f'Average Validation Loss: {avg_validation_loss:.4f}')

        # Save the model with the best average validation loss
        if best_loss - avg_validation_loss >= improvement_threshold:
            best_loss = avg_validation_loss
            no_improvement = 0
            print(f"Saving best model with average validation loss {best_loss:.4f}")
            torch.save(model.state_dict(), model_save_path)
        else:
            no_improvement += 1
            if no_improvement >= patience:
                print("Early stopping due to no improvement on validation set")
                break

if __name__ == "__main__":
    main()

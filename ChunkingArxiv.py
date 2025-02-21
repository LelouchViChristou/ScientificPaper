from datasets import load_dataset
import pandas as pd
import gc  # Garbage collection to manage memory
import os  # For directory operations

def partition_streaming_dataset_to_files_by_items(dataset, items_per_partition, save_folder):
    # Ensure the save folder exists, create if not
    os.makedirs(save_folder, exist_ok=True)
    
    current_partition = []
    partition_index = 1
    item_counter = 0  # Initialize a counter for items processed

    for item in dataset:
        # Append the item to the current partition
        current_partition.append(item)
        item_counter += 1

        # Partition the dataset every `items_per_partition` items
        if item_counter >= items_per_partition:
            # Convert the current partition to a DataFrame and save to a Parquet file
            file_name = os.path.join(save_folder, f"partition_{partition_index}.parquet")
            partition_df = pd.DataFrame(current_partition)
            partition_df.to_parquet(file_name, index=False)
            print(f"Saved partition {partition_index} to {file_name}")

            # Reset for the next partition
            current_partition = []
            item_counter = 0
            partition_index += 1

            # Explicitly invoke garbage collection
            gc.collect()

    # Check if there's any remaining data to be saved after the loop ends
    if current_partition:
        # Convert the remaining data to a DataFrame and save
        file_name = os.path.join(save_folder, f"partition_{partition_index}.parquet")
        partition_df = pd.DataFrame(current_partition)
        partition_df.to_parquet(file_name, index=False)
        print(f"Saved partition {partition_index} (final partition) to {file_name}")

def main():
    """
    Main function to load a streaming dataset, partition it, and save the partitions.
    """
    # Load a streaming dataset
    dataset = load_dataset("ccdv/arxiv-classification", split="train", streaming=True)

    # Define the number of items per partition and the save folder
    items_per_partition = 5000  # Number of items per file, adjust as needed
    save_folder = "arxivPartitions"

    # Partition the dataset and save to files
    partition_streaming_dataset_to_files_by_items(dataset, items_per_partition, save_folder)

if __name__ == "__main__":
    main()
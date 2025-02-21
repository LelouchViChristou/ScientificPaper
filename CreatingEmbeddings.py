from dask.distributed import Client
import dask.dataframe as dd
import pandas as pd
from datasets import load_dataset
import nltk
from nltk.tokenize import sent_tokenize
import torch
from torch.utils.data import DataLoader


# Download necessary NLTK data
nltk.download('punkt')

def load_wikipedia_to_dataframe_dask(split='train'):
    """Load Wikipedia dataset and convert it to a Dask DataFrame."""
    # Initialize a Dask client to manage distributed tasks
    client = Client()
    
    # Load dataset with the specified split
    dataset = load_dataset("wikipedia", "20220301.simple", split=split, trust_remote_code=True)
    
    dataloader = DataLoader(dataset, batch_size=4)
    for batch in dataloader:
        print(batch)  
        
    return ddf

def tokenize_text_dask(ddf):
    """Tokenize text into sentences in a Dask DataFrame."""
    # Tokenize function to apply to each text
    def tokenize(text):
        return sent_tokenize(text)
    
    # Apply the tokenize function to each 'text' entry
    # Note: Adjustment for lambda function to apply tokenize directly on 'text' column
    ddf['sentences'] = ddf.map_partitions(lambda df: df['text'].apply(tokenize), meta=('text', 'object'))
    
    return ddf

# Example usage
if __name__ == "__main__":
    ddf = load_wikipedia_to_dataframe_dask('train')  # Specify the split
    ddf = tokenize_text_dask(ddf)
    
    # Since Dask is lazy, computations are not performed until you explicitly ask for them
    # Compute and save the Dask DataFrame to Parquet format
    ddf.to_parquet('WikiText.parquet', engine='pyarrow')

    # Example to compute and see the first few entries of the 'sentences' column:
    print(ddf['sentences'].compute().head())

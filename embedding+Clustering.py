import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import re
import dask.dataframe as dd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import pairwise_distances
from sklearn.decomposition import PCA
import nltk
from nltk.tokenize import sent_tokenize
import torch  # Ensure this is imported if you're using PyTorch for GPU support


# Initialize NLTK
nltk.download('punkt')

# Initialize SentenceTransformer model
model = SentenceTransformer('all-MiniLM-L6-v2')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print(f"Using device: {device}")


def process_file(file_path):
    df = pd.read_parquet(file_path)
    df['text'] = df['text'].apply(lambda x: re.sub('\s+', ' ', str(x).replace('\n', ' ')).strip())
    
    # Applying chunking
    df['text'] = df['text'].apply(chunk_text_by_sentence)

    # Assuming embeddings need to be generated; if already done, adjust accordingly
    # Generate embeddings for each chunk
    df['embedding'] = df['text'].apply(lambda chunks: [model.encode(chunk, convert_to_tensor=True).cpu().numpy() for chunk in chunks])

    # Here, adapt the process_row function to handle lists of embeddings if necessary

    # Process each row for PCA and clustering
    # This is a placeholder, assuming you're processing embeddings per row
    result_df = df.apply(process_row, axis=1)

    return result_df

    
file_paths = [f"/media/lenos/Datasets/ScientificPaper/wikiPartitions/partition_{i}.parquet" for i in range(1, 11)]

for file_path in file_paths:
    print(f"Processing {file_path}...")
    result_df = process_file(file_path)
    # Save or further process result_df as needed

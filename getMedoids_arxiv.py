import pandas as pd
import re
import swifter
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from scipy.spatial.distance import pdist, squareform
from sentence_transformers import SentenceTransformer
import torch
from tqdm import tqdm
import os
import sys

os.environ["TOKENIZERS_PARALLELISM"] = "false"

def preprocess_and_chunk_dataframe(parquet_path, max_chunk_size=100):
    """
    Reads a DataFrame from a Parquet file, preprocesses the text data by cleaning whitespace,
    chunks the text by sentence with a maximum size, and filters out entries with no sentences.

    Parameters:
    - parquet_path: Path to the Parquet file.
    - max_chunk_size: Maximum number of words per text chunk.

    Returns:
    - df_filtered: DataFrame with processed text and filtered entries.
    """
    
    # Read the DataFrame from the Parquet file
    df = pd.read_parquet(parquet_path)
        
    # Clean the text
    df['text'] = df['text'].swifter.apply(lambda x: re.sub('\s+', ' ', str(x).replace('\n', ' ')).strip())
    # Removing abstract
    df['text'] = df['text'].apply(lambda x: ' '.join(x.split()[250:]))
    
    # Function to chunk text by sentence
    def chunk_text_by_sentence(text, max_chunk_size=100):
        sentences = re.split('(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = []
        current_chunk_size = 0
        
        for sentence in sentences:
            sentence_size = len(sentence.split(' '))
            if current_chunk_size + sentence_size > max_chunk_size:
                chunks.append(' '.join(current_chunk))
                current_chunk = []
                current_chunk_size = 0
            current_chunk.append(sentence)
            current_chunk_size += sentence_size
            
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    # Apply chunking to the text
    df['text_chunks'] = df['text'].swifter.apply(lambda x: chunk_text_by_sentence(x, max_chunk_size))
    # Count the number of sentences and filter
    df_filtered = df[df['text_chunks'].swifter.apply(len) > 3]
    
    return df_filtered[['label','text','text_chunks']]


def generate_embeddings(df_filtered, model_name='all-MiniLM-L6-v2'):
    """
    Generate embeddings for chunks of text in the DataFrame using SentenceTransformer.

    Parameters:
    - df_filtered: DataFrame containing the text chunks to be processed.
    - model_name: Name of the SentenceTransformer model to use.

    Returns:
    - new_df: DataFrame containing the original document IDs and their embeddings.
    """
    # Load the model with the specified model name, using CUDA if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer(model_name, device=device)
    model.to(device)
    
    print(f"Using device: {device}")

    new_data = []

    # Process each row in the DataFrame
    for index, row in tqdm(df_filtered.iterrows(), total=df_filtered.shape[0]):
        label = row['label']
        document_chunks = row['text_chunks']
        original_text = row['text'] 
        # Generate sentence embeddings for each chunk
        embeddings3d = model.encode(document_chunks, convert_to_tensor=True)
        
        # Move tensors to CPU and convert to list
        new_data.append({'label': label, 'embedding': embeddings3d.cpu().numpy().tolist(),'original_text': original_text})

    # Create a new DataFrame with the embeddings
    new_df = pd.DataFrame(new_data)
    
    return new_df


# Make sure to disable tokenizers parallelism if you are using transformers
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def find_medoid(cluster_points):
    distances = pdist(cluster_points, 'euclidean')
    distance_matrix = squareform(distances)
    medoid_index = np.argmin(distance_matrix.sum(axis=0))
    return medoid_index

def process_row(row, n_clusters):
    embeddings = np.array(row['embedding'], dtype=np.float32)
    original_text = row['original_text']
    if len(embeddings) < n_clusters:
        return {'label': row['label'], 'medoids': embeddings.tolist(), 'cluster_sizes': [1] * len(embeddings)}
    
    n_components_value = min(3, len(embeddings))
    pca = PCA(n_components=n_components_value)
    embeddings3d = pca.fit_transform(embeddings)
    
    clustering_model = AgglomerativeClustering(n_clusters=n_clusters)
    clustering_model.fit(embeddings3d)
    labels = clustering_model.labels_
    
    medoids = []
    cluster_sizes = []
    for i in range(n_clusters):
        cluster_points = embeddings3d[labels == i]
        if cluster_points.size == 0:
            continue
        medoid_index = find_medoid(cluster_points)
        original_medoid = embeddings[labels == i][medoid_index]
        cluster_size = len(cluster_points)
        
        medoids.append(original_medoid.tolist())
        cluster_sizes.append(cluster_size)
    return {'label': row['label'], 'medoids': medoids, 'cluster_sizes': cluster_sizes,'original_text': original_text }

def parallel_process_embeddings_to_medoids_swifter(embeddings_df, n_clusters):
    # Adjust the process_row function to work with swifter.apply
    results = embeddings_df.swifter.apply(lambda row: process_row(row, n_clusters), axis=1)
    return pd.DataFrame(list(results))

def main_workflow(parquet_path, output_path):
    processed_df = preprocess_and_chunk_dataframe(parquet_path)  # This function needs to be defined
    #print(processed_df.columns)
    embeddings_df = generate_embeddings(processed_df)
    #print(embeddings_df.columns) 
    medoids_df = parallel_process_embeddings_to_medoids_swifter(embeddings_df, n_clusters=8)
    #print(medoids_df.columns) 
    medoids_df.to_pickle(output_path)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: script.py <input_parquet_path> <output_pickle_path>")
        sys.exit(1)
    input_parquet_path = sys.argv[1]
    output_pickle_path = sys.argv[2]
    main_workflow(input_parquet_path, output_pickle_path)
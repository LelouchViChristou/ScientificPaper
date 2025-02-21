import subprocess
import glob
import os

def run_as_subprocess(input_folder, output_folder, script_path):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    parquet_files = glob.glob(os.path.join(input_folder, '*.parquet'))
    for parquet_file in parquet_files:
        output_file = os.path.join(output_folder, os.path.basename(parquet_file).replace('.parquet', '_processed.pkl'))
        
        # Call getMedoids.py as a subprocess, passing the input and output file paths
        subprocess.run(['python', script_path, parquet_file, output_file], check=True)
        print(f"Processed {parquet_file} and saved to {output_file}")

# Example usage:
input_folder = 'arxivPartitions'  # Adjust to your input folder path
output_folder = 'processed_partitions_8_clusters_arxiv'  # Adjust to your output folder path
script_path = 'getMedoids_arxiv.py'  # Ensure this is the correct path to getMedoids.py
run_as_subprocess(input_folder, output_folder, script_path)

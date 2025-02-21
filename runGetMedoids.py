import subprocess
import glob
import os

def run_as_subprocess(input_folder, output_folder, script_path):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    parquet_files = glob.glob(os.path.join(input_folder, '*.parquet'))
    for parquet_file in parquet_files:
        output_file = os.path.join(output_folder, os.path.basename(parquet_file).replace('.parquet', '_processed.pkl'))
        
        # Call the main script as a subprocess
        subprocess.run(['python', script_path, parquet_file, output_file], check=True)
        print(f"Processed {parquet_file} and saved to {output_file}")

# Example usage:
input_folder = 'wikiPartitions'
output_folder = 'processed_partitions_4_clusters'
script_path = 'getMedoids.py'  # The path to the script modified in Step 1
run_as_subprocess(input_folder, output_folder, script_path)

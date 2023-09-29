import os
import subprocess

# Set your source directory (the directory containing the .stan files)
source_directory = './stanc3numpyro_models'

# List all files in the source directory
files = os.listdir(source_directory)

# Filter for .stan files
stan_files = [file for file in files if file.endswith('.stan')]

# Set the stanc command
stanc_command = "stanc --numpyro --o {output_file} {input_file}"

# Iterate through the .stan files and run the stanc command for each
for stan_file in stan_files:
    input_file_path = os.path.join(source_directory, stan_file)
    output_file_name = stan_file.replace('.stan', '_numpyro.py')
    output_file_path = os.path.join(source_directory, output_file_name)
    
    command = stanc_command.format(input_file=input_file_path, output_file=output_file_path)
    
    try:
        subprocess.run(command, shell=True, check=True)
        print(f"Processed {input_file_path} and generated {output_file_path}")
    except subprocess.CalledProcessError as e:
        print(f"Error processing {input_file_path}: {e}")

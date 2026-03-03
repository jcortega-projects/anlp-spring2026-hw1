import modal

# 1. Define the App and the Environment
app = modal.App("llama-addition-sweep")

# Define the container image and install dependencies
image = modal.Image.debian_slim(python_version="3.11").pip_install("torch")

# 2. Define the Cloud Function
# We request an A10G GPU (a great balance of cost/performance)
@app.function(image=image, gpu="A10G")
def train_llama(dim: int, n_layers: int, batch_size: int):
    # This code runs entirely in the cloud!
    import torch
    
    print(f"Starting training with dim={dim}, layers={n_layers}, batch={batch_size}")
    
    # ... your existing PyTorch training loop goes here ...
    # e.g., model = Llama(dim=dim, n_layers=n_layers)
    # ...
    
    return f"Finished dim={dim} with final loss: X"

# 3. Local Entrypoint
@app.local_entrypoint()
def main():
    # Define your different hyperparameter configurations
    # (dim, n_layers, batch_size)
    configs = [
        (12, 4, 512),
        (16, 4, 512),
        (32, 6, 256),
    ]
    
    # starmap runs all of these configurations in parallel on separate GPUs!
    for result in train_llama.starmap(configs):
        print(result)
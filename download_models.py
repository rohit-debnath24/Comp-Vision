import requests
import os

def download_file(url, filename):
    print(f"Downloading {url} to {filename}...")
    headers = {'User-Agent': 'Mozilla/5.0'}
    try:
        response = requests.get(url, stream=True, headers=headers, timeout=600) # Increased timeout for large files
        if response.status_code == 200:
            with open(filename, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024*1024): # 1MB chunks
                    f.write(chunk)
            print("Done.")
            return True
        else:
            print(f"Failed to download. Status code: {response.status_code}")
            return False
    except Exception as e:
        print(f"Error: {e}")
        return False

models_dir = "models"
os.makedirs(models_dir, exist_ok=True)

# Sources found via search
links = [
    ("https://github.com/yakhyo/face-reidentification/releases/download/v0.1.0/det_2.5g.onnx", "det_model.onnx"),
    ("https://huggingface.co/facefusion/models-3.0.0/resolve/main/arcface_w600k_r50.onnx", "rec_model.onnx")
]

for url, name in links:
    path = os.path.join(models_dir, name)
    if not download_file(url, path):
        print(f"ERROR: Failed to download {name}")

# EchoMimicV3 Docker CLI

Dockerized CLI wrapper for EchoMimic-V3 on NVIDIA GPU servers. This wrapper simplifies running `infer_flash.py` from the upstream repository in a containerized environment.

## Project Structure

- `cli/echomimicv3.py`: The main Python CLI wrapper.
- `Dockerfile`: Defines the GPU-ready Docker image.
- `docker-compose.yml`: Configures the services, volumes, and environment for runtime.
- `.env`: For API keys, tokens, and local path configurations.
- `input/`: Directory for your source images and audio files.
- `output/`: Directory where generated videos are saved.
- `models/`: Directory to store the downloaded EchoMimic-V3 models.

## Setup Instructions

### 1) Prepare Folders

Create the necessary directories for input, output, models, and cache:
```bash
mkdir -p input output models cache/huggingface
```

### 2) Configure Environment

Copy `.env.example` to `.env` and edit it to include your API tokens and define your host paths.

```env
# API Tokens (required for model downloads)
HF_TOKEN=your_hf_token_here
HUGGINGFACE_HUB_TOKEN=your_hf_token_here
MODELSCOPE_API_TOKEN=your_modelscope_token_here

# --- Host Path Configuration ---
# These paths are on your local machine (the "host").
# You can use relative paths (like './input') or absolute paths (like '/mnt/data/echomimic/input').
INPUT_DIR=./input
OUTPUT_DIR=./output
MODELS_DIR=./models
HF_CACHE_DIR=./cache/huggingface

# --- Model Selection ---
# Set to 1 to automatically download models if they are not found in MODELS_DIR.
ECHOMIMIC_AUTO_DOWNLOAD_MODELS=1
# Specify the model variant. Leave empty to use the base 'EchoMimicV3-Flash' version (default).
# You can set it to 'pro' or 'medium' to download those specific variants.
ECHOMIMIC_MODEL_VARIANT=
```

**Important**: The paths `INPUT_DIR`, `OUTPUT_DIR`, etc., are paths on your machine that will be mounted into the Docker container.

### 3) Build the Docker Image

From the project's root directory, run:
```bash
docker compose build
```

### 4) Add Input Files

Place your source image and audio files into the directory specified by `INPUT_DIR` in your `.env` file (e.g., the `input/` folder).

## How to Run

To run the inference, execute the following command from the **root directory of the project**:

```bash
docker compose run --rm echomimicv3 \
  --input-image /workspace/input/adobe.webp \
  --input-audio /workspace/input/upik.wav
```
*Replace `adobe.webp` and `upik.wav` with the names of your files.*

The command will:
1.  Start a new container using the `echomimicv3` image.
2.  Mount the local directories defined in your `.env` file into the container.
3.  Run the `infer_flash.py` script with the provided arguments.
4.  Save the resulting video to your `OUTPUT_DIR` with a unique filename (e.g., `<uuid>.mp4`).
5.  Print the path of the generated video file.

### Optional Flags

You can customize the inference process with these flags:
```bash
docker compose run --rm echomimicv3 \
  --input-image /workspace/input/adobe.webp \
  --input-audio /workspace/input/upik.wav \
  --num-steps 50 \
  --video-length 251
```

## Troubleshooting

### `FileNotFoundError: Input image not found`

This error occurs when the script inside the container cannot find the file you specified (e.g., `/workspace/input/adobe.webp`). This is almost always a volume mount issue.

1.  **Check Your Working Directory**: Ensure you are running the `docker compose run...` command from the root of the project directory, where your `docker-compose.yml` file is located. Relative paths in `docker-compose.yml` (like `./input`) depend on this.
2.  **Verify `.env` Paths**: Double-check that the `INPUT_DIR` path in your `.env` file correctly points to the directory containing your input files on your host machine.
3.  **Check File Existence**: Make sure the file (`adobe.webp` in this case) actually exists in your `INPUT_DIR`.
4.  **Check Permissions**: The directory and the files must be readable by the Docker daemon.

The script has been updated to provide a more detailed error message, which will show the contents of the `/workspace/input` directory inside the container. This can help you see if the volume was mounted correctly but was empty, or if the mount failed entirely.

### Docker Build Fails with Hash Mismatch Error

If the `docker compose build` command fails with an error like `THESE PACKAGES DO NOT MATCH THE HASHES FROM THE REQUIREMENTS FILE`, it's due to an issue with upstream package dependencies. The `Dockerfile` has been updated to work around this by installing `torch` from the official PyTorch index. If you encounter this, ensure you have the latest version of the `Dockerfile` from this repository.

## Model Directory Expectation

The script expects the necessary model files to be in the `MODELS_DIR`. If `ECHOMIMIC_AUTO_DOWNLOAD_MODELS=1`, the application will attempt to download them automatically on the first run. The expected structure is:

- `<MODELS_DIR>/Wan2.1-Fun-V1.1-1.3B-InP`
- `<MODELS_DIR>/chinese-wav2vec2-base`
- `<MODELS_DIR>/transformer/diffusion_pytorch_model.safetensors`

(Or within a `flash` subdirectory inside `MODELS_DIR`).

## Credits

- **AI Models**: For providing the foundational models used in this project.
- **EchoMimic**: For the original EchoMimic-V3 research and implementation.
- **ICT Center Universitas Negeri Semarang**: Supported by the [ICT Center UNNES](https://unnes.ac.id/ictcenter) for development and infrastructure.

# EchoMimicV3 Docker CLI

<p align="center">
  <img src="echomimicv3-cli-wrapper.png" alt="EchoMimicV3 CLI Wrapper Logo" width="600">
</p>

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

## Citation

If you use this tool in your research or projects, please cite the original EchoMimicV3 paper:

```bibtex
@article{meng2025echomimicv3,
  title={EchoMimicV3: 1.3B Parameters are All You Need for Unified Multi-Modal and Multi-Task Human Animation},
  author={Meng, Rang and Wang, Yan and Wu, Weipeng and Zheng, Ruobing and Li, Yuming and Ma, Chenguang},
  journal={arXiv preprint arXiv:2507.03905},
  year={2025}
}
@article{meng2024echomimicv2,
  title={EchoMimicV2: Towards Striking, Simplified, and Semi-Body Human Animation},
  author={Meng, Rang and Zhang, Xingyu and Li, Yuming and Ma, Chenguang},
  journal={arXiv preprint arXiv:2411.10061},
  year={2024}
}
```
If you specifically use this CLI wrapper, please also cite:

```bibtex
@misc{luthfiemka2025echomimicv3cli,
  title={{EchoMimicV3-CLI}: A Dockerized Command-Line Interface for {EchoMimic-V3}},
  author={Kurniawan, Luthfi Maslichul},
  howpublished={\url{https://github.com/luthfiemka/echomimicv3-cli}},
  year={2025},
  note={CLI wrapper for EchoMimic-V3}
}
```

## Credits

This project is built upon the work of many researchers and open-source contributors. We thank them for their invaluable contributions to the field.

### Core Research & Models

- **EchoMimicV3** by Ant Group - The original human animation model that powers this CLI tool
  - Paper: [EchoMimicV3: 1.3B Parameters are All You Need for Unified Multi-Modal and Multi-Task Human Animation](https://arxiv.org/abs/2507.03905)
  - Repository: [antgroup/echomimic_v3](https://github.com/antgroup/echomimic_v3)
  - Authors: Rang Meng, Yan Wang, Weipeng Wu, Ruobing Zheng, Yuming Li, Chenguang Ma

- **EchoMimicV2** - Previous generation of the EchoMimic series
  - Paper: [EchoMimicV2: Towards Striking, Simplified, and Semi-Body Human Animation](https://arxiv.org/abs/2411.10061)
  - Authors: Rang Meng, Xingyu Zhang, Yuming Li, Chenguang Ma

- **Wan2.1-Fun** by Alibaba PAI - Base video generation model
  - Repository: [alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP](https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP)

- **Chinese Wav2Vec 2.0** by Tencent GameMate - Audio feature extraction
  - Repository: [TencentGameMate/chinese-wav2vec2-base](https://huggingface.co/TencentGameMate/chinese-wav2vec2-base)

### Key Dependencies & Frameworks

- **[PyTorch](https://pytorch.org/)** - Deep learning framework
- **[Diffusers](https://huggingface.co/docs/diffusers)** by Hugging Face - Diffusion models library
- **[Transformers](https://huggingface.co/docs/transformers)** by Hugging Face - State-of-the-art NLP and vision models
- **[MoviePy](https://zulko.github.io/moviepy/)** - Video editing and processing
- **[Librosa](https://librosa.org/)** - Audio and music processing
- **[NumPy](https://numpy.org/)** - Numerical computing
- **[PIL/Pillow](https://pillow.readthedocs.io/)** - Image processing

### Infrastructure & Tools

- **[Docker](https://www.docker.com/)** - Containerization platform
- **[NVIDIA CUDA](https://developer.nvidia.com/cuda-zone)** - GPU computing platform
- **[Hugging Face Hub](https://huggingface.co/docs/huggingface_hub)** - Model sharing and downloading
- **[Git](https://git-scm.com/)** - Version control
- **[ICT Center Universitas Negeri Semarang](https://unnes.ac.id/ictcenter)** for development and infrastructure.

### Acknowledgments

- The original EchoMimicV3 research team at Ant Group for open-sourcing their excellent work
- The Hugging Face community for model hosting and the `diffusers` library
- NVIDIA for CUDA and GPU computing resources
- The open-source community for the countless tools and libraries that make this project possible

### License

This project is licensed under the Apache License 2.0, following the original EchoMimicV3 license. See [LICENSE](LICENSE) for details.

### Disclaimer

This is an unofficial CLI wrapper and is not affiliated with or endorsed by Ant Group. It is provided as-is for research and educational purposes.

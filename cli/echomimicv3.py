#!/usr/bin/env python3
import argparse
import os
import shutil
import subprocess
import uuid
import tempfile
import warnings
from pathlib import Path

# Suppress warnings before any other imports
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
os.environ["PYTHONWARNINGS"] = "ignore::FutureWarning,ignore::UserWarning"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="echomimicv3",
        description="Run EchoMimic-V3 lip-sync inference for one image+audio pair.",
    )
    parser.add_argument("--input-image", required=True, help="Path to source image file.")
    parser.add_argument("--input-audio", required=True, help="Path to source audio file.")
    parser.add_argument(
        "--output-dir",
        default=os.getenv("ECHOMIMIC_OUTPUT_DIR", "/workspace/output"),
        help="Output directory for final mp4.",
    )
    parser.add_argument(
        "--models-dir",
        default=os.getenv("ECHOMIMIC_MODELS_DIR", "/workspace/models"),
        help="Model directory.",
    )
    parser.add_argument(
        "--repo-dir",
        default="/opt/echomimic_v3",
        help="Path to local echomimic_v3 repository in container.",
    )
    parser.add_argument("--num-steps", type=int, default=25, help="Sampling steps for inference (higher = better quality, slower).")
    parser.add_argument("--cfg-scale", type=float, default=6.0, help="Classifier-free guidance scale.")
    parser.add_argument("--video-length", type=int, default=81, help="Video length in frames (81 frames = ~3.2s at 25fps). Increase for longer audio.")
    parser.add_argument("--sample-size", type=int, nargs=2, default=[768, 768], metavar=('H', 'W'), help="Output resolution (height width).")
    parser.add_argument(
        "--auto-download-models",
        action="store_true",
        default=os.getenv("ECHOMIMIC_AUTO_DOWNLOAD_MODELS", "1").lower() in ("1", "true", "yes"),
        help="Auto-download missing Flash models on first run.",
    )
    parser.add_argument(
        "--model-variant",
        default=os.getenv("ECHOMIMIC_MODEL_VARIANT", ""),
        help="Model variant to download (e.g., 'pro'). Empty for base 'flash' version.",
    )
    return parser.parse_args()


def ensure_exists(path: Path, label: str) -> None:
    if not path.exists():
        debug_path = path.parent
        contents_msg = ""
        if debug_path.is_dir():
            try:
                contents = [p.name for p in debug_path.iterdir()]
                contents_msg = f"\nDirectory '{debug_path}' exists and contains: {contents}"
            except Exception as e:
                contents_msg = f"\nCould not list directory '{debug_path}': {e}"
        else:
            contents_msg = f"\nParent directory '{debug_path}' does not exist or is not a directory."
            
            # Try to list grandparent if parent doesn't exist
            grandparent = debug_path.parent
            if grandparent.is_dir():
                try:
                    contents = [p.name for p in grandparent.iterdir()]
                    contents_msg += f"\nGrandparent '{grandparent}' contains: {contents}"
                except Exception:
                    pass
        
        raise FileNotFoundError(f"{label} not found: {path}{contents_msg}")


def resolve_flash_models_dir(models_dir: Path) -> Path:
    candidates = [models_dir]
    if models_dir.name == "flash":
        candidates.append(models_dir.parent)
    else:
        candidates.append(models_dir / "flash")

    for candidate in candidates:
        # Check if all required components exist
        wan_model = candidate / "Wan2.1-Fun-V1.1-1.3B-InP"
        transformer = candidate / "transformer" / "diffusion_pytorch_model.safetensors"
        wav2vec = candidate / "chinese-wav2vec2-base"
        
        if wan_model.exists() and transformer.exists() and wav2vec.exists():
            print(f"Found Flash models at: {candidate}", flush=True)
            return candidate

    # Debug: Show what actually exists
    debug_info = []
    for candidate in candidates:
        if candidate.exists():
            contents = []
            for item in candidate.iterdir():
                if item.is_dir():
                    subitems = list(item.iterdir())[:5]  # First 5 items
                    subitems_str = ", ".join([p.name for p in subitems])
                    if len(list(item.iterdir())) > 5:
                        subitems_str += "..."
                    contents.append(f"{item.name}/ ({subitems_str})")
                else:
                    contents.append(item.name)
            debug_info.append(f"{candidate}: {contents}")
        else:
            debug_info.append(f"{candidate}: [does not exist]")

    expected = (
        "Expected one of these layouts:\n"
        f"1) {models_dir}/Wan2.1-Fun-V1.1-1.3B-InP\n"
        f"   {models_dir}/transformer/diffusion_pytorch_model.safetensors\n"
        f"   {models_dir}/chinese-wav2vec2-base\n"
        f"2) {models_dir}/flash/Wan2.1-Fun-V1.1-1.3B-InP\n"
        f"   {models_dir}/flash/transformer/diffusion_pytorch_model.safetensors\n"
        f"   {models_dir}/flash/chinese-wav2vec2-base\n"
        f"\nActual directory contents:\n" + "\n".join(debug_info)
    )
    raise FileNotFoundError(f"Flash model files not found under: {models_dir}\n{expected}")


def merge_dir(src: Path, dst: Path) -> None:
    """Merge src directory into dst directory, overwriting existing files."""
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            if target.exists():
                # Recursively merge if target already exists
                merge_dir(item, target)
            else:
                shutil.copytree(item, target)
        else:
            # Copy file, overwriting if exists
            shutil.copy2(item, target)


def download_hf_repo(repo_id: str, target_path: Path, token: str, allow_patterns: list = None, cache_dir: Path = None):
    """
    Downloads a Hugging Face repo (or parts of it) to a specific directory.
    Uses cache_dir for HuggingFace cache to save bandwidth on re-runs.
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required.") from exc

    print(f"Downloading from '{repo_id}' to '{target_path}'...", flush=True)
    
    if target_path.exists() and any(target_path.iterdir()):
        print(f"  Target '{target_path}' already exists and is not empty. Skipping.", flush=True)
        return

    temp_dir = Path(tempfile.mkdtemp(prefix=f".hf_dl_"))
    try:
        # Use cache_dir if provided to save bandwidth
        download_kwargs = {
            "repo_id": repo_id,
            "allow_patterns": allow_patterns,
            "local_dir": str(temp_dir),
            "token": token,
        }
        
        if cache_dir is not None:
            download_kwargs["cache_dir"] = str(cache_dir)
            print(f"  Using cache dir: {cache_dir}", flush=True)
        
        snapshot_download(**download_kwargs)
        
        # Ensure parent exists
        target_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Move temp contents to target (not temp dir itself)
        if allow_patterns and len(allow_patterns) == 1:
            # Check if we're downloading a specific subfolder
            pattern = allow_patterns[0]
            if "/" in pattern:
                subfolder = pattern.split("/")[0]
                source = temp_dir / subfolder
                if source.exists():
                    shutil.move(str(source), str(target_path))
                else:
                    shutil.move(str(temp_dir), str(target_path))
            else:
                shutil.move(str(temp_dir), str(target_path))
        else:
            # Move entire contents
            shutil.move(str(temp_dir), str(target_path))
            
        print(f"  Successfully downloaded to '{target_path}'.", flush=True)
        
    except Exception as e:
        print(f"  ERROR: Failed to download '{repo_id}': {e}", flush=True)
        if target_path.exists():
            shutil.rmtree(target_path, ignore_errors=True)
        raise
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


def auto_download_flash_models(models_dir: Path, model_variant: str, cache_dir: Path = None) -> Path:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    target_dir = models_dir if models_dir.name == "flash" else models_dir / "flash"
    target_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download Base Model (CORRECT ONE: alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP)
    # This is the Fun-V1.1 variant with 36 input channels, not the standard T2V model
    base_model_target = target_dir / "Wan2.1-Fun-V1.1-1.3B-InP"
    if not base_model_target.exists():
        print("Downloading Wan2.1-Fun-V1.1-1.3B-InP base model (alibaba-pai)...", flush=True)
        download_hf_repo(
            repo_id="alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP",
            target_path=base_model_target,
            token=token,
            cache_dir=cache_dir
        )

    # 2. Download Audio Encoder
    audio_target = target_dir / "chinese-wav2vec2-base"
    if not audio_target.exists():
        print("Downloading chinese-wav2vec2-base...", flush=True)
        download_hf_repo(
            repo_id="TencentGameMate/chinese-wav2vec2-base",
            target_path=audio_target,
            token=token,
            cache_dir=cache_dir
        )

    # 3. Download EchoMimic Transformer (Adapter Weights)
    transformer_target = target_dir / "transformer"
    
    if model_variant:
        # For variant models, download to a temp location first, then move files up
        variant_folder = f"echomimicv3-flash-{model_variant}"
        print(f"Downloading transformer for variant: {model_variant}", flush=True)
        
        temp_variant_dir = Path(tempfile.mkdtemp(prefix="variant_dl_"))
        try:
            from huggingface_hub import snapshot_download
            
            print(f"  Downloading from BadToBest/EchoMimicV3 ({variant_folder})...", flush=True)
            
            download_kwargs = {
                "repo_id": "BadToBest/EchoMimicV3",
                "allow_patterns": [f"{variant_folder}/**"],
                "local_dir": str(temp_variant_dir),
                "token": token,
            }
            if cache_dir is not None:
                download_kwargs["cache_dir"] = str(cache_dir)
            
            snapshot_download(**download_kwargs)
            
            # Move files from nested structure to target
            transformer_target.mkdir(parents=True, exist_ok=True)
            variant_source = temp_variant_dir / variant_folder / "transformer"
            if variant_source.exists():
                merge_dir(variant_source, transformer_target)
            else:
                # Try alternative structure
                variant_source = temp_variant_dir / "transformer"
                if variant_source.exists():
                    merge_dir(variant_source, transformer_target)
                else:
                    raise FileNotFoundError(f"Could not find transformer files in downloaded variant")
                    
            print(f"  Successfully set up variant transformer.", flush=True)
            
        finally:
            if temp_variant_dir.exists():
                shutil.rmtree(temp_variant_dir, ignore_errors=True)
    else:
        # Default Flash: download transformer folder contents directly
        if not transformer_target.exists():
            print("Downloading EchoMimicV3 transformer...", flush=True)
            # Download to temp first to avoid partial downloads
            temp_dl_dir = Path(tempfile.mkdtemp(prefix="transformer_dl_"))
            try:
                from huggingface_hub import snapshot_download
                
                download_kwargs = {
                    "repo_id": "BadToBest/EchoMimicV3",
                    "allow_patterns": ["transformer/**"],
                    "local_dir": str(temp_dl_dir),
                    "token": token,
                }
                if cache_dir is not None:
                    download_kwargs["cache_dir"] = str(cache_dir)
                
                snapshot_download(**download_kwargs)
                
                # Move contents from temp_dir/transformer/ to target/
                source = temp_dl_dir / "transformer"
                if source.exists():
                    transformer_target.mkdir(parents=True, exist_ok=True)
                    merge_dir(source, transformer_target)
                else:
                    # If flat structure, move everything
                    merge_dir(temp_dl_dir, transformer_target)
                    
                print(f"  Successfully downloaded transformer.", flush=True)
                
            finally:
                if temp_dl_dir.exists():
                    shutil.rmtree(temp_dl_dir, ignore_errors=True)

    return target_dir


def get_config_path(repo_dir: Path) -> Path:
    """
    Find the correct config file path. The infer_flash.py expects config/wan2.1/wan_civitai.yaml
    but the repo might have it at config/config.yaml. We need to handle both cases.
    """
    # Expected path by infer_flash.py
    expected_path = repo_dir / "config" / "wan2.1" / "wan_civitai.yaml"
    
    # Alternative path where it might actually be
    alt_path = repo_dir / "config" / "config.yaml"
    
    if expected_path.exists():
        return expected_path
    
    if alt_path.exists():
        # Create the expected directory structure and symlink/copy the file
        expected_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Try to create a symlink first, fall back to copy
        try:
            if not expected_path.exists():
                expected_path.symlink_to(alt_path)
                print(f"Created symlink: {expected_path} -> {alt_path}", flush=True)
        except (OSError, NotImplementedError):
            # If symlink fails (e.g., on Windows or permission issues), copy the file
            shutil.copy2(alt_path, expected_path)
            print(f"Copied config: {expected_path} from {alt_path}", flush=True)
        
        return expected_path
    
    # If neither exists, return the expected path and let it fail with a clear error
    return expected_path


def run_flash(
    repo_dir: Path,
    models_dir: Path,
    image_path: Path,
    audio_path: Path,
    save_path: Path,
    num_steps: int,
    cfg_scale: float,
    video_length: int,
    sample_size: list,
) -> Path:
    infer_script = repo_dir / "infer_flash.py"
    
    # Use the function to get the correct config path
    config_path = get_config_path(repo_dir)
    
    model_name = models_dir / "Wan2.1-Fun-V1.1-1.3B-InP"
    transformer_path = models_dir / "transformer" / "diffusion_pytorch_model.safetensors"
    wav2vec_dir = models_dir / "chinese-wav2vec2-base"

    # Verify all required files exist
    for file_path, label in (
        (infer_script, "infer_flash.py"),
        (config_path, "Flash config"),
        (model_name, "Flash WAN model"),
        (transformer_path, "Flash transformer"),
        (wav2vec_dir, "Flash wav2vec model"),
    ):
        ensure_exists(file_path, label)

    # Set environment variable to suppress warnings in subprocess
    env = os.environ.copy()
    env["PYTHONWARNINGS"] = "ignore::FutureWarning,ignore::UserWarning"

    command = [
        "python3",
        str(infer_script),
        "--image_path", str(image_path),
        "--audio_path", str(audio_path),
        "--save_path", str(save_path),
        "--config_path", str(config_path),
        "--model_name", str(model_name),
        "--transformer_path", str(transformer_path),
        "--wav2vec_model_dir", str(wav2vec_dir),
        "--num_inference_steps", str(num_steps),
        "--guidance_scale", str(cfg_scale),
        "--video_length", str(video_length),
        "--sample_size", str(sample_size[0]), str(sample_size[1]),
        "--prompt", "The person is speaking.",  # Required prompt
    ]
    print(f"Running command: {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=str(repo_dir), check=True, env=env)
    return save_path / f"{image_path.stem}_output.mp4"


def main() -> int:
    args = parse_args()
    repo_dir = Path(args.repo_dir).expanduser().resolve()
    image_path = Path(args.input_image).expanduser().resolve()
    audio_path = Path(args.input_audio).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    models_dir = Path(args.models_dir).expanduser().resolve()

    # Set up HuggingFace cache directory to save bandwidth
    # Use HF_CACHE_DIR env var or default to /workspace/cache/huggingface
    cache_dir = Path(os.getenv("HF_CACHE_DIR", "/workspace/cache/huggingface"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Set environment variable for HuggingFace Hub to use this cache
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache_dir / "hub")

    ensure_exists(repo_dir, "EchoMimic-V3 repo")
    ensure_exists(image_path, "Input image")
    ensure_exists(audio_path, "Input audio")
    models_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        flash_models_dir = resolve_flash_models_dir(models_dir)
    except FileNotFoundError:
        if not args.auto_download_models:
            raise
        print("Missing Flash models. Downloading from Hugging Face...", flush=True)
        auto_download_flash_models(models_dir, args.model_variant, cache_dir=cache_dir)
        flash_models_dir = resolve_flash_models_dir(models_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    case_id = str(uuid.uuid4())
    temp_output_root = output_dir / "_runs" / case_id
    temp_output_root.mkdir(parents=True, exist_ok=True)
    staged_image = temp_output_root / f"input{image_path.suffix or '.png'}"
    staged_audio = temp_output_root / f"input{audio_path.suffix or '.wav'}"
    shutil.copy2(image_path, staged_image)
    shutil.copy2(audio_path, staged_audio)

    produced_video = run_flash(
        repo_dir=repo_dir,
        models_dir=flash_models_dir,
        image_path=staged_image,
        audio_path=staged_audio,
        save_path=temp_output_root,
        num_steps=args.num_steps,
        cfg_scale=args.cfg_scale,
        video_length=args.video_length,
        sample_size=args.sample_size,
    )
    ensure_exists(produced_video, "Generated video")

    final_output = output_dir / f"{case_id}.mp4"
    shutil.copy2(produced_video, final_output)
    print(final_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
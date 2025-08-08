# VLM Image Filtering

A simple image filtering tool that uses Vision Language Models (VLM) via Ollama to analyze images for dataset quality assessment.

**Note**
This tool is part of a larger project for creating a web-scraped image dataset for training YOLO models. The full project is available [on HuggingFace](https://huggingface.co/datasets/lreal/BingRecycle40k).

## Overview

This tool processes images using VLM models to evaluate them based on specific criteria for training dataset quality. It's designed to handle large datasets efficiently with memory management optimizations.

## Features

- **Image Processing**: Processes images without resizing (maintains original quality)
- **Class Name Extraction**: Automatically extracts class names from filenames (format: `classname_000002.jpg`)
- **VLM Integration**: Uses VLM models via Ollama API for image analysis
- **Structured Output**: Saves results as JSON files with parsed responses
- **Batch Processing**: Processes entire directories of images recursively
- **Memory Management**: Optimized for large datasets (tested with 60k+ images, <4GB RAM usage)

## Criteria Analyzed

For each image, the VLM with the current prompt.txt evaluates four criteria:

1. **Correct Image**: Does this image contain a(n) [class_name], and no other objects that are not a(n) [class_name]?
2. **White Background**: Does the image have a white background with no patterns/items in the background?
3. **Photorealistic**: Does this image appear to be photorealistic, not an illustration or drawing?
4. **No Watermarks**: Does this image not contain any large watermarks or blemishes?

Note: [class_name] gets replaced by the current classname extracted from the filename

## Requirements used in project

- Python 3.12+
- Ollama server running with VLM model (e.g., `qwen2.5vl:7b`)
- Required Python packages (see `requirements.txt`)

## Setup

1. **Create and activate virtual environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure Ollama is running** with a VLM model:
   ```bash
   # Check if Ollama is running
   curl http://localhost:11434/api/tags
   
   # If VLM model is not available, pull it
   ollama pull qwen2.5vl:7b
   ```

## Ollama with Docker notice
If you are unable to connect to Ollama or Ollama + OpenWebUI running in a docker container, please remember to make sure the PORTS for the container when doing
```
sudo docker ps
```
Looks like
```
PORTS
0.0.0.0:11434->11434/tcp
```

## Usage

### Basic Usage

```bash
python vlm_filter.py
```

This will:
- Process images from `../sampled_images/` (default input directory)
- Save results to `./output/` (default output directory)
- Use the default VLM model (`qwen2.5vl:7b`), this model has the best blend of speed/accuracy, use the 34b model if speed is less of an issue

### Custom Parameters

```bash
python vlm_filter.py \
    --input-dir /path/to/input/images \
    --output-dir /path/to/output \
    --ollama-url http://localhost:11434 \
    --model qwen2.5vl:7b \
    --visualize \
    --batch-size 25
```

### Command Line Arguments

- `--input-dir`: Input directory containing images (default: `../sampled_images`)
- `--output-dir`: Output directory for JSON results (default: `./output`)
- `--ollama-url`: Ollama server URL (default: `http://localhost:11434`)
- `--model`: VLM model name (default: `qwen2.5vl:7b`)
- `--visualize`: Generate visualization images with results box overlaid
- `--batch-size`: Number of images to process before memory cleanup (default: 25)

## Input Format

Images should be named in the format: `classname_000002.jpg`

Examples:
- `aerosol_can_000002.jpg` → derived class name: `aerosol_can`
- `broken_glass_fragment_000076.jpg` → derived class name: `broken_glass_fragment`
- `candy_paper_wrapper_000106.jpg` → derived class name: `candy_paper_wrapper`

## Output Format

Results are saved as JSON files with the following structure:

```json
{
  "filename": "classname_000002.jpg",
  "class_name": "classname",
  "overall_result": "PASS",
  "correct_image": "yes",
  "white_background": "yes",
  "photorealistic": "yes",
  "no_watermarks_blemishes": "yes",
  "prompt": "For the following questions answer yes/no...",
  "vlm_response": "1. yes 2. yes 3. yes 4. yes"
}
```

## Memory Management

The script includes aggressive memory management optimizations:

- **Per-image cleanup**: Large variables are deleted after each image
- **Batch processing**: Memory cleanup every 25 images (configurable)
- **Threshold-based cleanup**: Automatic cleanup when memory exceeds 2GB
- **Session management**: HTTP session cache clearing when needed

**Note**: This is a working implementation optimized for functionality rather than maximum performance. While it handles large datasets efficiently (tested with 60k+ images under 4GB memory usage), there may be room for further optimization/improvements.

## Performance

- **Memory usage**: <4GB for 60k+ images
- **Processing speed**: ~1-1.5 seconds per image (depends on model and hardware, I'm using a RTX 3090 and Ryzen 7 3700x CPU)
- **Reliability**: Stable for large datasets with memory management

## Troubleshooting

### High Memory Usage
- Reduce batch size: `--batch-size 15`
- Disable visualization if not needed
- Ensure adequate RAM is available

### Model Issues
- Verify Ollama is running: `curl http://localhost:11434/api/tags`
- Check model is available: `ollama list`
- Pull model in Ollama if needed: `ollama pull qwen2.5vl:7b`

### Processing Errors
- Check image format (supports: jpg, jpeg, png, bmp, tiff, webp)
- Verify filename format: `classname_000002.jpg`
- Check file permissions and disk space 

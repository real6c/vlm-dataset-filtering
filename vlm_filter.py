#!/usr/bin/env python3
"""
VLM Image Filtering Script

This script processes images using VLM (Vision Language Model) via Ollama to mark them on different criteria:
1. Does this image contain a(n) [class_name], and no other objects that are not a(n) [class_name]?
2. Does the image have a white background with no patterns/items in the background?
3. Does this image appear to be photorealistic, not an illustration or drawing?
4. Does this image not contain any large watermarks or blemishes?

The script passes images directly to the VLM without resizing and saves results as JSON files.
"""

import os
import json
import re
import base64
import requests
import gc
import sys
from pathlib import Path
from typing import Dict, Tuple, Optional
from PIL import Image, ImageDraw, ImageFont
import io
from tqdm import tqdm


class LLaVAFilter:
    def __init__(self, ollama_url: str = "http://localhost:11434", model: str = "qwen2.5vl:7b", visualize: bool = False):
        """
        Initialize VLM Filter with Ollama connection.
        
        Args:
            ollama_url: URL of the Ollama server
            model: Name of the VLM model to use (default: qwen2.5vl:7b)
            visualize: Whether to generate visualization images
        """
        self.ollama_url = ollama_url
        self.model = model
        self.api_url = f"{ollama_url}/api/generate"
        self.visualize = visualize
        
        # Create a requests session for better connection management
        self.session = requests.Session()
        self.session.headers.update({'Content-Type': 'application/json'})
        
        # Load the prompt template
        self.prompt_template = self._load_prompt_template()
    
    def __del__(self):
        """Cleanup method to close the requests session."""
        if hasattr(self, 'session'):
            self.session.close()
    
    def close(self):
        """Explicitly close the requests session."""
        if hasattr(self, 'session'):
            self.session.close()
    
    def _clear_session_cache(self):
        """Clear the requests session cache to free memory."""
        if hasattr(self, 'session'):
            self.session.close()
            self.session = requests.Session()
            self.session.headers.update({'Content-Type': 'application/json'})
    
    def _load_prompt_template(self) -> list:
        """Load the prompt templates from prompt.txt file."""
        prompt_file = Path(__file__).parent / "prompt.txt"
        if not prompt_file.exists():
            raise FileNotFoundError(f"Prompt file not found: {prompt_file}")
        
        with open(prompt_file, 'r') as f:
            prompts = f.readlines()
        
        # Clean up prompts and return only numbered questions (skip header)
        numbered_prompts = []
        for prompt in prompts:
            prompt = prompt.strip()
            if prompt and (prompt.startswith('1.') or prompt.startswith('2.') or prompt.startswith('3.') or prompt.startswith('4.')):
                numbered_prompts.append(prompt)
        
        return numbered_prompts
    
    def _encode_image(self, image_path: Path) -> str:
        """Encode image to base64 string without resizing."""
        image_bytes = None
        encoded = None
        try:
            with open(image_path, 'rb') as f:
                image_bytes = f.read()
            encoded = base64.b64encode(image_bytes).decode('utf-8')
            # Clear the large image_bytes immediately
            del image_bytes
            image_bytes = None
            return encoded
        except Exception as e:
            print(f"Error encoding image {image_path}: {e}")
            return ""
        finally:
            # Ensure cleanup
            if image_bytes is not None:
                del image_bytes
                image_bytes = None
            if encoded is not None:
                # Don't delete encoded here as it's being returned
                pass
    
    def _create_visualization(self, image_path: Path, result: Dict, output_path: Path):
        """
        Create a visualization image with results overlaid.
        
        Args:
            image_path: Path to the original image
            result: Processing results dictionary
            output_path: Path to save the visualization
        """
        img = None
        vis_img = None
        overlay = None
        draw = None
        try:
            # Open the original image
            img = Image.open(image_path)
            # Convert to RGB if necessary
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Create a copy for drawing
            vis_img = img.copy()
            draw = ImageDraw.Draw(vis_img)
            
            # Try to load a font, fall back to default if not available
            try:
                # Try to use a larger font if available
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
                small_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
            except:
                try:
                    # Try system font
                    font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 16)
                    small_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 14)
                except:
                    # Fall back to default font
                    font = ImageFont.load_default()
                    small_font = ImageFont.load_default()
            
            # Define text to overlay
            class_name = result.get('class_name', 'unknown')
            overall_result = result.get('overall_result', 'unknown')
            
            # Get individual results from the new structure
            correct_image = result.get('correct_image', 'unknown')
            white_background = result.get('white_background', 'unknown')
            photorealistic = result.get('photorealistic', 'unknown')
            no_watermarks = result.get('no_watermarks_blemishes', 'unknown')
            
            # Determine PASS/FAIL color
            if overall_result == "PASS":
                pass_fail_color = (0, 255, 0)  # Green
            elif overall_result == "FAIL":
                pass_fail_color = (255, 0, 0)  # Red
            else:
                pass_fail_color = (255, 255, 0)  # Yellow
            
            # Create descriptive labels for each result
            result_labels = [
                f"1. Contains only {class_name}: {correct_image}",
                f"2. White background: {white_background}",
                f"3. Photorealistic: {photorealistic}",
                f"4. No watermarks: {no_watermarks}"
            ]
            
            lines = [
                f"class_name: {class_name}",
                f"{overall_result}",
                *result_labels
            ]
            
            # Calculate text positioning
            line_height = 25
            start_y = 10
            start_x = 10
            
            # Draw semi-transparent background for text
            # Handle multiline text by splitting and measuring each line
            max_width = 0
            for line in lines:
                # Split line if it contains newlines
                sublines = line.split('\n')
                for subline in sublines:
                    try:
                        width = int(draw.textlength(subline, font=font))
                        max_width = max(max_width, width)
                    except:
                        # Fallback: estimate width based on character count
                        max_width = max(max_width, len(subline) * 10)
            
            text_width = max_width + 20
            text_height = len(lines) * line_height + 20
            
            # Create a semi-transparent overlay
            overlay = Image.new('RGBA', (text_width, text_height), (0, 0, 0, 180))
            vis_img.paste(overlay, (start_x, start_y), overlay)
            
            # Draw text
            y_pos = start_y + 10
            for i, line in enumerate(lines):
                if i == 0:  # class_name line
                    color = (255, 255, 255)  # White
                    current_font = font
                elif i == 1:  # PASS/FAIL line
                    color = pass_fail_color
                    current_font = font
                else:  # result lines
                    color = (0, 150, 255)  # Blue
                    current_font = small_font
                
                draw.text((start_x + 10, y_pos), line, fill=color, font=current_font)
                y_pos += line_height
            
            # Save the visualization
            vis_img.save(output_path, 'JPEG', quality=95)
            
        except Exception as e:
            print(f"Error creating visualization for {image_path.name}: {e}")
        finally:
            # Aggressive cleanup of all image objects to prevent memory leaks
            if draw is not None:
                del draw
                draw = None
            if overlay is not None:
                overlay.close()
                del overlay
                overlay = None
            if vis_img is not None:
                vis_img.close()
                del vis_img
                vis_img = None
            if img is not None:
                img.close()
                del img
                img = None
            # Force garbage collection
            gc.collect()
    
    def _extract_class_name(self, filename: str) -> str:
        """
        Extract class name from filename.
        
        Args:
            filename: Filename in format 'classname_000002.jpg'
            
        Returns:
            Extracted class name
        """
        # Remove extension and extract class name (everything before the last underscore and number)
        name_without_ext = Path(filename).stem
        # Use regex to find the class name (everything before the last underscore followed by numbers)
        match = re.match(r'(.+)_\d+$', name_without_ext)
        if match:
            return match.group(1)
        else:
            # Fallback: return everything before the last underscore
            return name_without_ext.rsplit('_', 1)[0]
    
    def _call_llava_single_prompt(self, image_base64: str, prompt: str, max_retries: int = 3) -> Tuple[Optional[str], str]:
        """
        Call LLaVA via Ollama API with a single prompt and retry logic for unparseable responses.
        
        Args:
            image_base64: Base64 encoded image
            prompt: The prompt to send to LLaVA
            max_retries: Maximum number of retry attempts
            
        Returns:
            Tuple of (LLaVA response or None if failed, the exact prompt sent)
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": [image_base64],
            "stream": False
        }
        
        for attempt in range(max_retries):
            response = None
            llava_response = None
            try:
                response = self.session.post(self.api_url, json=payload, timeout=60)
                response.raise_for_status()
                llava_response = response.json().get('response', '').strip()
                
                # Check if response is parseable
                if self._is_response_parseable(llava_response):
                    return llava_response, prompt
                else:
                    print(f"Attempt {attempt + 1}: Unparseable response format, retrying...")
                    if attempt < max_retries - 1:
                        continue
                    else:
                        print(f"Failed to get parseable response after {max_retries} attempts")
                        return llava_response, prompt  # Return the last response even if unparseable
                        
            except requests.exceptions.RequestException as e:
                print(f"Error calling LLaVA (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    return None, prompt
            finally:
                # Clear response object to free memory
                if response is not None:
                    response.close()
                    del response
                    response = None
                if llava_response is not None:
                    del llava_response
                    llava_response = None
        
        return None, prompt
    
    def _is_response_parseable(self, response: str) -> bool:
        """
        Check if the VLM response is in a parseable format.
        
        Args:
            response: Raw VLM response
            
        Returns:
            True if response can be parsed, False otherwise
        """
        if not response:
            return False
        
        response_lower = response.lower().strip()
        
        # Check for numbered responses like "1. yes 2. no 3. yes 4. yes"
        numbered_pattern = r'(\d+)\.\s*(yes|no)'
        numbered_matches = re.findall(numbered_pattern, response_lower)
        
        # If we find numbered responses, it's parseable
        if len(numbered_matches) >= 2:  # At least 2 numbered responses
            return True
        
        # Check for simple yes/no responses
        yes_no_count = len(re.findall(r'\b(yes|no)\b', response_lower))
        if yes_no_count >= 2:  # At least 2 yes/no responses
            return True
        
        # Check for exact yes/no match (single response)
        if response_lower in ['yes', 'no']:
            return True
        
        return False
    
    def _parse_llava_response(self, response: str) -> str:
        """
        Parse LLaVA response into simple yes/no format.
        
        Args:
            response: Raw LLaVA response
            
        Returns:
            Parsed response as 'yes' or 'no'
        """
        try:
            response_lower = response.lower().strip()
            
            # First check for exact yes/no matches
            if response_lower in ['yes', 'no']:
                return response_lower
            
            # Handle numbered responses like "1. yes 2. yes 3. yes 4. yes"
            # Look for patterns like "1. yes", "2. yes", etc.
            numbered_pattern = r'\d+\.\s*(yes|no)'
            numbered_matches = re.findall(numbered_pattern, response_lower)
            if numbered_matches:
                # Return the first match (assuming all are the same for a single prompt)
                return numbered_matches[0]
            
            # Try to extract yes/no from the response using word boundaries
            yes_no_match = re.search(r'\b(yes|no)\b', response_lower)
            if yes_no_match:
                return yes_no_match.group(1)
            
            # If no clear yes/no found, return unknown
            return 'unknown'
            
        except Exception as e:
            print(f"Error parsing LLaVA response: {e}")
            return 'error'
    
    def _parse_combined_response(self, response: str) -> list:
        """
        Parse the combined VLM response to extract individual yes/no answers.
        
        Args:
            response: Raw VLM response containing multiple prompts
            
        Returns:
            List of parsed responses (yes/no) for each prompt
        """
        parsed_responses = []
        response_lower = response.lower().strip()
        
        # Look for patterns like "1. yes", "2. no", etc.
        numbered_pattern = r'(\d+)\.\s*(yes|no)'
        numbered_matches = re.findall(numbered_pattern, response_lower)
        
        # Create a dictionary to store answers by prompt number
        answers = {}
        for prompt_num, answer in numbered_matches:
            answers[int(prompt_num)] = answer
        
        # Extract answers in order (1, 2, 3, 4)
        for i in range(1, 5):
            if i in answers:
                parsed_responses.append(answers[i])
            else:
                # If we can't find a numbered response, try to extract yes/no from the response
                # This handles cases where the model doesn't use numbered format
                yes_no_match = re.search(r'\b(yes|no)\b', response_lower)
                if yes_no_match:
                    parsed_responses.append(yes_no_match.group(1))
                else:
                    parsed_responses.append('unknown')
        
        # If we still don't have 4 responses, pad with 'unknown'
        while len(parsed_responses) < 4:
            parsed_responses.append('unknown')
        
        return parsed_responses[:4]  # Ensure we only return 4 responses
    
    def process_image(self, image_path: Path) -> Dict:
        """
        Process a single image through VLM with all four prompts sent at once.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary containing processing results with the following structure:
            {
                'filename': str,
                'class_name': str,
                'overall_result': str,
                'prompt': str,
                'vlm_response': str,
                'correct_image': str,
                'white_background': str,
                'photorealistic': str,
                'no_watermarks_blemishes': str
            }
        """
        image_base64 = None
        vlm_response = None
        exact_prompt = None
        parsed_responses = None
        result = None
        
        try:
            # Extract class name from filename
            class_name = self._extract_class_name(image_path.name)
            
            # Encode image
            image_base64 = self._encode_image(image_path)
            if not image_base64:
                return {
                    'filename': image_path.name,
                    'class_name': class_name,
                    'error': f'Failed to encode image'
                }
            
            # Combine all prompts into a single prompt
            combined_prompt = "For the following questions answer yes/no\n\n"
            for i, prompt_template in enumerate(self.prompt_template, 1):
                # Replace [class_name] in the prompt and remove the existing number
                prompt = prompt_template.replace('[class_name]', class_name)
                # Remove the existing number at the beginning (e.g., "1. " -> "")
                prompt = re.sub(r'^\d+\.\s*', '', prompt)
                combined_prompt += f"{i}. {prompt}\n"
            
            # Call VLM with the combined prompt
            vlm_response, exact_prompt = self._call_llava_single_prompt(image_base64, combined_prompt)
            
            # Clear the large base64 string immediately after use
            del image_base64
            image_base64 = None
            
            if vlm_response is None:
                return {
                    'filename': image_path.name,
                    'class_name': class_name,
                    'error': f'Failed to get VLM response'
                }
            
            # Parse the response to extract individual answers
            parsed_responses = self._parse_combined_response(vlm_response)
            
            # Ensure we have exactly 4 responses
            while len(parsed_responses) < 4:
                parsed_responses.append('unknown')
            parsed_responses = parsed_responses[:4]
            
            # Create result dictionary with the correct structure
            result = {
                'filename': image_path.name,
                'class_name': class_name,
                'prompt': exact_prompt,
                'vlm_response': vlm_response,
                'correct_image': parsed_responses[0],  # prompt1: Does this image contain a(n) [class_name]...
                'white_background': parsed_responses[1],  # prompt2: Does the image have a white background...
                'photorealistic': parsed_responses[2],  # prompt3: Does this image appear to be photorealistic...
                'no_watermarks_blemishes': parsed_responses[3]  # prompt4: Does this image not contain any large watermarks...
            }
            
            # Determine overall PASS/FAIL - all must be 'yes' to pass
            all_yes = all(response.lower() == 'yes' for response in parsed_responses)
            result['overall_result'] = "PASS" if all_yes else "FAIL"
            
            return result
            
        except Exception as e:
            return {
                'filename': image_path.name,
                'class_name': self._extract_class_name(image_path.name),
                'error': str(e)
            }
        finally:
            # Aggressive cleanup of all large variables
            if image_base64 is not None:
                del image_base64
                image_base64 = None
            
            if vlm_response is not None:
                del vlm_response
                vlm_response = None
                
            if exact_prompt is not None:
                del exact_prompt
                exact_prompt = None
                
            if parsed_responses is not None:
                del parsed_responses
                parsed_responses = None
                
            if result is not None:
                # Clear large fields from result before returning
                if 'vlm_response' in result:
                    result['vlm_response'] = result['vlm_response'][:100] + "..." if len(result['vlm_response']) > 100 else result['vlm_response']
                if 'prompt' in result:
                    result['prompt'] = result['prompt'][:100] + "..." if len(result['prompt']) > 100 else result['prompt']
            
            # Force garbage collection after processing each image
            gc.collect()
    
    def process_directory(self, input_dir: str, output_dir: str, batch_size: int = 25):
        """
        Process all images in the input directory recursively, maintaining directory structure.
        
        Args:
            input_dir: Path to input directory containing images (can have subdirectories)
            output_dir: Path to output directory for JSON results (will mirror input structure)
            batch_size: Number of images to process before forcing memory cleanup
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        
        # Create output directory if it doesn't exist
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Find all image files recursively
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        image_files = []
        
        # Walk through all subdirectories recursively
        for image_file in input_path.rglob('*'):
            if image_file.is_file() and image_file.suffix.lower() in image_extensions:
                image_files.append(image_file)
        
        print(f"Found {len(image_files)} images to process")
        
        # Track initial memory usage
        initial_memory = None
        try:
            import psutil
            process = psutil.Process()
            initial_memory = process.memory_info().rss
            print(f"Initial memory usage: {initial_memory / 1024 / 1024:.1f} MB")
        except ImportError:
            pass
        
        # Process images in batches with aggressive memory management
        last_memory_check = 0
        for i, image_file in enumerate(tqdm(image_files, desc="Processing images")):
            try:
                result = self.process_image(image_file)
                
                # Calculate relative path from input directory
                relative_path = image_file.relative_to(input_path)
                
                # Create corresponding output path maintaining directory structure
                output_file = output_path / relative_path.with_suffix('.json')
                
                # Create output directory if it doesn't exist
                output_file.parent.mkdir(parents=True, exist_ok=True)
                
                # Save result as JSON
                with open(output_file, 'w') as f:
                    json.dump(result, f, indent=2)
                
                # Create visualization if enabled
                if self.visualize:
                    vis_output_file = output_file.parent / f"{image_file.stem}_visualization.jpg"
                    self._create_visualization(image_file, result, vis_output_file)
                    
            except Exception as e:
                print(f"Error processing {image_file.name}: {e}")
                # Save error result
                error_result = {
                    'filename': image_file.name,
                    'class_name': self._extract_class_name(image_file.name),
                    'error': str(e)
                }
                # Calculate relative path from input directory
                relative_path = image_file.relative_to(input_path)
                output_file = output_path / relative_path.with_suffix('.json')
                output_file.parent.mkdir(parents=True, exist_ok=True)
                with open(output_file, 'w') as f:
                    json.dump(error_result, f, indent=2)
            
            # Check memory usage every 10 images for early cleanup
            if (i + 1) % 10 == 0:
                try:
                    import psutil
                    process = psutil.Process()
                    current_memory = process.memory_info().rss
                    
                    # If memory has increased significantly since last check, force cleanup
                    if last_memory_check > 0:
                        memory_increase = current_memory - last_memory_check
                        if memory_increase > 200 * 1024 * 1024:  # 200MB increase
                            print(f"\nHigh memory increase detected ({memory_increase / 1024 / 1024:.1f} MB), forcing cleanup...")
                            for _ in range(3):
                                gc.collect()
                            self._clear_session_cache()
                    
                    last_memory_check = current_memory
                except ImportError:
                    pass
                except Exception:
                    pass
            
            # Aggressive memory management every batch_size images
            if (i + 1) % batch_size == 0:
                # Force multiple garbage collection cycles
                for _ in range(5):  # Increased from 3 to 5
                    gc.collect()
                
                # Print memory usage info for debugging
                try:
                    import psutil
                    process = psutil.Process()
                    memory_info = process.memory_info()
                    current_memory = memory_info.rss
                    print(f"\nMemory usage after {i + 1} images: {current_memory / 1024 / 1024:.1f} MB")
                    
                    # Calculate memory increase
                    if initial_memory:
                        memory_increase = current_memory - initial_memory
                        print(f"Memory increase since start: {memory_increase / 1024 / 1024:.1f} MB")
                    
                    # If memory usage is too high, force more aggressive cleanup
                    if current_memory > 2 * 1024 * 1024 * 1024:  # 2GB (reduced from 4GB)
                        print("High memory usage detected, forcing additional cleanup...")
                        gc.collect()
                        # Clear session cache
                        self._clear_session_cache()
                        
                        # If memory is still high after cleanup, force more aggressive measures
                        gc.collect()
                        if current_memory > 3 * 1024 * 1024 * 1024:  # 3GB (reduced from 5GB)
                            print("Critical memory usage, forcing session restart...")
                            self._clear_session_cache()
                            gc.collect()
                except ImportError:
                    pass  # psutil not available
                except Exception as e:
                    print(f"Error monitoring memory: {e}")


def main():
    """Main function to run the LLaVA filtering process."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Process images using LLaVA via Ollama")
    parser.add_argument("--input-dir", default="../sampled_images", 
                       help="Input directory containing images (default: ../sampled_images)")
    parser.add_argument("--output-dir", default="./output", 
                       help="Output directory for JSON results (default: ./output)")
    parser.add_argument("--ollama-url", default="http://localhost:11434",
                       help="Ollama server URL (default: http://localhost:11434)")
    parser.add_argument("--model", default="qwen2.5vl:7b",
                       help="VLM model name (default: qwen2.5vl:7b)")
    parser.add_argument("--visualize", action="store_true",
                       help="Generate visualization images with results overlaid")
    parser.add_argument("--batch-size", type=int, default=25,
                       help="Number of images to process before memory cleanup (default: 25)")
    
    args = parser.parse_args()
    
    # Initialize VLM filter
    try:
        filter = LLaVAFilter(args.ollama_url, args.model, args.visualize)
        print(f"Initialized VLM filter with model: {args.model}")
        if args.visualize:
            print("Visualization mode enabled - will generate annotated images")
        print(f"Batch size for memory cleanup: {args.batch_size} images")
    except Exception as e:
        print(f"Failed to initialize VLM filter: {e}")
        return
    
    # Process images
    print(f"Processing images from: {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    
    try:
        filter.process_directory(args.input_dir, args.output_dir, args.batch_size)
        print("Processing complete!")
    except KeyboardInterrupt:
        print("\nProcessing interrupted by user")
    except Exception as e:
        print(f"Error during processing: {e}")
    finally:
        # Final cleanup
        gc.collect()
        filter.close()


if __name__ == "__main__":
    main() 
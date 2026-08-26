import os
from pathlib import Path
from PIL import Image
from rembg import remove

def process_images(source_dir='.\\data\\Culicidae_orig', output_dir='.\\data\\Culicidae'):
    """
    Process all images in source_dir with background removal and save to output_dir
    maintaining the same directory structure.
    
    Args:
        source_dir: Source directory containing images (default: '.\\data\\Culicidae_orig')
        output_dir: Output directory for processed images (default: '.\\data\\Culicidae')
    """
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    # Check if source directory exists
    if not source_path.exists():
        print(f"Error: Source directory '{source_dir}' not found")
        return
    
    # Common image extensions
    img_extensions = {'.tiff', '.tif'}
    
    # Find all image files
    image_files = []
    for ext in img_extensions:
        image_files.extend(source_path.rglob(f'*{ext}'))
        image_files.extend(source_path.rglob(f'*{ext.upper()}'))
    
    print(f"Found {len(image_files)} images to process")
    
    # Process each image
    for idx, img_path in enumerate(image_files, 1):
        try:
            # Calculate relative path from source directory
            rel_path = img_path.relative_to(source_path)
            
            # Create corresponding output path
            out_path = output_path / rel_path
            
            # Create output directory if it doesn't exist
            out_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Load image
            img = Image.open(img_path)
            
            # Remove background
            output_img = remove(img)
            
            
            # Change extension to .png if it isn't already
            if out_path.suffix.lower() != '.png':
                out_path = out_path.with_suffix('.png')
            
            # Save processed image
            output_img.save(out_path)
            
            print(f"[{idx}/{len(image_files)}] Processed: {rel_path}")
            
        except Exception as e:
            print(f"Error processing {img_path}: {str(e)}")
            continue
    
    print(f"\nProcessing complete! Images saved to '{output_dir}'")

if __name__ == "__main__":
    process_images()
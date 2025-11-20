from ultralytics import YOLO
import os
import pandas as pd
from tqdm import tqdm
import argparse

# --- HARDCODED CONFIGURATION FOR FINAL ROUND ---
# We are running on the machine where 'Sauravc' exists.
MODEL_PATH = '/home/Sauravc/workspace/SubmittedZIP/v1/Dock/UF/best.pt'
INPUT_DIR_PATH = '/home/Sauravc/workspace/SubmittedZIP/v1/Dock/OF/shortlisting-dataset-tiff'
OUTPUT_DIR_PATH = '/home/Sauravc/workspace/SubmittedZIP/v1/Dock/Output/'
# -----------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 Inference Script")
    # Defaults set to the hardcoded paths
    parser.add_argument("--model", type=str, default=MODEL_PATH, help="Path to the trained model file.")
    parser.add_argument("--input_dir", type=str, default=INPUT_DIR_PATH, help="Directory containing input images.")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR_PATH, help="Directory to save inference results.")
    parser.add_argument("--imgsz", type=int, default=1280, help="Image size for inference.")
    return parser.parse_args()

def main():
    args = parse_args()
    
    print(f"--- RUNNING INFERENCE ---")
    print(f"Model: {args.model}")
    print(f"Input: {args.input_dir}")
    print(f"Output: {args.output_dir}")

    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    try:
        model = YOLO(args.model)
        print(f"Successfully loaded model.")
    except Exception as e:
        print(f"Error loading model from {args.model}: {e}")
        print("CRITICAL: Ensure the volume is mounted correctly in Docker!")
        exit(1)

    # Get list of images
    try:
        image_files = [f for f in os.listdir(args.input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))]
        if not image_files:
            print(f"No images found in {args.input_dir}")
        else:
            print(f"Found {len(image_files)} images to process...")
    except FileNotFoundError:
        print(f"Error: Image source directory not found at {args.input_dir}")
        exit(1)

    # List to store all detection rows
    csv_results = []

    # Run inference
    if image_files:
        for image_name in tqdm(image_files, desc="Processing"):
            image_path = os.path.join(args.input_dir, image_name)
            
            try:
                # Run prediction
                results = model.predict(image_path, imgsz=args.imgsz, verbose=False)
                result = results[0] # Get result for single image
                
                # Get original image dimensions
                img_h, img_w = result.orig_shape
                
                # Process detections
                for box in result.boxes:
                    # Extract Class Name
                    class_id = int(box.cls[0])
                    class_name = result.names[class_id]
                    
                    # Extract Coordinates (xyxy format)
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    
                    # Convert to specific format: top-left x, top-left y, width, height
                    bbox_x = int(x1)
                    bbox_y = int(y1)
                    bbox_width = int(x2 - x1)
                    bbox_height = int(y2 - y1)
                    
                    # Add row to results
                    csv_results.append({
                        'label_name': class_name,
                        'bbox_x': bbox_x,
                        'bbox_y': bbox_y,
                        'bbox_width': bbox_width,
                        'bbox_height': bbox_height,
                        'image_name': image_name,
                        'image_width': img_w,
                        'image_height': img_h
                    })

            except Exception as e:
                print(f"Error processing {image_name}: {e}")

    # Create DataFrame and Save to CSV
    if csv_results:
        df = pd.DataFrame(csv_results)
        
        # Ensure columns are in the exact order as training data
        cols = ['label_name', 'bbox_x', 'bbox_y', 'bbox_width', 'bbox_height', 'image_name', 'image_width', 'image_height']
        df = df[cols]
        
        output_path = os.path.join(args.output_dir, 'output.csv')
        df.to_csv(output_path, index=False)
        print(f"\nSuccess! Results saved to: {output_path}")
        print(f"Total detections: {len(df)}")
    else:
        print("\nNo objects detected (or no images found). Empty CSV created.")
        df = pd.DataFrame(columns=['label_name', 'bbox_x', 'bbox_y', 'bbox_width', 'bbox_height', 'image_name', 'image_width', 'image_height'])
        output_path = os.path.join(args.output_dir, 'output.csv')
        df.to_csv(output_path, index=False)

if __name__ == "__main__":
    main()

import torch
import torch.nn as nn
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
import cv2
import numpy as np
import os
import glob
from PIL import Image
import argparse

def load_model(model_path="dld_model.pth"):
    """
    Load the trained ResNet-18 model for DLD classification
    """
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    
    if torch.cuda.is_available():
        model.load_state_dict(torch.load(model_path))
        model = model.cuda()
    elif torch.backends.mps.is_available():
        model.load_state_dict(torch.load(model_path, map_location=torch.device('mps')))
        model = model.to('mps')
    else:
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    
    model.eval()
    return model

def get_image_paths(spec_dir, class_name="DLD", num_samples=5):
    """
    Get sample image paths from spectrogram directory
    """
    class_dir = os.path.join(spec_dir, class_name)
    if not os.path.exists(class_dir):
        raise FileNotFoundError(f"Directory not found: {class_dir}")
    
    image_files = glob.glob(os.path.join(class_dir, "*.png"))
    if not image_files:
        raise FileNotFoundError(f"No PNG files found in {class_dir}")
    
    # Return all or limited number of samples
    return image_files[:num_samples] if num_samples > 0 else image_files

def generate_heatmap(model, image_path, output_dir="heatmaps", class_idx=1):
    """
    Generate Grad-CAM heatmap for a single image
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Define transform (same as training)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Load and preprocess image
    img = Image.open(image_path).convert('RGB')
    input_tensor = transform(img).unsqueeze(0)
    
    # Move tensor to appropriate device
    if torch.cuda.is_available():
        input_tensor = input_tensor.cuda()
    elif torch.backends.mps.is_available():
        input_tensor = input_tensor.to('mps')
    
    # Prepare image for visualization
    rgb_img = cv2.imread(image_path, 1)[:, :, ::-1]  # BGR to RGB
    rgb_img = cv2.resize(rgb_img, (224, 224))
    rgb_img = np.float32(rgb_img) / 255
    
    # Initialize Grad-CAM
    target_layers = [model.layer4[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)
    
    # Generate heatmap
    targets = [ClassifierOutputTarget(class_idx)]
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]
    visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
    
    # Save heatmap
    base_name = os.path.basename(image_path).replace('.png', '')
    save_path = os.path.join(output_dir, f"{base_name}_heatmap.png")
    cv2.imwrite(save_path, cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))
    
    return save_path, grayscale_cam

def main():
    parser = argparse.ArgumentParser(description='Generate Grad-CAM heatmaps for DLD spectrogram analysis')
    parser.add_argument('--model', type=str, default="dld_model.pth", help='Path to trained model')
    parser.add_argument('--spec_dir', type=str, default="Mel Spectrogram", help='Spectrogram directory')
    parser.add_argument('--class_name', type=str, default="DLD", choices=['DLD', 'TD'], help='Class to analyze')
    parser.add_argument('--num_samples', type=int, default=5, help='Number of samples to process')
    parser.add_argument('--output_dir', type=str, default="heatmaps", help='Output directory for heatmaps')
    
    args = parser.parse_args()
    
    print("🔍 DLD Audio Analysis - Grad-CAM Visualization")
    print("=" * 50)
    
    try:
        # Load model
        print(f"📦 Loading model from {args.model}...")
        model = load_model(args.model)
        print("✅ Model loaded successfully")
        
        # Get sample images
        spec_dir = os.path.expanduser(f"~/Desktop/DLD audio sample/{args.spec_dir}")
        print(f"📁 Searching for {args.class_name} samples in {spec_dir}...")
        image_paths = get_image_paths(spec_dir, args.class_name, args.num_samples)
        print(f"📸 Found {len(image_paths)} images to analyze")
        
        # Generate heatmaps
        print(f"🎨 Generating heatmaps (class index: {1 if args.class_name == 'DLD' else 0})...")
        heatmap_paths = []
        
        for i, img_path in enumerate(image_paths, 1):
            print(f"  Processing {i}/{len(image_paths)}: {os.path.basename(img_path)}")
            heatmap_path, _ = generate_heatmap(model, img_path, args.output_dir, 
                                              class_idx=1 if args.class_name == 'DLD' else 0)
            heatmap_paths.append(heatmap_path)
        
        print("\n" + "=" * 50)
        print(f"✅ Successfully generated {len(heatmap_paths)} heatmaps")
        print(f"📁 Output directory: {os.path.abspath(args.output_dir)}")
        print("\n📋 Generated files:")
        for hp in heatmap_paths:
            print(f"  • {os.path.basename(hp)}")
        
        print("\n💡 Clinical Interpretation Tips:")
        print("  - Red regions indicate acoustic features influencing diagnosis")
        print("  - Vertical gaps may indicate dysfluency or word-finding difficulties")
        print("  - High-frequency blurring may suggest consonant distortions")
        print("  - Share heatmaps with SLPs for clinical validation")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())

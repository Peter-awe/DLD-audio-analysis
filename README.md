# DLD Audio Analysis: Automatic Diagnosis of Developmental Language Disorder

## Overview
This project implements an end-to-end deep learning pipeline for automatically diagnosing Developmental Language Disorder (DLD) in children using audio analysis. The core innovation is converting audio signals into visual representations (Mel-spectrograms) and leveraging pre-trained computer vision models (ResNet) with explainable AI (Grad-CAM) to provide clinically interpretable insights.

## Key Features
- **Audio Processing Pipeline**: Segment raw audio into 5-second clips for data augmentation
- **Visual Representation**: Convert audio clips to Mel-spectrograms (acoustic images)
- **Transfer Learning**: Utilize pre-trained ResNet-18 for texture-based classification
- **Explainable AI**: Generate Grad-CAM heatmaps highlighting discriminative acoustic regions
- **Clinical Interpretation**: Bridge AI predictions with speech-language pathology insights

## Project Structure
```
DLD-audio-sample/
├── split_audio.py          # Audio segmentation into 5-second clips
├── gen_spectrogram.py      # Convert audio clips to Mel-spectrograms
├── organize_data.py        # Organize spectrograms into DLD/TD classes
├── train_model.py          # Train ResNet model for binary classification
├── visualize_dld.py        # Generate Grad-CAM heatmaps for interpretability
├── README.md               # This file
├── requirements.txt        # Python dependencies
├── .gitignore             # Git ignore file
├── DLD audio sample origin/  # Original audio files (300+ WAV files)
├── DLD audio sample cut/     # Segmented audio clips (5-second each)
└── Mel Spectrogram/         # Generated spectrogram images
```

## Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Peter-awe/DLD-audio-analysis.git
cd DLD-audio-analysis
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Prepare Your Audio Data
Place your audio files in `DLD audio sample origin/` folder:
- DLD samples: Files containing "DLD" in filename (case-insensitive)
- TD (Typically Developing) samples: Other files

## Usage Pipeline

### Step 1: Audio Segmentation
Segment long audio files into 5-second clips:
```bash
python split_audio.py
```
**Output**: `DLD audio sample cut/` folder with segmented WAV files.

### Step 2: Generate Mel-Spectrograms
Convert audio clips to visual representations:
```bash
python gen_spectrogram.py
```
**Output**: `Mel Spectrogram/` folder with PNG images (224×224 pixels).

### Step 3: Organize Data for Training
Categorize spectrograms into DLD/TD classes:
```bash
python organize_data.py
```
**Output**: `Mel Spectrogram/DLD/` and `Mel Spectrogram/TD/` folders.

### Step 4: Train the Model
Train ResNet-18 model using transfer learning:
```bash
python train_model.py
```
**Output**: 
- `dld_model.pth`: Trained PyTorch model
- Training accuracy printed in console

### Step 5: Generate Interpretable Heatmaps
Visualize model attention with Grad-CAM:
```bash
python visualize_dld.py
```
**Output**: Heatmap images highlighting discriminative acoustic regions.

## Technical Details

### Audio Processing
- **Sampling Rate**: 16 kHz (optimized for speech)
- **Segment Duration**: 5 seconds (balanced between context and granularity)
- **Format**: WAV files for lossless processing

### Spectrogram Generation
- **Mel Bands**: 128 frequency bins
- **Frequency Range**: 0-8 kHz (captures speech-relevant frequencies)
- **Dynamic Range**: Power-to-dB conversion for perceptual relevance
- **Image Format**: 224×224 PNG, no axes/borders (pure acoustic texture)

### Model Architecture
- **Backbone**: ResNet-18 pre-trained on ImageNet
- **Modification**: Final fully-connected layer adapted for binary classification
- **Training**: Transfer learning with fine-tuning
- **Hyperparameters**:
  - Batch size: 32
  - Learning rate: 0.001 (Adam optimizer)
  - Epochs: 10 (adjust based on dataset size)
  - Loss function: Cross-entropy

### Explainable AI
- **Method**: Gradient-weighted Class Activation Mapping (Grad-CAM)
- **Target Layer**: Last convolutional layer of ResNet
- **Visualization**: Heatmap overlay on original spectrogram
- **Clinical Correlation**: Red regions indicate acoustic features influencing diagnosis

## Clinical Interpretation Guide

### Common Grad-CAM Patterns in DLD

| Pattern | Visual Location | Clinical Correlation |
|---------|----------------|----------------------|
| Vertical Gaps | Time-axis silence | Dysfluency, word-finding difficulties |
| High-Frequency Blurring | Upper spectrogram | Consonant distortions, phonological errors |
| Flat Texture | Uniform energy distribution | Monotone speech, prosody issues |
| Irregular Patches | Scattered hotspots | Inconsistent articulation |

### Validation Protocol
1. **Expert Review**: Share heatmaps with speech-language pathologists (SLPs)
2. **Pattern Consistency**: Compare across multiple DLD cases
3. **Control Comparison**: Contrast with TD heatmaps for specificity

## Expected Performance
- **Baseline Accuracy**: 60-75% with 300 original samples
- **Data Augmentation**: 10× increase via segmentation (300 → 3000+ samples)
- **Improvement Pathways**:
  - Increase dataset size
  - Architectural modifications (attention mechanisms)
  - Multi-modal integration (transcript + audio)

## Research Applications

### Academic Contributions
1. **Methodological**: Audio-to-visual transformation for speech disorders
2. **Clinical**: Objective, quantifiable DLD biomarkers
3. **Technical**: Small-sample efficient deep learning in medicine

### Publication-Ready Outputs
1. Model performance metrics (accuracy, precision, recall)
2. Grad-CAM visualizations with clinical annotations
3. Statistical analysis of acoustic feature importance

## Troubleshooting

### Common Issues
1. **File Not Found Errors**: Ensure audio files are in `DLD audio sample origin/`
2. **Memory Issues**: Reduce batch size in `train_model.py`
3. **Low Accuracy**: Verify filename conventions contain "DLD" for patient samples
4. **Installation Failures**: Use Python 3.8+ and latest pip

### Performance Optimization
- **M1/M2 Mac Users**: Enable GPU acceleration with `mps` backend
- **Large Datasets**: Implement data loading with multiple workers
- **Storage**: Clean intermediate files (`cut/`, `Mel Spectrogram/`) after model training

## Citation & Acknowledgments
If using this code for research, please cite:
```
@software{dld_audio_analysis,
  title = {DLD Audio Analysis: Automatic Diagnosis of Developmental Language Disorder},
  author = {Peter-awe},
  year = {2025},
  url = {https://github.com/Peter-awe/DLD-audio-analysis}
}
```

## License
MIT License - see LICENSE file for details.

## Contact
- GitHub: [Peter-awe](https://github.com/Peter-awe)
- Project Issues: [GitHub Issues](https://github.com/Peter-awe/DLD-audio-analysis/issues)

---

**Note**: This tool is for research purposes only. Clinical diagnosis should always involve qualified professionals.

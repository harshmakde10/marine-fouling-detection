# Marine Fouling Detection - Model Architecture Preview

## 🎯 Model Overview

Your marine fouling detection system is designed as a **multi-task CNN** that simultaneously:

1. **Species Classification**: Identifies the type of fouling organism (7 classes)
2. **Density Estimation**: Estimates the percentage coverage of fouling (0-100%)

## 🏗️ Architecture Details

### Core Components

```
FoulingClassifier
├── Backbone: EfficientNet-B3 (Pre-trained on ImageNet)
├── Classification Head: Species identification → 7 classes
└── Density Head: Coverage estimation → 0-1 (percentage)
```

### Model Specifications

- **Input**: RGB images (224x224 pixels)
- **Backbone**: EfficientNet-B3 (~12M parameters)
- **Output 1**: Species probabilities for 7 categories
- **Output 2**: Fouling density percentage (0-100%)

### Species Categories

| ID | Species Category | Color Code |
|----|-----------------|------------|
| 0  | Green Algae     | Green      |
| 1  | Brown Algae     | Brown      |
| 2  | Red Algae       | Red        |
| 3  | Barnacles       | White      |
| 4  | Mussels         | Dark Blue  |
| 5  | Hydroids        | Yellow     |
| 6  | Mixed Fouling   | Gray       |

### Density Severity Levels

| Level      | Coverage % | Maintenance Action |
|------------|------------|-------------------|
| Very Low   | 0-10%      | Monitor only      |
| Low        | 10-25%     | Regular checks    |
| Medium     | 25-50%     | Plan maintenance  |
| High       | 50-75%     | Maintenance soon  |
| Very High  | 75-100%    | Immediate action  |

## 🔄 Training Configuration

### Key Settings (from config/training_config.yaml)

- **Architecture**: EfficientNet-B3
- **Batch Size**: 32
- **Learning Rate**: 0.001 (Adam optimizer)
- **Epochs**: 100 (with early stopping)
- **Image Size**: 224x224
- **Loss Function**: Combined CrossEntropy + MSE

### Data Augmentation

- Horizontal/Vertical flips
- Rotation (±15°)
- Brightness/Contrast adjustments
- Underwater-specific augmentations:
  - Color shift simulation
  - Bubble noise
  - Turbidity effects

## 🚀 Inference Pipeline

### Step-by-Step Process

1. **Image Loading**: Load and convert to RGB
2. **Preprocessing**: 
   - Resize to 224x224
   - Normalize with ImageNet stats
   - Convert to tensor format
3. **Model Prediction**:
   - Forward pass through backbone
   - Classification head → species probabilities
   - Density head → coverage percentage
4. **Post-processing**:
   - Apply confidence thresholds
   - Determine severity levels
   - Generate visualizations

### Example Output

```python
{
    'species': {
        'class_id': 3,
        'class_name': 'Barnacles',
        'confidence': 0.87,
        'high_confidence': True
    },
    'density': {
        'percentage': 45.2,
        'severity_level': 'medium'
    },
    'all_probabilities': {
        'Barnacles': 0.87,
        'Mixed Fouling': 0.08,
        'Mussels': 0.03,
        # ... other species
    }
}
```

## 🛠️ Usage Commands

Once implemented, you'll be able to use these commands:

### Training
```bash
python scripts/train_model.py --config config/training_config.yaml
```

### Single Image Inference
```bash
python scripts/predict.py --image data/test_image.jpg --model models/trained/best_model.pth
```

### Batch Processing
```bash
python scripts/batch_predict.py --input_dir data/raw --output_dir results/
```

### Model Preview (Demo)
```bash
# Install dependencies first
pip install -r requirements.txt

# Run model architecture preview
python scripts/model_preview.py

# Run inference demo
python scripts/inference_preview.py
```

## 📊 Expected Performance

The system is designed to achieve:

- **Classification Accuracy**: >85% on marine fouling species
- **Density Estimation**: RMSE <10% for coverage assessment
- **Processing Speed**: ~50 images/second on GPU
- **Model Size**: ~50MB (for deployment)

## 🎨 Visualization Features

The system includes visualization capabilities:

- **Color-coded borders** based on severity levels
- **Confidence scores** overlay on predictions
- **Side-by-side comparisons** (original vs. annotated)
- **Probability bar charts** for all species
- **Export options** for reports and documentation

## 🔧 Current Status

✅ **Implemented**:
- Model architecture (FoulingClassifier)
- Configuration management
- Model factory and utilities
- Preview scripts

⏳ **Next Steps**:
1. Install dependencies: `pip install -r requirements.txt`
2. Add training data to `data/raw/`
3. Implement data loading pipeline
4. Run training process
5. Test inference on real images

## 🚀 Ready to Start

Your model architecture is ready! To see it in action:

1. **Install dependencies**: `pip install -r requirements.txt`
2. **Run preview**: `python scripts/model_preview.py`
3. **Test inference**: `python scripts/inference_preview.py`

The preview will show you the model architecture, parameter counts, and demonstrate the inference pipeline with dummy data.

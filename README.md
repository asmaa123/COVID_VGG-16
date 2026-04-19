# COVID-19 Detection System

A deep learning medical imaging system for automatic classification of chest X-ray images into COVID-19, Viral Pneumonia, and Normal categories using VGG16 transfer learning with Streamlit deployment.

## What It Does

- **Medical Image Classification**: Automatically detects COVID-19, Viral Pneumonia, and Normal conditions from chest X-rays
- **Deep Learning**: VGG16 transfer learning with fine-tuning for high accuracy
- **Interactive Interface**: Streamlit web application for real-time predictions
- **Medical AI**: Healthcare-focused computer vision solution

## Quick Start

```bash
# Install dependencies
pip install tensorflow streamlit opencv-python numpy matplotlib

# Run the web application
streamlit run covid.py
```

## Project Structure

```
COVID_VGG-16/
    covid.py                    # Main Streamlit application
    covid_vgg16.ipynb          # Model training and evaluation notebook
    streamlit_covid.ipynb      # Streamlit integration notebook
    requirements.txt           # Python dependencies
```

## Model Architecture

### Deep Learning Pipeline
- **Base Model**: VGG16 pre-trained on ImageNet
- **Transfer Learning**: Fine-tuned for medical imaging
- **Input**: Chest X-ray images (224x224 pixels)
- **Output**: 3-class classification (COVID-19, Viral Pneumonia, Normal)
- **Framework**: TensorFlow/Keras

### Training Process
1. **Data Loading**: Chest X-ray dataset preprocessing
2. **Transfer Learning**: VGG16 feature extraction
3. **Fine-Tuning**: Custom classification layers
4. **Training**: Optimized for medical image classification
5. **Evaluation**: Performance metrics and validation

## Technical Specifications

### Dependencies
```
tensorflow>=2.0
streamlit>=1.0
opencv-python
numpy
matplotlib
pillow
```

### Model Details
- **Architecture**: VGG16 with transfer learning
- **Input Size**: 224x224 RGB images
- **Classes**: COVID-19, Viral Pneumonia, Normal
- **Framework**: TensorFlow/Keras
- **Deployment**: Streamlit web interface

## How to Use

1. **Launch Application**: Run `streamlit run covid.py`
2. **Upload Image**: Select chest X-ray image file
3. **Get Prediction**: View classification results with confidence scores
4. **Medical Context**: See predicted condition and probability

## Medical Applications

### Use Cases
- **Screening Tool**: Initial COVID-19 detection assistance
- **Healthcare Support**: Medical professional decision aid
- **Research Platform**: Medical imaging analysis
- **Educational**: Deep learning in medical imaging

### Important Notes
- **Medical Disclaimer**: For research and educational purposes only
- **Professional Use**: Not a substitute for medical diagnosis
- **Validation**: Requires clinical validation for medical use
- **Consultation**: Always consult healthcare professionals

## Performance Metrics

### Model Evaluation
- **Accuracy**: Classification accuracy on test set
- **Precision**: Precision per class
- **Recall**: Recall per class
- **F1-Score**: F1-score per class
- **Confusion Matrix**: Detailed classification results

### Validation Approach
- **Cross-validation**: K-fold validation
- **Test Set**: Holdout validation
- **Metrics**: Comprehensive performance evaluation
- **Comparison**: Baseline model comparisons

## Data Information

### Dataset Characteristics
- **Image Type**: Chest X-ray radiographs
- **Classes**: COVID-19, Viral Pneumonia, Normal
- **Source**: Medical imaging datasets
- **Preprocessing**: Standardization and augmentation
- **Quality**: Medical-grade imaging data

### Data Preprocessing
1. **Resizing**: Standard image dimensions
2. **Normalization**: Pixel value normalization
3. **Augmentation**: Training data augmentation
4. **Splitting**: Train/validation/test split

## Web Application Features

### Streamlit Interface
- **File Upload**: Drag-and-drop image upload
- **Real-time Prediction**: Instant classification results
- **Confidence Scores**: Probability distribution
- **Visualization**: Image display with predictions
- **User-friendly**: Clean medical interface

### Interactive Elements
- **Image Preview**: Uploaded image display
- **Prediction Results**: Class probabilities
- **Medical Context**: Condition information
- **Professional Design**: Healthcare-focused UI

## Future Enhancements

- **Multi-class Expansion**: More lung conditions
- **3D Imaging**: CT scan support
- **Mobile Deployment**: Mobile app development
- **API Integration**: REST API for healthcare systems
- **Clinical Validation**: Medical validation studies

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is licensed under the MIT License.

## Medical Disclaimer

**IMPORTANT**: This system is for educational and research purposes only. It is not a medical device and should not be used for medical diagnosis. Always consult qualified healthcare professionals for medical decisions.

---

**Built with passion for AI in healthcare**

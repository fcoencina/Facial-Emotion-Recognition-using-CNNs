# Facial Emotion Recognition using CNNs

## Project Overview

This project implements Convolutional Neural Networks (CNNs) for facial emotion recognition, classifying images into seven emotional categories: anger, disgust, fear, happy, neutral, sadness, and surprise. The work was developed as part of a Machine Learning course competition on Kaggle.

## Dataset

- **Training images**: 1,300 facial images (48x48 pixels)
- **Test images**: 325 images for competition evaluation
- **Classes**: 7 emotions with balanced distribution (~185 images per class)
- **Format**: Mixed JPG and WEBP images

[Ver dataset completo](https://drive.google.com/drive/folders/1VHJQH3R8pOliOuoMjz9WRdkGp1zReTFf?usp=sharing)

## Project Structure

```
├── main.ipynb          # Single model implementation
├── ensemble.ipynb     # Ensemble of 3 models
├── t-2-ml-2025/
│   ├── train/                        # Training images
│   ├── test/                         # Test images
│   ├── train.csv                     # Training labels
│   └── test.csv                      # Test image IDs
└── README.md
```

## Notebooks Description

### 1. main_notebook.ipynb - Single Model Approach

**Content:**
- Theoretical research on emotion recognition
- Data exploration and visualization
- CNN architecture design and optimization
- Systematic hyperparameter experimentation
- Comparison with Random Forest baseline
- Performance evaluation with confusion matrices

**Key Results:**
- Best single model accuracy: 0.5586 (Kaggle public score)
- CNN outperformed Random Forest by 0.10 accuracy points
- Architecture: 4 convolutional layers (32-32-64-64 filters) + dense layer (256 neurons)

### 2. ensemble_experiment.ipynb - Ensemble Approach

**Content:**
- Implementation of ensemble methodology using 3 models
- Different train/validation splits for model diversity
- Prediction averaging for improved generalization
- Advanced performance analysis

**Key Results:**
- Ensemble validation accuracy: 0.92
- Kaggle private score: 0.6438 (significant improvement over single model)
- Demonstrates superior generalization capability

## Methodology

### CNN Architecture
- **Input**: 48x48x3 RGB images
- **Convolutional blocks**: Progressive filter increase (32→64)
- **Regularization**: Dropout (0.4) and BatchNormalization
- **Optimizer**: Adam (learning rate: 0.001)
- **Training**: 40 epochs with early stopping

### Data Preprocessing
- Image resizing to 48x48 pixels
- Pixel normalization (0-1 range)
- Stratified train/validation split (80/20)
- Conservative data augmentation (horizontal flip + brightness adjustment)

### Ensemble Strategy
- Three identical CNN architectures
- Different random seeds for train/validation splits
- Prediction averaging for final classification
- Improved robustness and generalization

## Key Findings

1. **Architecture Simplicity**: Clean architectures without BatchNormalization performed better on small datasets
2. **Data Augmentation**: Conservative augmentation was crucial; aggressive transformations degraded performance
3. **Ensemble Benefits**: Model averaging significantly improved generalization (0.56 → 0.64 private score)
4. **Overfitting Management**: Proper regularization essential for small datasets

## Performance Metrics

| Model | Validation Accuracy | Kaggle Public | Kaggle Private |
|-------|-------------------|---------------|----------------|
| Single CNN | 0.62 | 0.5586 | 0.5821 |
| Ensemble CNN | 0.92 | 0.53 | **0.6438** |
| Random Forest | 0.5269 | - | - |

## Technologies Used

- **Deep Learning**: TensorFlow/Keras
- **Data Processing**: NumPy, Pandas, PIL
- **Visualization**: Matplotlib, Seaborn
- **Classical ML**: Scikit-learn
- **Environment**: Kaggle Notebooks (GPU T4), Google Colab (T4 GPU)

## Installation and Usage

1. Clone the repository
2. Install required dependencies: `tensorflow`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`
3. Upload datasets to appropriate directories
4. Run notebooks in order: single model first, then ensemble

## Competition Results

- **Final Position**: 12th place
- **Best Private Score**: 0.6438
- **Key Achievement**: Successful implementation of ensemble methodology showing substantial improvement over baseline approaches

## Learning Outcomes

This project provided hands-on experience with:
- CNN architecture design and optimization
- Systematic experimentation methodology
- Ensemble learning techniques
- Performance evaluation and model comparison
- Real-world competition dynamics and validation strategies

## Author

Developed as part of Machine Learning course requirements, demonstrating practical application of deep learning techniques for computer vision tasks.

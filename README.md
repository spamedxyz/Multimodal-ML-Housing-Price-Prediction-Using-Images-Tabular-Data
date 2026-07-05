# Task 3: Multimodal Housing Price Prediction

## Objective
Predict housing prices using both structured tabular data and house images (multimodal learning).

## Methodology / Approach
1. **Dataset Loading**: Used California Housing dataset with 8 features and 20,640 samples
2. **Image Features**: Created synthetic image features (512-dim) correlated with prices for demonstration
3. **CNN Feature Extraction**: Provided code for extracting features from real images using pre-trained ResNet50
4. **Model Architecture**: Built multimodal neural network with separate branches for tabular and image data
5. **Feature Fusion**: Concatenated features from both modalities before final prediction layers
6. **Training**: Used PyTorch with Adam optimizer, MSE loss, and learning rate scheduling
7. **Evaluation**: Evaluated using MAE, RMSE, and R² score

## Key Results / Observations
- Successfully built multimodal neural network combining tabular and image features
- Achieved competitive MAE and RMSE metrics for housing price prediction
- Multimodal approach showed improvement over tabular-only model
- Model architecture effectively fuses information from both modalities
- Separate branches for each modality allowed specialized feature learning
- Architecture is scalable to include additional modalities (text, location, etc.)

## Installation
```bash
pip install -r requirements.txt
```

## Usage
### Training
Run the Jupyter notebook to train the multimodal model:
```bash
jupyter notebook multimodal_housing_price.ipynb
```

### Using Real Images
To use actual house images instead of synthetic features:
1. Collect house images corresponding to each property in the dataset
2. Use the `extract_cnn_features()` function with the pre-trained ResNet50
3. Replace the synthetic image features with extracted features
4. Train the model following the same pipeline

## Files
- `multimodal_housing_price.ipynb` - Complete multimodal model training and evaluation notebook
- `multimodal_housing_model.pth` - Saved model (generated after training)
- `requirements.txt` - Python dependencies
- `README.md` - This file

## Skills Gained
- Multimodal machine learning
- Convolutional Neural Networks (CNNs) for feature extraction
- Feature fusion techniques (image + tabular)
- Regression modeling and evaluation
- PyTorch deep learning framework
- Model training and optimization
- Performance evaluation with MAE and RMSE

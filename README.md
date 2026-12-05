# Multi-Class Animal Image Classification

## Summary
A convolutional neural network that classifies images into four categories: bears, crows, elephants and rats. The pipeline covers preprocessing, data augmentation, class weighting and evaluation, reaching **89.57% test accuracy** and a **0.989 macro AUC** on 326 test images.

## Architecture
```
Input (224 x 224 x 3)
 -> Conv2D(32, 3x3, ReLU)
 -> Conv2D(32, 3x3, ReLU) -> MaxPooling(2x2)
 -> Conv2D(64, 3x3, ReLU) -> MaxPooling(2x2)
 -> Conv2D(128, 3x3, ReLU) -> MaxPooling(2x2)
 -> Flatten
 -> Dense(256, ReLU) -> Dropout(0.5)
 -> Dense(4, Softmax)
```

## Dataset
- Training: 1,238 images (bears 395, elephants 367, rats 245, crows 231)
- Test: 326 images
- Not included in this repository

## Preprocessing
- Resize to 224 x 224, pixel rescaling to [0, 1]
- Augmentation: rotation, width/height shift, shear, zoom, horizontal flip
- Balanced class weights

## Training
Adam optimizer, categorical cross-entropy, 20 epochs, batch size 32.

## Results
| Accuracy | Macro F1 | Macro AUC |
|---|---|---|
| 89.57% | 0.898 | 0.989 |

## Limitations
- No separate validation set
- Lowest recall on rats (0.784)

## Usage
Open the notebook in Google Colab, set `train_dir` and `test_dir`, and run all cells.

## Stack
Python, TensorFlow/Keras, scikit-learn, Matplotlib, Seaborn
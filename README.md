# Facial Emotion Recognition Using Convolutional Neural Networks

An educational deep learning experiment for classifying facial expression images into seven labeled categories. This repository archives the original trained CNN, reported evaluation results, and visualizations generated from the saved metrics. It does not establish a person's actual emotions or psychological state.

## Model architecture

The saved Keras model (version 3.15.1) takes a 48 × 48 single-channel image and returns seven softmax scores. Its sequential architecture contains three convolutional blocks (32, 64, and 128 filters), batch normalization, max pooling, and dropout, followed by a 128-unit dense layer, dropout, and a seven-unit output layer. The saved compile configuration uses Adam and categorical cross-entropy.

## Original recorded results

| Metric | Value |
| --- | ---: |
| Test accuracy | 54.28% |
| Test loss | 1.2245 |
| Macro F1 | 0.4397 |
| Weighted F1 | 0.5225 |
| Test observations (reported support) | 7,178 |
| Recorded training epochs | 30 |

![Training and validation accuracy and loss](results/training-curves.png)

![F1 by expression label](results/class-f1.png)

Performance varies considerably by class: happy has the highest reported F1 (0.790), while disgust has the lowest (0.052). This suggests that overall accuracy alone does not adequately describe model performance.

## Repository contents

- `models/facial-emotion-cnn.keras`: original trained Keras model.
- `models/architecture.json`: architecture and compile configuration extracted from the saved model.
- `results/`: original training history, evaluation summary and classification report; plots generated from these CSV files.
- `scripts/plot-results.py`: reproducible plotting script.
- `requirements.txt`: dependency for regenerating plots.

## Reproduce the plots

```bash
pip install -r requirements.txt
python scripts/plot-results.py
```

The model artifact can be inspected in a compatible Keras 3 environment. The original training notebook, dataset source and license, preprocessing steps, data split construction, and output class index mapping were not included in the supplied archive. Consequently, this repository does not yet provide a reproducible training pipeline or validated end-to-end image inference.

## Limitations and future work

Reported test metrics are preserved as supplied, not independently reproduced. Accuracy is modest and class imbalance is substantial. Further work should document the dataset and training process, validate preprocessing and class mapping, examine class-balanced metrics, and evaluate robustness across datasets. This is a research demonstration, not a reliable tool for assessing people's emotions in real-world decisions.

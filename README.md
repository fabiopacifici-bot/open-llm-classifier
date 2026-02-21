# AI Pricing Classifier

This project is designed to classify AI plan pricing tiers for different language model (LLM) providers. The classifier is built using Keras and trained to distinguish between basic, standard, and enterprise pricing levels based on input features.

## Features
- **Input Features:**
  - `num_parameters`: Number of parameters (in billions) of the language model.
  - `dataset_size`: Size of the training dataset (in terabytes).
  - `cloud_gpus`: Number of GPUs used for model hosting.
- **Output Labels:**
  - `0`: Basic Pricing
  - `1`: Standard Pricing
  - `2`: Enterprise Pricing

## How It Works
1. **Model Architecture:** A simple feedforward neural network built with Keras, consisting of:
   - Two hidden layers with ReLU activation.
   - A softmax output layer for classification with 3 classes.
2. **Training:** The model is trained on a synthetic dataset with labeled examples.
3. **Usage:** The trained model can predict pricing tiers for new AI plan configurations.

## Getting Started

### Prerequisites
- Python 3.7+
- TensorFlow installed (`pip install tensorflow`)

### Installation
```bash
# Clone the repository
git clone https://github.com/fabiopacifici-bot/open-llm-classifier.git
cd open-llm-classifier

# Install dependencies
pip install -r requirements.txt
```

### Running the Model
```bash
python model.py
```

## Generating and Using Datasets
The repository includes a `datasets/` folder for training and testing data.
To create your own dataset:
- Add new `.csv` files to the `datasets/` folder.
- Ensure features and labels align with the model’s input expectations (`features: [num_parameters, dataset_size, cloud_gpus]`).

Example:
```csv
num_parameters,dataset_size,cloud_gpus,label
1,0.5,1,0
6,2,4,1
20,10,16,2
```

## Credits
This project uses TensorFlow to build and train the classifier. Additional datasets can be sourced from [HuggingFace Datasets](https://huggingface.co/datasets) or manually created.

## License
Licensed under the MIT License. See `LICENSE` for details.
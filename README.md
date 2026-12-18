# Deep Learning Models

A collection of Jupyter notebooks for practising deep learning with **Keras** (on a TensorFlow backend). They cover image classification, transfer learning, autoencoders, text generation and a few classical tasks.

![Python](https://img.shields.io/badge/Python-3-blue)
![Keras](https://img.shields.io/badge/Keras-TensorFlow%20backend-D00000)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626)

## Notebooks

### Computer vision

| Notebook | What it does | Result shown in the notebook |
|---|---|---|
| `Copy of CNN-Keras-MNIST.ipynb` | A CNN (Conv2D + MaxPooling + Dropout) for MNIST digits | ≈ 99.2% validation accuracy |
| `MNSIT(KERAS).ipynb` | A SimpleRNN that reads MNIST images row by row | Doesn't converge (≈ 40% accuracy); kept as an experiment |
| `Cifar10NeuralNetwork.ipynb` | A CNN trained from scratch on CIFAR-10 | — |
| `cfar10kerasvgg.ipynb` | Transfer learning on CIFAR-10 with VGG16 (pre-trained on ImageNet) and a new dense head | ≈ 96.8%* |
| `Cifar10VGGIMAGENETFinueTunning.ipynb` | Fine-tuning VGG16 on CIFAR-10 with data augmentation | ≈ 90.3%* |
| `InceptionNet.ipynb` | An Inception-style network on CIFAR-10, with parallel Conv branches joined together | — |
| `Data-Augmenation.ipynb` | Generating augmented images with `ImageDataGenerator` (rotation, shift, shear, zoom, flip) | — |
| `AutoCoder.ipynb` | An autoencoder that compresses 784-pixel MNIST images to 32 values and rebuilds them | Validation loss ≈ 0.104 |
| `ImageCompression.ipynb` | Colour quantisation of an image with `MiniBatchKMeans` | — |
| `TransferLearning.ipynb` | Empty placeholder | — |

\* These two notebooks compile a 10-class model with `binary_crossentropy`. With that loss, Keras reports *binary* accuracy, which comes out much higher than the real 10-class accuracy. To get an accurate figure, switch to `categorical_crossentropy`.

### Natural language and text

| Notebook | What it does |
|---|---|
| `WordBasedNeuralModel.ipynb` | Predicts the next word of a short nursery rhyme with an Embedding + LSTM model |
| `platoNextWord.ipynb` | Generates text word by word with an LSTM trained on Plato's *Republic*. It cleans and tokenizes the text, builds 50-word sequences, and saves the tokenizer with `pickle`. |
| `wordlevelNMGeneratingText.ipynb` | Stub that only contains the Project Gutenberg source link |

### Tabular data and other topics

| Notebook | What it does | Result |
|---|---|---|
| `titanicNeuralNetwork.ipynb` | Feature engineering with Pandas and scikit-learn, plus a dense network, for the Kaggle Titanic survival task | ≈ 76.7% validation accuracy |
| `BostonHousingNeuralNetwork.ipynb` | A dense regression network for Boston house prices | Test MSE ≈ 35 |
| `IMDB_RATING_MOVIES.ipynb` | Scrapes IMDb's top-rated drama titles with `requests` and BeautifulSoup into a Pandas DataFrame | — |

## Getting started

```bash
git clone https://github.com/monk78/Deep-Learning-Model.git
cd Deep-Learning-Model
pip install tensorflow keras numpy pandas matplotlib scikit-learn opencv-python beautifulsoup4 requests html5lib
jupyter notebook
```

Most notebooks download their datasets automatically through `keras.datasets` (MNIST, CIFAR-10, Boston Housing). A few need files you provide yourself:

- `titanicNeuralNetwork.ipynb`: `train.csv` and `test.csv` from [Kaggle Titanic](https://www.kaggle.com/c/titanic)
- `platoNextWord.ipynb`: a plain-text copy of *The Republic* from Project Gutenberg
- `ImageCompression.ipynb`: an image at `./images/rugby.jpg`

> **Compatibility:** these notebooks were written for standalone Keras 2.x with TensorFlow 1.x, and many ran on Google Colab. With TensorFlow 2.x, change `from keras...` to `from tensorflow.keras...`. You'll also need to replace a few old APIs, such as `keras.engine.Model`, `fit_generator` and the `acc` metric names.

## Note

Some notebooks are unfinished experiments, so they don't all run end to end without changes.

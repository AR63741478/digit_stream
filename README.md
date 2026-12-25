# digit_stream

A neural network built with PyTorch that recognizes handwritten digits (0-9). It is trained on the MNIST dataset and reaches about 97.5% accuracy on the test set. A Gradio app lets you draw a digit in your browser and see what the model guesses.

# How it works

- **Model:** a fully connected network with four layers (784 → 128 → 64 → 32 → 10) and ReLU activations.
- **Training:** 5 epochs with the Adam optimizer and cross-entropy loss. The trained weights are saved to `number_model.pth`, so later runs load them instead of training again.
- **Drawing app:** your drawing is converted to grayscale, inverted to white-on-black, cropped to the digit, resized to fit 20×20, and centered in a 28×28 image to match the MNIST format before the model makes a guess.

# Running it

Install the packages:

pip install -r requirements.txt

Run the script:

python number_recog.py

The first run downloads MNIST into a `data` folder and trains the model if no saved model is found. Then the drawing app opens in your browser.


import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

MODEL_PATH = "models/generator.h5"
LATENT_DIM = 100

def generate_sample_output():
    if not os.path.exists(MODEL_PATH):
        print("Model file not found. Please train the model first.")
        return

    # Load the model
    generator = load_model(MODEL_PATH)
    
    # Generate one of each digit (0-9)
    num_samples = 10
    noise = np.random.normal(0, 1, (num_samples, LATENT_DIM))
    labels = np.arange(0, 10).reshape(-1, 1)
    
    # Predict
    generated_images = generator.predict([noise, labels])
    
    # Rescale to [0, 1]
    generated_images = (generated_images + 1.0) / 2.0
    
    # Plotting
    plt.figure(figsize=(15, 3))
    for i in range(num_samples):
        plt.subplot(1, 10, i + 1)
        plt.imshow(generated_images[i, :, :, 0], cmap='gray')
        plt.title(f"Digit: {i}")
        plt.axis('off')
    
    output_path = "static/sample_output.png"
    plt.savefig(output_path)
    print(f"Sample output saved to {output_path}")

if __name__ == "__main__":
    generate_sample_output()

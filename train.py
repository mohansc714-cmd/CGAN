import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import optimizers, losses
from cgan import build_generator, build_discriminator, CGAN

# Config
LATENT_DIM = 100
NUM_CLASSES = 10
IMG_SHAPE = (28, 28, 1)
BATCH_SIZE = 128
EPOCHS = 20 # Small number of epochs for demonstration
MODEL_SAVE_PATH = "models/generator"

def train():
    # Create models directory
    if not os.path.exists("models"):
        os.makedirs("models")

    # Load MNIST data
    (x_train, y_train), (_, _) = tf.keras.datasets.mnist.load_data()
    
    # Use a larger subset for meaningful training results
    x_train = x_train[:30000]
    y_train = y_train[:30000]
    
    # Preprocess images
    x_train = x_train.astype("float32") / 255.0
    x_train = (x_train - 0.5) / 0.5  # Scale to [-1, 1]
    x_train = np.expand_dims(x_train, axis=-1)
    
    # Convert labels to integers
    y_train = y_train.reshape(-1, 1)

    # Initialize models
    generator = build_generator(LATENT_DIM, NUM_CLASSES)
    discriminator = build_discriminator(IMG_SHAPE, NUM_CLASSES)

    # Compile the CGAN model
    cgan = CGAN(discriminator=discriminator, generator=generator, latent_dim=LATENT_DIM)
    cgan.compile(
        d_optimizer=optimizers.Adam(learning_rate=0.0002, beta_1=0.5),
        g_optimizer=optimizers.Adam(learning_rate=0.0002, beta_1=0.5),
        loss_fn=losses.BinaryCrossentropy(),
    )

    print("Starting full model training...")
    cgan.fit(x_train, y_train, batch_size=BATCH_SIZE, epochs=EPOCHS)
    
    # Save the generator
    generator.save(MODEL_SAVE_PATH + ".h5")
    print(f"Generator saved to {MODEL_SAVE_PATH}.h5")

if __name__ == "__main__":
    train()

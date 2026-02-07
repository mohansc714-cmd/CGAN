import tensorflow as tf
from tensorflow.keras import layers, models

def build_generator(latent_dim, num_classes):
    # Label input
    label_input = layers.Input(shape=(1,), name="label_input")
    label_embedding = layers.Embedding(num_classes, 50)(label_input)
    label_embedding = layers.Dense(7 * 7)(label_embedding)
    label_embedding = layers.Reshape((7, 7, 1))(label_embedding)

    # Latent space input
    latent_input = layers.Input(shape=(latent_dim,), name="latent_input")
    latent_dense = layers.Dense(7 * 7 * 128)(latent_input)
    latent_dense = layers.Reshape((7, 7, 128))(latent_dense)

    # Concatenate label embedding and latent representation
    merge = layers.Concatenate()([latent_dense, label_embedding])

    # Upsampling layers
    x = layers.Conv2DTranspose(64, (4,4), strides=(2,2), padding='same')(merge)
    x = layers.LeakyReLU(alpha=0.2)(x)
    
    x = layers.Conv2DTranspose(64, (4,4), strides=(2,2), padding='same')(x)
    x = layers.LeakyReLU(alpha=0.2)(x)
    
    # Final layer
    out_layer = layers.Conv2D(1, (7,7), activation='tanh', padding='same')(x)
    
    model = models.Model([latent_input, label_input], out_layer, name="generator")
    return model

def build_discriminator(img_shape, num_classes):
    # Label input
    label_input = layers.Input(shape=(1,), name="label_input")
    label_embedding = layers.Embedding(num_classes, 50)(label_input)
    label_embedding = layers.Dense(img_shape[0] * img_shape[1])(label_embedding)
    label_embedding = layers.Reshape((img_shape[0], img_shape[1], 1))(label_embedding)

    # Image input
    img_input = layers.Input(shape=img_shape, name="img_input")

    # Concatenate label embedding and image
    merge = layers.Concatenate()([img_input, label_embedding])

    # Downsampling layers
    x = layers.Conv2D(64, (3,3), strides=(2,2), padding='same')(merge)
    x = layers.LeakyReLU(alpha=0.2)(x)
    
    x = layers.Conv2D(64, (3,3), strides=(2,2), padding='same')(x)
    x = layers.LeakyReLU(alpha=0.2)(x)
    
    x = layers.Flatten()(x)
    x = layers.Dropout(0.4)(x)
    
    # Final layer
    out_layer = layers.Dense(1, activation='sigmoid')(x)
    
    model = models.Model([img_input, label_input], out_layer, name="discriminator")
    return model

class CGAN(models.Model):
    def __init__(self, discriminator, generator, latent_dim):
        super(CGAN, self).__init__()
        self.discriminator = discriminator
        self.generator = generator
        self.latent_dim = latent_dim

    def compile(self, d_optimizer, g_optimizer, loss_fn):
        super(CGAN, self).compile()
        self.d_optimizer = d_optimizer
        self.g_optimizer = g_optimizer
        self.loss_fn = loss_fn
        self.d_loss_metric = tf.keras.metrics.Mean(name="d_loss")
        self.g_loss_metric = tf.keras.metrics.Mean(name="g_loss")

    @property
    def metrics(self):
        return [self.d_loss_metric, self.g_loss_metric]

    def train_step(self, data):
        real_images, labels = data
        batch_size = tf.shape(real_images)[0]
        
        # Sample random points in the latent space
        random_latent_vectors = tf.random.normal(shape=(batch_size, self.latent_dim))
        
        # Generate fake images
        generated_images = self.generator([random_latent_vectors, labels])
        
        # Combine them with real images
        combined_images = tf.concat([generated_images, real_images], axis=0)
        combined_labels = tf.concat([labels, labels], axis=0)
        
        # Assemble labels discriminating real from fake images
        labels_d = tf.concat(
            [tf.ones((batch_size, 1)), tf.zeros((batch_size, 1))], axis=0
        )
        
        # Add random noise to the labels - important trick!
        labels_d += 0.05 * tf.random.uniform(tf.shape(labels_d))

        # Train the discriminator
        with tf.GradientTape() as tape:
            predictions = self.discriminator([combined_images, combined_labels])
            d_loss = self.loss_fn(labels_d, predictions)
        grads = tape.gradient(d_loss, self.discriminator.trainable_weights)
        self.d_optimizer.apply_gradients(
            zip(grads, self.discriminator.trainable_weights)
        )

        # Sample random points in the latent space
        random_latent_vectors = tf.random.normal(shape=(batch_size, self.latent_dim))
        misleading_labels = tf.zeros((batch_size, 1))

        # Train the generator
        with tf.GradientTape() as tape:
            fake_images = self.generator([random_latent_vectors, labels])
            predictions = self.discriminator([fake_images, labels])
            g_loss = self.loss_fn(misleading_labels, predictions)
        grads = tape.gradient(g_loss, self.generator.trainable_weights)
        self.g_optimizer.apply_gradients(
            zip(grads, self.generator.trainable_weights)
        )

        # Update metrics
        self.d_loss_metric.update_state(d_loss)
        self.g_loss_metric.update_state(g_loss)
        return {
            "d_loss": self.d_loss_metric.result(),
            "g_loss": self.g_loss_metric.result(),
        }

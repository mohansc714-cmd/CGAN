import os
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, jsonify, send_file
from PIL import Image
import io
import base64

app = Flask(__name__)

# Config
LATENT_DIM = 100
MODEL_PATH = "models/generator.h5"
GENERATED_DIR = "static/generated"

if not os.path.exists(GENERATED_DIR):
    os.makedirs(GENERATED_DIR)

# Load the model
generator = None
def load_gen_model():
    global generator
    if os.path.exists(MODEL_PATH):
        try:
            generator = tf.keras.models.load_model(MODEL_PATH)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
    else:
        print("Model file not found. Please train the model first.")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate():
    global generator
    if generator is None:
        load_gen_model()
        if generator is None:
            return jsonify({"error": "Model not trained yet. Please wait or check training logs."}), 500

    try:
        data = request.json
        label = int(data.get('label', 0))
        
        # Generate random noise
        noise = np.random.normal(0, 1, (1, LATENT_DIM))
        label_input = np.array([label])
        
        # Predict
        generated_img = generator.predict([noise, label_input])
        
        # Rescale image to [0, 255]
        generated_img = (generated_img + 1.0) / 2.0
        generated_img = (generated_img * 255).astype(np.uint8)
        generated_img = generated_img[0, :, :, 0]
        
        # Convert to PIL Image
        img = Image.fromarray(generated_img)
        
        # Save to bytes
        buffered = io.BytesIO()
        img.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        return jsonify({"image": img_str, "label": label})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    load_gen_model()
    app.run(debug=True, port=5001)

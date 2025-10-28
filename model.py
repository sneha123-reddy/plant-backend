from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras import layers
import tensorflow as tf
import numpy as np

app = Flask(__name__)
CORS(app)

IMG_SIZE = 224

def ESA_block(x, reduction=4):
    c = x.shape[-1]
    reduced = layers.Conv2D(c // reduction, 1, padding="same")(x)
    reduced = layers.BatchNormalization()(reduced)
    reduced = layers.ReLU()(reduced)
    down = layers.Conv2D(c // reduction, 3, strides=2, padding="same")(reduced)
    down = layers.BatchNormalization()(down)
    down = layers.ReLU()(down)
    down = layers.Conv2D(c // reduction, 3, padding="same")(down)
    down = layers.BatchNormalization()(down)
    down = layers.ReLU()(down)
    up = layers.UpSampling2D(size=2, interpolation="bilinear")(down)
    up = layers.Conv2D(c, 1, padding="same")(up)
    up = layers.Activation("sigmoid")(up)
    out = layers.Multiply()([x, up])
    return out

model = load_model("plant_disease_model.h5", custom_objects={"ESA_block": ESA_block})

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files['file']
    img = image.load_img(file, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0).astype("float32")
    preds = model.predict(img_array)
    predicted_class = int(np.argmax(preds[0]))
    return jsonify({"prediction": str(predicted_class)})

import os
port = int(os.environ.get("PORT", 5000))
app.run(host="0.0.0.0", port=port)



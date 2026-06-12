from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load model CNN
model = load_model('model_buah.h5')

# Sesuaikan dengan folder dataset
kelas = ['apel', 'jeruk', 'pisang']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    file = request.files['gambar']

    filepath = os.path.join(
        app.config['UPLOAD_FOLDER'],
        file.filename
    )

    file.save(filepath)

    img = image.load_img(
        filepath,
        target_size=(128,128)
    )

    img = image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = img / 255.0

    prediksi = model.predict(img)

    index = np.argmax(prediksi)

    hasil = kelas[index]

    confidence = round(
        float(np.max(prediksi)) * 100,
        2
    )

    # Emoji otomatis
    if hasil == 'apel':
        emoji = '🍎'
    elif hasil == 'pisang':
        emoji = '🍌'
    else:
        emoji = '🍊'

    return render_template(
        'hasil.html',
        hasil=hasil.capitalize(),
        confidence=confidence,
        emoji=emoji,
        gambar=file.filename
    )

if __name__ == '__main__':
    app.run(debug=True)
from flask import Flask, render_template, request, redirect, url_for, flash
from keras.models import load_model
from keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)
app.secret_key = 'your_secret_key'  # Set a secret key for flash messages

# Load the trained model
model = load_model('blood_classifier_cnn.h5')

# Route for login page
@app.route('/')
def login():
    return render_template('login.html')

# Route for handling login POST request
@app.route('/login', methods=['POST'])
def login_post():
    username = request.form['username']
    password = request.form['password']
    if username == 'admin' and password == 'password123':
        return redirect('/upload')
    else:
        flash('Invalid credentials. Please try again.', 'error')
        return redirect('/')

# Route for upload page (image upload form)
@app.route('/upload')
def upload_page():
    return render_template('upload.html')

# Route for handling image upload and classification
@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        flash('No file part', 'error')
        return redirect('/upload')
    
    file = request.files['file']
    if file.filename == '':
        flash('No selected file', 'error')
        return redirect('/upload')
    
    if file:
        filepath = os.path.join('static', file.filename)
        file.save(filepath)
        
        # Classify the image
        result, explanation = classify_image(filepath)  # Unpacking the tuple
        return render_template('result.html', result=result, explanation=explanation, image_path=filepath)

def classify_image(image_path):
    img = image.load_img(image_path, target_size=(64, 64))  # Adjust the size according to your model's input
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize the image

    prediction = model.predict(img_array)

    # Assuming binary classification, output either 'Normal' or 'Infected'
    if prediction[0][0] > 0.5:
        # Infected case
        result = "Normal"
        explanation = "Has a few healthy white blood cells that look regular and well-shaped."
        
    else:
        # Normal case
        result = "Infected"
        explanation = "Shows too many big, oddly shaped white blood cells — a sign of leukemia."
        
        
    return result, explanation

if __name__ == '__main__':
    app.run(debug=True)

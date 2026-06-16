from flask import Flask, render_template, request, send_from_directory
import os

app = Flask(__name__)

# NOTE: For demo purposes only. Replace with env variables / proper auth before any real deployment.
USER_ID = os.environ.get('APP_USER_ID', 'admin')
USER_PWD = os.environ.get('APP_USER_PWD', 'admin123')

current_dir = os.path.dirname(os.path.abspath(__file__))
uploads = os.path.join(current_dir, 'static', 'uploads')
os.makedirs(uploads, exist_ok=True)


@app.route('/')
def log():
    return render_template('login.html')


@app.route('/submit_log', methods=['GET', 'POST'])
def log_sub():
    if request.method == 'POST':
        uid = request.form['uid']
        upwd = request.form['pwd']
        error = 'Invalid Credentials'

        if uid == USER_ID and upwd == USER_PWD:
            return render_template('index.html')
        else:
            return render_template('login.html', error=error)


@app.route('/home')
def index():
    return render_template('index.html')


@app.route('/detector')
def detector():
    return render_template('detector.html')


@app.route('/model_parameter')
def model_parameter():
    return render_template('model_parameter.html')


@app.route('/display/<filename>')
def display_image(filename):
    return send_from_directory(uploads, filename)


@app.route('/submit_detector', methods=['POST'])
def choose_file():
    if request.method == 'POST':
        f = request.files['file']

        if f.filename == '':
            error = 'Please upload a file'
            return render_template('detector.html', error=error)

        file_path = os.path.join(uploads, f.filename)
        f.save(file_path)

        from tensorflow.keras.preprocessing import image
        from tensorflow.keras.models import load_model
        from tensorflow.keras.applications.resnet50 import preprocess_input
        import numpy as np

        classes = ['Mild', 'Moderate', 'No_DR', 'Proliferate_DR', 'Severe']

        # Load the three trained models
        cnn_model = load_model(os.path.join(current_dir, '1_cnn.keras'))
        resnet_model = load_model(os.path.join(current_dir, '2_resnet.keras'))
        best_model = load_model(os.path.join(current_dir, '3_densenet.keras'))

        image_path = file_path

        # --- CNN prediction ---
        img_cnn = image.load_img(image_path, target_size=(224, 224))
        img_array_cnn = image.img_to_array(img_cnn)
        img_array_cnn = np.expand_dims(img_array_cnn, axis=0)
        img_array_cnn /= 255.0

        predictions_cnn = cnn_model.predict(img_array_cnn)
        cnn_prediction = classes[np.argmax(predictions_cnn[0])]

        # --- ResNet prediction ---
        img_resnet = image.load_img(image_path, target_size=(224, 224))
        img_array_resnet = image.img_to_array(img_resnet)
        img_array_resnet = np.expand_dims(img_array_resnet, axis=0)
        img_array_resnet = preprocess_input(img_array_resnet)

        predictions_resnet = resnet_model.predict(img_array_resnet)
        resnet_predict = classes[np.argmax(predictions_resnet[0])]

        # --- DenseNet (best model) prediction ---
        img_best = image.load_img(image_path, target_size=(224, 224))
        img_array_best = image.img_to_array(img_best)
        img_array_best = np.expand_dims(img_array_best, axis=0)
        img_array_best /= 255.0

        predictions_best = best_model.predict(img_array_best)
        best_predict = classes[np.argmax(predictions_best[0])]

        return render_template(
            'detector.html',
            filename=f.filename,
            cnn_prediction=cnn_prediction,
            resnet_predict=resnet_predict,
            best_predict=best_predict
        )


if __name__ == '__main__':
    app.run(debug=True)

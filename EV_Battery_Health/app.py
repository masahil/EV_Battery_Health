from flask import Flask, request, render_template
import joblib
import numpy as np
from flask import Flask, request, render_template, redirect, url_for, session, jsonify, flash
import json
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.secret_key = 'your_secret_key'  # Secret key for session management

# Load the pre-trained model, scaler, and encoders
model_pipeline = joblib.load('cat_model.pkl')
scaler = joblib.load('scaler.pkl')
encoders = joblib.load('encoder.pkl')

##########################################

USER_FILE = 'users.json'

def load_users():
    try:
        with open(USER_FILE, 'r') as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}

def save_users(users):
    with open(USER_FILE, 'w') as f:
        json.dump(users, f, indent=4)


@app.route('/', methods=['GET', 'POST'])
def home():
    return render_template('home.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    users = load_users()
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        number = request.form['number']
        address = request.form['address']
        
        if username in users:
            flash('User already exists! Please log in.', 'danger')
            return redirect(url_for('login'))

        users[username] = {
            'email': email,
            'password': generate_password_hash(password),
            'number': number,
            'address': address
        }
        save_users(users)
        flash('Registration successful! Please log in.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    users = load_users()
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username in users and check_password_hash(users[username]['password'], password):
            session['username'] = username
            flash('Login successful!', 'success')
            return redirect(url_for('index'))
        else:
            flash('Invalid username or password', 'danger')
    return render_template('login.html')

@app.route('/user_details')
def user_details():
    users = load_users()
    return render_template('user_details.html', users=users)


@app.route('/index', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        try:
            # Extract and convert numeric features to integers
            SOC = int(request.form['SOC'])
            Voltage = int(request.form['Voltage'])
            Current = int(request.form['Current'])
            Battery_Temp = int(request.form['Battery Temp'])
            Ambient_Temp = int(request.form['Ambient Temp'])
            Charging_Duration = int(request.form['Charging Duration'])
            Degradation_Rate = int(request.form['Degradation Rate'])
            Charging_Mode = request.form['Charging Mode']
            Efficiency = int(request.form['Efficiency'])
            Battery_Type = request.form['Battery Type']
            Charging_Cycles = int(request.form['Charging Cycles'])
            EV_Model = request.form['EV Model']
            Optimal_Charging_Duration_Class = int(request.form['Optimal Charging Duration Class'])
            # Encode categorical variables
            Charging_Mode = encoders["Charging Mode"].transform([Charging_Mode])[0]
            Battery_Type = encoders["Battery Type"].transform([Battery_Type])[0]
            EV_Model = encoders["EV Model"].transform([EV_Model])[0]

            # Prepare input features
            input_features = np.array([
                SOC, Voltage, Current, Battery_Temp, Ambient_Temp, Charging_Duration,
                Degradation_Rate, Charging_Mode, Efficiency, Battery_Type,
                Charging_Cycles, EV_Model, Optimal_Charging_Duration_Class
            ]).reshape(1, -1)

            # Apply scaling
            input_features_scaled = scaler.transform(input_features)

            # Predict using the model
            prediction = model_pipeline.predict(input_features_scaled)
            prediction_probabilities = model_pipeline.predict_proba(input_features_scaled)

            # Interpret prediction
            prediction_label = "Normal" if prediction[0] == 0 else "Faulty"
            prediction_probabilities_text = f"Normal: {prediction_probabilities[0][0]:.2f}, Faulty: {prediction_probabilities[0][1]:.2f}"

            return render_template('result.html', prediction=prediction_label, probabilities=prediction_probabilities_text)

        except ValueError as e:
            return f"Error: {e}"

    return render_template('index.html')

@app.route('/logout')
def logout():
    session.pop('username', None)  # Remove the username from session
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))


if __name__ == '__main__':
    app.run(debug=True)

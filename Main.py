from flask import Flask, render_template, request
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pandas as pd

app = Flask(__name__)
app.secret_key = 'welcome'

# -------------------- DATASET LOADING --------------------

dataset = pd.read_csv("Dataset/startup_data.csv")

# Select only required columns
data = dataset[['relationships', 'funding_rounds', 'funding_total_usd',
                'milestones', 'avg_participants', 'status']].copy()

# -------------------- LABEL ENCODING --------------------
le = LabelEncoder()

# CORRECT encoding (no SettingWithCopyWarning)
data.loc[:, 'status'] = le.fit_transform(data['status'].astype(str))

# -------------------- FEATURE & TARGET --------------------
X = data.drop('status', axis=1)
y = data['status']          # VERY IMPORTANT (Series, not DataFrame)

# -------------------- SCALING --------------------
scaler = StandardScaler()
X = scaler.fit_transform(X)

# -------------------- TRAIN TEST SPLIT --------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# sklearn requires 1-D y
y_train = y_train.values.ravel()
y_test = y_test.values.ravel()

# -------------------- MODEL TRAINING --------------------
rf_cls = RandomForestClassifier(
    bootstrap=False,
    max_depth=12,
    min_samples_leaf=2,
    min_samples_split=2,
    n_estimators=100,
    random_state=42
)

rf_cls.fit(X_train, y_train)

print("Model Trained Successfully")


# ===================== PREDICTION =========================

@app.route('/PredictAction', methods=['POST'])
def PredictAction():
    global rf_cls, scaler

    relation = request.form['t1']
    funding = request.form['t2']
    usd = request.form['t3']
    milestone = request.form['t4']
    participant = request.form['t5']

    # Prepare input
    input_data = [[
        float(relation),
        float(funding),
        float(usd),
        float(milestone),
        float(participant)
    ]]

    input_data = np.asarray(input_data)

    # Scale input
    input_data = scaler.transform(input_data)

    # Prediction
    predict = rf_cls.predict(input_data)[0]

    # Result
    if predict == 0:
        result = '<font size="3" color="green">Your startup will be Successful</font>'
    else:
        result = '<font size="3" color="red">Your startup will be Failed</font>'

    # Suggestions
    if float(milestone) < 4:
        suggestion = 'Increase milestones to improve success chances.'
    elif float(relation) < 4:
        suggestion = 'Increase relationships/networking to improve success chances.'
    elif float(funding) < 4:
        suggestion = 'Increase funding rounds to improve success chances.'
    elif float(usd) < 4:
        suggestion = 'Increase total funding amount to improve success chances.'
    else:
        suggestion = 'Your startup looks strong. Good chances of success.'

    values = "Relationships = " + relation + "<br/>"
    values += "Funding Rounds = " + funding + "<br/>"
    values += "Total Funding USD = " + usd + "<br/>"
    values += "Milestones = " + milestone + "<br/>"
    values += "Average Participant = " + participant + "<br/>"

    return render_template('PredictSuccess.html',
                           data=values + "<br/>" + result + "<br/>Suggestion = " + suggestion)


# -------------------- ROUTES --------------------

@app.route('/PredictSuccess')
def PredictSuccess():
    return render_template('PredictSuccess.html', data='')


@app.route('/')
@app.route('/index')
def index():
    return render_template('index.html', data='')


@app.route('/Logout')
def Logout():
    return render_template('index.html', data='')


# -------------------- MAIN --------------------
if __name__ == '__main__':
    app.run(debug=True)

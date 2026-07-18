from flask import Flask, url_for, redirect, render_template, request
import mysql.connector, os, re
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib
from flask import Flask, render_template, request
import torch
from transformers import RobertaTokenizer, RobertaModel
import torch.nn as nn
import os
from lime.lime_text import LimeTextExplainer
import nltk, re, string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import uuid
import nltk
nltk.download('stopwords')

# nltk.download('punkt')
# nltk.download('stopwords')
# nltk.download('wordnet')

app = Flask(__name__)
app.secret_key = 'admin'

mydb = mysql.connector.connect(
    host="localhost",
    user="root",
    password="",
    port="3306",
    database='senti'
)

mycursor = mydb.cursor()

def executionquery(query,values):
    mycursor.execute(query,values)
    mydb.commit()
    return

def retrivequery1(query,values):
    mycursor.execute(query,values)
    data = mycursor.fetchall()
    return data

def retrivequery2(query):
    mycursor.execute(query)
    data = mycursor.fetchall()
    return data

@app.route('/')
def index():
    return render_template('index.html')


# @app.route('/login')
# def login():
#     return render_template('login.html')

# @app.route('/register')
# def register():
#     return render_template('register.html')

@app.route('/register', methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form['email']
        password = request.form['password']
        c_password = request.form['c_password']
        if password == c_password:
            query = "SELECT UPPER(email) FROM users"
            email_data = retrivequery2(query)
            email_data_list = [i[0] for i in email_data]
            if email.upper() not in email_data_list:
                query = "INSERT INTO users (email, password) VALUES (%s, %s)"
                values = (email, password)
                executionquery(query, values)
                return render_template('login.html', message="Successfully Registered!")
            return render_template('register.html', message="This email ID is already exists!")
        return render_template('register.html', message="Confirm password does not match!")
    return render_template('register.html')



@app.route('/login', methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form['email']
        password = request.form['password']
        
        query = "SELECT UPPER(email) FROM users"
        email_data = retrivequery2(query)
        email_data_list = []
        for i in email_data:
            email_data_list.append(i[0])

        if email.upper() in email_data_list:
            query = "SELECT UPPER(password) FROM users WHERE email = %s"
            values = (email,)
            password__data = retrivequery1(query, values)
            if password.upper() == password__data[0][0]:
                global user_email
                user_email = email

                return render_template('home.html')
            return render_template('login.html', message= "Invalid Password!!")
        return render_template('login.html', message= "This email ID does not exist!")
    return render_template('login.html')


@app.route('/home')
def home():
    return render_template('home.html')

@app.route('/about')
def about():
    return render_template('about.html')


# @app.route('/view')
# def view():
#     return render_template('view.html')


# @app.route('/model')
# def model():
#     return render_template('model.html')


# @app.route('/prediction')
# def prediction():
#     return render_template('prediction.html')




# Load dataset (example: from CSV)
df = pd.read_csv("IMDB Dataset.csv")  

@app.route('/view')
def view_dataset():
    # Convert first few rows to dict for frontend rendering
    data = df.head(100).to_dict(orient='records')  # send sample
    columns = df.columns.tolist()
    return render_template('view.html', data=data, columns=columns)


# Predefined performance reports
model_reports = {
    'imdb': {
        'bilstm': """IMDb - BiLSTM Report:
precision    recall  f1-score   support
0       0.86      0.81      0.84      4940
1       0.82      0.87      0.85      4977
accuracy                    0.84      9917""",

        'roberta_bilstm': """IMDb - RoBERTa+BiLSTM Report:
precision    recall  f1-score   support
Negative       0.90      0.90      0.90      4940
Positive       0.90      0.90      0.90      4977
accuracy                           0.90      9917""",

        'distilbert_gru': """IMDb - DistilBERT+GRU Report:
precision    recall  f1-score   support
Negative       0.91      0.87      0.89      4940
Positive       0.88      0.91      0.89      4977
accuracy                           0.89      9917"""
    },
    'twitter': {
        'bilstm': """Twitter - BiLSTM Report:
precision    recall  f1-score   support
negative       0.84      0.87      0.85      1835
neutral        0.58      0.56      0.57       620
positive       0.71      0.63      0.67       473
accuracy                           0.77      2928""",

        'roberta_bilstm': """Twitter - RoBERTa+BiLSTM Report:
precision    recall  f1-score   support
negative       0.83      0.95      0.88      1835
neutral        0.68      0.48      0.56       620
positive       0.78      0.64      0.71       473
accuracy                           0.80      2928""",

        'distilbert_gru': """Twitter - DistilBERT+GRU Report:
precision    recall  f1-score   support
negative       0.85      0.89      0.87      1835
neutral        0.62      0.57      0.60       620
positive       0.73      0.65      0.68       473
accuracy                           0.79      2928"""
    }
}
@app.route('/model', methods=['GET', 'POST'])
def model():
    selected_dataset = None
    selected_model = None
    report = None
    headers = []
    rows = []

    if request.method == 'POST':
        selected_dataset = request.form['dataset']
        selected_model = request.form['model']
        report = model_reports.get(selected_dataset, {}).get(selected_model, "Report not found.")

        if "Report:" in report:
            report_lines = report.strip().split('\n')[1:]  # Skip the first title line
        else:
            report_lines = report.strip().split('\n')

        if report_lines:
            headers = ["Label"] + report_lines[0].split()

        for line in report_lines[1:]:
            parts = line.split()
            if not parts:
                continue
            if parts[0].lower().startswith("accuracy"):
                # Align 'accuracy' row based on column count
                row = ["accuracy"] + [""] * (len(headers) - 3) + [parts[-2], parts[-1]]
            else:
                row = parts
            rows.append(row)

    return render_template("model.html",
                           selected_dataset=selected_dataset,
                           selected_model=selected_model,
                           headers=headers,
                           rows=rows)



# Preprocessing
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = nltk.word_tokenize(text)
    return ' '.join([lemmatizer.lemmatize(w) for w in words if w not in stop_words and len(w) > 2])


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Model
class RobertaBiLSTM(nn.Module):
    def __init__(self, hidden_dim=128, num_classes=2):
        super().__init__()
        self.roberta = RobertaModel.from_pretrained("roberta-base")
        self.lstm = nn.LSTM(768, hidden_dim, bidirectional=True, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            roberta_output = self.roberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        lstm_out, _ = self.lstm(roberta_output)
        pooled = torch.mean(lstm_out, dim=1)
        output = self.dropout(pooled)
        return self.fc(output)

model = RobertaBiLSTM().to(device)
model.load_state_dict(torch.load("best_roberta_bilstm.pt", map_location=device))
model.eval()
tokenizer = RobertaTokenizer.from_pretrained("roberta-base")

def predict(text):
    text = clean_text(text)
    tokens = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128)
    tokens = {k: v.to(device) for k, v in tokens.items()}
    with torch.no_grad():
        out = model(**tokens)
        probs = torch.softmax(out, dim=1).cpu().numpy()[0]
        pred = np.argmax(probs)
    return ("Positive" if pred else "Negative", float(probs[pred]))

def lime_predict(texts):
    cleaned = [clean_text(t) for t in texts]
    inputs = tokenizer(cleaned, padding=True, truncation=True, max_length=128, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()
    return probs

@app.route('/prediction', methods=['GET', 'POST'])
def prediction():
    prediction = None
    confidence = None
    lime_html_path = None

    if request.method == 'POST':
        input_text = request.form['input_text']
        prediction, confidence = predict(input_text)

        explainer = LimeTextExplainer(class_names=["Negative", "Positive"])
        exp = explainer.explain_instance(input_text, lime_predict, num_features=10, num_samples=500)
        html_path = f"static/lime/{uuid.uuid4().hex}.html"
        os.makedirs("static/lime", exist_ok=True)
        exp.save_to_file(html_path)
        lime_html_path = "/" + html_path

    return render_template("prediction.html",
                           prediction=prediction,
                           confidence=confidence,
                           lime_html_path=lime_html_path)

if __name__ == '__main__':
    app.run(debug = True)
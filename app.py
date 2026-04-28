from flask import Flask, render_template, request
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib
matplotlib.use('Agg')   
import matplotlib.pyplot as plt
import seaborn as sns
import base64
from io import BytesIO

app = Flask(__name__, static_folder='pictures', static_url_path='/pictures')

# Models list
selected_models = ["lr", "nb", "knn", "dt", "rf", "ab", "svm_rbf", "svm_linear"]

# --- GLOBAL STORAGE (To keep results available for the compare route) ---
stored_data = {}
kdd_results = {}   # Initialize globally
unsw_results = {}  # Initialize globally

# ================= EVALUATION FUNCTION =================
def evaluate_models(X_test, y_test, models_folder, scaler_path, models_to_use):
    scaler = joblib.load(scaler_path)
    X_scaled = scaler.transform(X_test)
    results = {}

    for model_name in models_to_use:
        try:
            model = joblib.load(f"{models_folder}/{model_name}.pkl")
            y_pred = model.predict(X_scaled)

            # --- COUNTING LOGIC ---
            # Based on your training script, y contains the labels.
            # We convert to int to ensure we can count them properly.
            attack_count = int((y_pred == 1).sum())
            normal_count = int((y_pred == 0).sum())
            # ----------------------

            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
            rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
            f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

            results[model_name] = {
                "Accuracy": f"{acc * 100:.0f}%",
                "Precision": f"{prec * 100:.0f}%",
                "Recall": f"{rec * 100:.0f}%",
                "F1 Score": f"{f1 * 100:.0f}%",
                "Normal": normal_count,  # This feeds the dashboard
                "Attacks": attack_count   # This feeds the dashboard
            }
        except Exception as e:
            print(f"Error loading model {model_name}: {e}")
    return results
        

# ================= HOME =================
@app.route("/")
def index():
    return render_template("index.html")

# ================= DASHBOARD =================
@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():
    # Use global variables so they persist for the /compare route
    global kdd_results, unsw_results 

    if request.method == "POST":
        kdd_results = {}  # Clear old KDD results
        unsw_results = {} # Clear old UNSW results
        models_to_use = request.form.getlist("models")
        kdd_file = request.files.get("kdd_file")
        unsw_file = request.files.get("unsw_file")

        # ========= KDD PROCESSING =========
        if kdd_file and kdd_file.filename != "":
            df_kdd = pd.read_csv(kdd_file, header=None)
            y_kdd = df_kdd.iloc[:, 0]
            X_kdd = df_kdd.iloc[:, 1:]
            stored_data["kdd"] = {"X": X_kdd, "y": y_kdd}
            
            # Update the global kdd_results
            kdd_results = evaluate_models(X_kdd, y_kdd, "models", "models/scaler_10.pkl", models_to_use)

        # ========= UNSW PROCESSING =========
        if unsw_file and unsw_file.filename != "":
            df_unsw = pd.read_csv(unsw_file)
            y_unsw = df_unsw["label"]
            cat_cols = ["proto", "service", "state"]
            df_unsw = pd.get_dummies(df_unsw, columns=cat_cols)
            
            train_columns = joblib.load("models_unsw2/train_columns.pkl")
            for col in train_columns:
                if col not in df_unsw.columns:
                    df_unsw[col] = 0
            df_unsw = df_unsw[train_columns]
            stored_data["unsw"] = {"X": df_unsw, "y": y_unsw}

            # Update the global unsw_results
            unsw_results = evaluate_models(df_unsw, y_unsw, "models_unsw2", "models_unsw2/scaler.pkl", models_to_use)

    return render_template(
        "dashboard.html", 
        models=selected_models, 
        kdd_results=kdd_results, 
        unsw_results=unsw_results
    )

# ================= COMPARE RESULTS =================
@app.route("/compare")
def compare_results():
    global kdd_results, unsw_results
    
    # Helper to find the best model from the results dictionary
    def find_winner(results):
        if not results:
            return None
        # Finds the max value by stripping '%' and converting to integer
        best_model_name = max(results, key=lambda k: int(results[k]['Accuracy'].replace('%', '')))
        return {
            "name": best_model_name.upper(),
            "accuracy": results[best_model_name]['Accuracy']
        }

    # Calculate the winners to be used in your 'Final Neural Verdict' box
    kdd_winner = find_winner(kdd_results)
    unsw_winner = find_winner(unsw_results)
    
    return render_template("compare.html", 
                           kdd_results=kdd_results, 
                           unsw_results=unsw_results,
                           kdd_winner=kdd_winner,
                           unsw_winner=unsw_winner)


# ========= SHOW CHART =========
@app.route("/chart/<dataset>/<model>")
def show_chart(dataset, model):
    data = stored_data.get(dataset)
    if not data:
        return "<h1>Data Expired</h1><p>Please upload your dataset again.</p>"

    X_test, y_test = data["X"], data["y"]
    scaler_path = "models_unsw2/scaler.pkl" if dataset == "unsw" else "models/scaler_10.pkl"
    model_dir = "models_unsw2" if dataset == "unsw" else "models"
    
    scaler = joblib.load(scaler_path)
    clf = joblib.load(f"{model_dir}/{model}.pkl")
    y_pred = clf.predict(scaler.transform(X_test))

    # --- PIE CHART ---
    correct = sum(y_pred == y_test)
    incorrect = sum(y_pred != y_test)
    fig1, ax1 = plt.subplots(figsize=(4, 4)) 
    fig1.patch.set_facecolor('#0a0a0a') 
    ax1.pie([correct, incorrect], labels=['SECURE', 'MISSED'], autopct='%1.1f%%', 
            colors=['#00f2ff', '#ff4b2b'], startangle=90,
            textprops={'color':"w", 'weight':'bold', 'fontsize': 8})
    ax1.set_title(f"{model.upper()} ACCURACY", color="white", pad=10, fontweight='bold', fontsize=10)
    buf1 = BytesIO()
    plt.savefig(buf1, format="png", facecolor=fig1.get_facecolor(), bbox_inches='tight', dpi=100)
    pie_chart = base64.b64encode(buf1.getvalue()).decode()
    plt.close(fig1)

    # --- CONFUSION MATRIX ---
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_pred)
    fig2, ax2 = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="mako", ax=ax2, cbar=False,
                annot_kws={"size": 10, "weight": "bold"})
    ax2.set_title(f"MATRIX: {model.upper()}", pad=10, fontweight='bold', fontsize=10)
    ax2.set_xlabel('PREDICTED', fontweight='bold', fontsize=8)
    ax2.set_ylabel('ACTUAL', fontweight='bold', fontsize=8)
    ax2.set_xticklabels(['NORMAL', 'ATTACK'], fontsize=7, fontweight='bold')
    ax2.set_yticklabels(['NORMAL', 'ATTACK'], fontsize=7, fontweight='bold')
    buf2 = BytesIO()
    plt.savefig(buf2, format="png", bbox_inches='tight', dpi=100)
    cm_chart = base64.b64encode(buf2.getvalue()).decode()
    plt.close(fig2)

    return render_template("chart.html", pie_chart=pie_chart, cm_chart=cm_chart, model=model, dataset=dataset)

import os
from flask import send_from_directory

# Route to view the samples page
@app.route("/sample")
def samples_page():
    return render_template("sample.html")

# Route to handle the actual downloads
@app.route("/download/<dataset>/<filename>")
def download_sample(dataset, filename):
    directory = os.path.join(app.root_path, 'static', 'samples', dataset)
    return send_from_directory(directory, filename, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
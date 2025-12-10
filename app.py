from flask import Flask, render_template, request
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)
rf_model = joblib.load("imdb_model_simple.pkl")
df = pd.read_csv("movie_metadata.csv.zip", compression='zip')
df['predicted_score'] = rf_model.predict(df[['duration','budget']])


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    duration = float(request.form['duration'])
    budget = float(request.form['budget'])

    # Predict score
    new_movie = pd.DataFrame({'duration':[duration],'budget':[budget]})
    predicted_score = rf_model.predict(new_movie)[0]

    # Add the prediction to a dataframe for plotting


    # Scatter plot
    plt.figure(figsize=(6,4))
    plt.scatter(df['duration'], df['predicted_score'], color='blue', alpha=0.5)
    plt.scatter(duration, predicted_score, color='red', s=100)  # highlight user input
    plt.xlabel("Duration")
    plt.ylabel("Predicted IMDb Score")
    plt.title("Duration vs Predicted IMDb Score")
    
    # Save plot to PNG in memory
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    plot_data = base64.b64encode(buf.getvalue()).decode()
    buf.close()
    plt.close()

    # Top 10 predicted movies
    df['budget'] = df['budget'].fillna(0)  # Replace missing budgets with 0

    top_10 = df.sort_values(by='predicted_score', ascending=False).head(10)
    top_10_list = top_10[['movie_title','duration','budget','predicted_score']].values.tolist()

    return render_template('index.html', prediction=round(predicted_score,2),
                           plot_data=plot_data, top_10=top_10_list)

if __name__ == "__main__":
   app.run(host='0.0.0.0', port=5000, debug=True)


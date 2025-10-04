from flask import Flask, render_template, request
from app.predict_heart_disease import predict
from app.generate_report import build_summary_prompt
from llm.summarizer import get_medical_summary

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        try:
            # Collect patient input from form
            patient_input = {
                'restingBP': int(request.form['restingBP']),
                'serumcholestrol': int(request.form['serumcholestrol']),
                'maxheartrate': int(request.form['maxheartrate']),
                'oldpeak': float(request.form['oldpeak']),
                'age': int(request.form['age']),
                'slope_1': int(request.form['slope_1']),
                'chestpain_0': int(request.form['chestpain_0']),
                'chestpain_2': int(request.form['chestpain_2']),
                'gender': int(request.form['gender']),
                'restingrelectro_0': int(request.form['restingrelectro_0']),
                'noofmajorvessels_2': int(request.form['noofmajorvessels_2'])
            }

            # Step 1: Make prediction
            prediction = predict(patient_input)

            # Step 2: Build prompt for LLM
            prompt = build_summary_prompt(patient_input, prediction)

            # Step 3: Generate summary with BioGPT
            summary = get_medical_summary(prompt)

            # Step 4: Render both prediction and summary to template
            return render_template("result.html", prediction=prediction, summary=summary)

        except Exception as e:
            return f"Error: {str(e)}"

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)

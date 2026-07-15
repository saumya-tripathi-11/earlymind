EarlyMind — ASD Screening Tool

A free, fast, and accessible autism screening tool built for parents, caregivers, and individuals.

Live App - https://earlymind-asd-ayvwmvzykgpmf8s7wiwaht.streamlit.app/

=>What is EarlyMind?

EarlyMind is an AI-powered screening tool that helps identify early signs of Autism Spectrum Disorder (ASD). It combines a standard clinical questionnaire with optional facial and speech analysis to give you an instant, easy-to-understand risk assessment — in under 2 minutes, completely free.

Important: This is a screening tool, not a medical diagnosis. Always consult a qualified doctor or specialist for a proper evaluation.

=>Why does this matter?

1 in 36 children globally is affected by ASD (CDC, 2023)
Without early screening, diagnosis is often delayed by 3–5 years
Early identification leads to better outcomes with the right support
EarlyMind aims to close that gap,especially for families who may not have easy access to specialist care.

=>What can it do?

Behavioural Questionnaire (AQ-10) 10 simple questions based on a clinically validated tool. You answer honestly, it calculates a risk score. Available in English and Hindi.

Facial Analysis (Optional) Upload a photo or use your camera. A deep learning model (ResNet-18) looks at facial expression patterns that can be associated with ASD. This is completely optional and improves accuracy when used.

Speech Analysis (Optional) Record your voice reading a sentence, or upload an audio clip. The tool checks for flat tone, unusual pauses, and irregular speech rhythm — all of which can be early indicators.

Combined Score: All three inputs are fused together into a final risk score:

Behavioural only → uses questionnaire score
Behavioural + Facial → weighted 60/40
Behavioural + Speech → weighted 65/35
All three → weighted 50/25/25
=>Progress Tracking Save results under a profile name (like your child's name or "Self") and come back later to track how the score changes over time. Export your data as a CSV anytime.

=>PDF Report Download a report summarizing the results, your questionnaire responses, and what to do next,ready to share with a doctor.

=>How accurate is it?

Model-Accuracy:

Behavioural (Random Forest) - 91.4%

Facial (ResNet-18 CNN) - 91.1%

Combined (Multimodal) - 91.4% with improved reliability

The behavioural model was trained on the UCI ASD dataset (800+ records) and SMOTE for class balancing. The facial model was fine-tuned on the FER-2013 expression dataset.

=>How to run it locally ?

Clone the repo** bash- git clone https://github.com/yourusername/EarlyMind-ASD.git cd EarlyMind-ASD

Install dependencies** bash- pip install -r requirements.txt

Run the app** bash- streamlit run app.py

=>Make sure the "models/" folder contains:

"best_model.pkl" - trained Random Forest model

"encoders.pkl" - label encoders

"feature_cols.pkl" - feature column names

"cnn_model.pth" - facial analysis model

"audio_analyzer.py" - speech analysis module

=>Tech used

Streamlit - for the web app interface

Scikit-learn - Random Forest classifier

PyTorch + ResNet-18 - facial expression model

Librosa - audio feature extraction for speech analysis

SHAP - to explain why a score was given

FPDF - PDF report generation

Python - everything else

=>Indian Resources

If the screening suggests any concern, here are some trusted places to reach out to:

Action for Autism - autismindia.org

NIMHANS Bangalore - nimhans.ac.in

AIIMS New Delhi - aiims.edu

iCall Helpline - 9152987821 (free mental health support)

Umang - umang.net.in

=>Disclaimer

EarlyMind is a screening tool only. It does not provide a clinical diagnosis. The results are meant to guide you toward seeking professional help — not to replace it. Always consult a qualified healthcare professional for any medical decisions.

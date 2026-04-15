# 1. Clone the repo
git clone https://github.com/sankeerthsunnapu/anomaly-detection-server-logs.git
cd anomaly-detection-server-logs

# 2. Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the models (generates data + saves checkpoints)
python train.py

# 5. Launch the UI
streamlit run app.py

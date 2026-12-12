
# 1. Create virtual environment
python -m venv .venv

# 2. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Upgrade pip
python -m pip install --upgrade pip

# 4. Install dependencies
pip install -r requirements.txt

# 5. Start FastAPI
uvicorn main:app --reload

# 6. Start Streamlit (open a second terminal)
.\.venv\Scripts\Activate.ps1
streamlit run app.py

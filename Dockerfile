# ==============================
#  Loan Prediction Dockerfile
# ==============================

# 1️⃣ Base image
FROM python:3.10-slim

# 2️⃣ Set working directory
WORKDIR /app

# 3️⃣ Copy project files
COPY . /app

# 4️⃣ Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# 5️⃣ Expose Flask port
EXPOSE 5000

# 6️⃣ Set environment variables (optional)
ENV FLASK_APP=app.py
ENV FLASK_RUN_HOST=0.0.0.0

# 7️⃣ Run the Flask app
CMD ["python", "app.py"]

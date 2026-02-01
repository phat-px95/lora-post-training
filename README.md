# BE support UI to show a base model vs fine-tuned version side by side. Visitors pick which response is better. Demonstrates what post-training actually changes.
# BE logic to connect to LoRa in Hugging face
# Supporting EP:
POST /train    → receives user examples, runs LoRA fine-tune, returns job ID
GET  /status   → checks if training is done
POST /infer    → runs inference on base model AND fine-tuned model, returns both responses

# Running project
# Create a virtual environment (keeps dependencies isolated per project)
python -m venv venv

# Activate it
# Mac/Linux:
source venv/bin/activate
# Windows:
venv\Scripts\activate
# Install Dependencies
pip install -r requirements.txt
# Run FastAPI Locally
uvicorn api:app --reload
# Test APIs with Swagger UI - fastAPI
http://127.0.0.1:8000/docs
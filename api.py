from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def root():
    return {"message": "AI Playground Backend"}

@app.get("/status")
def status():
    return {"status": "ready"}

@app.post("/train")
def train(data: dict):
    return {"message": "Training endpoint - coming soon"}

@app.post("/infer")
def infer(data: dict):
    return {"message": "Inference endpoint - coming soon"}

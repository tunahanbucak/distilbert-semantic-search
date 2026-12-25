import modal

app = modal.App("distilbert-semantic-search")

# 2 vCPU ve 2 GB RAM üzerinde çalışacak Serverless FastAPI + Web UI konteyner imajı
# Fine-tune edilmiş DistilBERT ağırlıkları build aşamasında önbelleğe indirilir.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi",
        "uvicorn",
        "torch",
        "transformers",
        "huggingface-hub",
    )
    .run_commands(
        'python -c "from transformers import AutoModelForSequenceClassification, AutoTokenizer; '
        'AutoTokenizer.from_pretrained(\'tunahanbucakk/distilbert-agnews-classifier\'); '
        'AutoModelForSequenceClassification.from_pretrained(\'tunahanbucakk/distilbert-agnews-classifier\')"'
    )
    .add_local_file("app.py", remote_path="/root/app.py")
    .add_local_dir("static", remote_path="/root/static")
    .add_local_file("index/news_index.pt", remote_path="/root/index/news_index.pt")
)


@app.function(
    image=image,
    cpu=2.0,
    memory=2048,
    scaledown_window=120,
    timeout=300,
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web_app():
    import os
    import sys

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    os.environ["NEWS_INDEX_PATH"] = "/root/index/news_index.pt"

    from app import app as fastapi_app

    return fastapi_app

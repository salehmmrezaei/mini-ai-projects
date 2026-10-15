from fastapi import FastAPI
from pydantic import BaseModel
from uuid import uuid4

app = FastAPI()

documents = {}

class DocumentInput(BaseModel):
    text: str


@app.post("/documents")
def create_document(document: DocumentInput):
    id = str(uuid4())  # Generate a unique ID for the document
    documents[id] = document.text  # Store the document in the dictionary
    return {"document_id": id, "status": "uploaded"}




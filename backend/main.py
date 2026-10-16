from fastapi import FastAPI, HTTPException
from uuid import uuid4
from pydantic import BaseModel, field_validator

app = FastAPI()

documents = {}

class DocumentInput(BaseModel):
    text: str
    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text cannot be empty")
        return value.strip()


@app.post("/documents", status_code=201)
def create_document(document: DocumentInput):
    document_id = str(uuid4())  # Generate a unique ID for the document
    documents[document_id] = document.text  # Store the document in the dictionary
    return {"document_id": document_id, "status": "uploaded"}


@app.get("/documents/{document_id}", status_code=200)
def get_document(document_id: str):
    if document_id in documents:
        return {"document_id": document_id, "text": documents[document_id]}
    else:
        raise HTTPException(status_code=404, detail="Document not found")

@app.get("/all_documents", status_code=200)
def get_all_documents():
    document_list = [{"document_id": doc_id, "text": text} for doc_id, text in documents.items()]
    return {"documents": document_list}



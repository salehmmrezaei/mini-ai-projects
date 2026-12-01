import pytest
from fastapi.testclient import TestClient
from main import app, documents

client = TestClient(app)

@pytest.fixture(autouse=True)
def reset_documents():
    documents.clear()


def test_get_document():
    text = "Hello Kiwi!"
    post_response = client.post("/documents", json={"text": text})
    post_data = post_response.json()
    document_id = post_data["document_id"]
    get_response = client.get(f"/documents/{document_id}")
    get_data = get_response.json()
    assert get_response.status_code == 200
    assert get_data["document_id"] == post_data["document_id"]
    assert get_data["text"] == text


def test_create_document():
    response = client.post("/documents", json={"text": "This is a test document."})
    data = response.json()
    assert response.status_code == 201
    assert data["status"] == "uploaded"
    assert "document_id" in data.keys()


def test_get_nonexistent_document():
    nonexist_id = "nonexist_123"
    response = client.get(f"/documents/{nonexist_id}")
    data = response.json()
    assert response.status_code == 404
    assert "detail" in data
    assert data["detail"] == "Document not found"


def test_get_all_documents():
    sample_text_1 = "Hello Kiwi"
    sample_text_2 = "Photosynthesis"
    response_1 = client.post("/documents", json={"text": sample_text_1})
    response_2 = client.post("/documents", json={"text": sample_text_2})
    data_1 = response_1.json()
    data_2 = response_2.json()
    documents_id_1 = data_1["document_id"]
    documents_id_2 = data_2["document_id"]
    all_docs_response = client.get("/all_documents")
    data = all_docs_response.json()
    docs_list = data["documents"]
    assert response_1.status_code == 201
    assert response_2.status_code == 201
    assert all_docs_response.status_code == 200
    assert len(data["documents"]) == 2
    assert docs_list[0]["text"] == sample_text_1
    assert docs_list[0]["document_id"] == documents_id_1
    assert docs_list[1]["text"] == sample_text_2
    assert docs_list[1]["document_id"] == documents_id_2


def test_get_all_documents_empty():
    all_docs_response = client.get("/all_documents")
    data = all_docs_response.json()
    assert all_docs_response.status_code == 200
    assert data["documents"] == []


def test_create_empty_document():
    response = client.post("/documents", json={"text": ""})
    assert response.status_code == 422
    assert documents == {}




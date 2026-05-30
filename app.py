from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import os
import json
import logging
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from google import genai

app = Flask(__name__)

# Suppress PyPDF parsing warnings to keep your console terminal clean
logging.getLogger("pypdf").setLevel(logging.ERROR)

# ==========================================
# CONFIGURATION
# ==========================================
FAISS_INDEX_PATH = "faiss_index"
METADATA_PATH = os.path.join(FAISS_INDEX_PATH, "metadata.json")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
UPLOAD_FOLDER = "uploaded_pdfs"
ALLOWED_EXTENSIONS = {"pdf"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(FAISS_INDEX_PATH, exist_ok=True)

print("Initializing Knowledge Base... Please wait.")
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
vector_db = None
current_filename = ""

# Fallback string token assignment executed BEFORE client initialization checks
RAW_KEY = ""
if not os.environ.get("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = RAW_KEY

def get_gemini_client():
    """Dynamically validates and creates the GenAI client container instance."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key:
        try:
            return genai.Client()
        except Exception as e:
            print(f"Failed to build Gemini Client: {e}")
    return None

# FEATURE: Load existing index and metadata automatically on boot
try:
    if os.path.isdir(FAISS_INDEX_PATH) and "index.faiss" in os.listdir(FAISS_INDEX_PATH):
        vector_db = FAISS.load_local(FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
        print("Successfully auto-loaded existing FAISS index from disk.")
        
        # Load the saved PDF filename info if it exists
        if os.path.exists(METADATA_PATH):
            with open(METADATA_PATH, "r") as f:
                metadata = json.load(f)
                current_filename = metadata.get("filename", "Saved PDF Document")
    else:
        print("No existing FAISS index found on disk. Ready for initial upload.")
except Exception as e:
    print(f"Error auto-loading existing FAISS index: {e}")
    vector_db = None


def allowed_file(filename):
    return "." in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def create_vector_store_from_pdf(filepath):
    loader = PyPDFLoader(filepath)
    pages = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    docs = text_splitter.split_documents(pages)
    vector_store = FAISS.from_documents(docs, embeddings)
    vector_store.save_local(FAISS_INDEX_PATH)
    return vector_store


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/status')
def status():
    client = get_gemini_client()
    return jsonify({
        "ready": vector_db is not None,
        "gemini_enabled": client is not None, 
        "filename": current_filename,
        "message": f"Document '{current_filename}' is loaded from disk and ready." if vector_db is not None else "No PDF loaded yet. Upload a PDF to start."
    })


@app.route('/ping_gemini')
def ping_gemini():
    client = get_gemini_client()
    if client:
        try:
            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents="Respond with 'Online'.",
            )
            return jsonify({
                "success": True, 
                "response": response.text.strip() if response.text else "Online"
            })
        except Exception as e:
            return jsonify({"success": False, "error": f"API Validation Denied: {str(e)}"}), 400
    
    return jsonify({"success": False, "error": "Gemini API key not configured."}), 400


@app.route('/upload', methods=['POST'])
def upload():
    global vector_db, current_filename
    if 'pdf' not in request.files:
        return jsonify({"success": False, "error": "No file part in the request."}), 400

    file = request.files['pdf']
    if file.filename == '':
        return jsonify({"success": False, "error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({"success": False, "error": "Only PDF files are allowed."}), 400

    filename = secure_filename(file.filename)
    save_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(save_path)

    try:
        vector_db = create_vector_store_from_pdf(save_path)
        current_filename = filename
        
        # Save filename into a metadata json alongside the vector index files
        with open(METADATA_PATH, "w") as f:
            json.dump({"filename": current_filename}, f)
            
        return jsonify({"success": True, "message": f"PDF '{filename}' uploaded and indexed successfully."})
    except Exception as e:
        return jsonify({"success": False, "error": f"Failed to index PDF: {e}"}), 500


@app.route('/ask', methods=['POST'])
def ask():
    if vector_db is None:
        return jsonify({"answer": "PDF not loaded. Please upload a PDF first."})

    user_query = request.json.get("message")
    if not user_query:
        return jsonify({"answer": "Please ask a valid question."})

    docs = vector_db.similarity_search(user_query, k=3)
    if not docs:
        return jsonify({"answer": "No relevant information found in the uploaded PDF."})

    context = "\n\n".join([doc.page_content for doc in docs])
    client = get_gemini_client()

    if client:
        try:
            prompt = (
                f"You are a helpful History AI assistant. Use the following historical document context to comprehensively "
                f"answer the user's question. If the answer cannot be found in the context, say so.\n\n"
                f"Context:\n{context}\n\n"
                f"Question: {user_query}\n\n"
                f"Answer:"
            )
            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=prompt,
            )
            return jsonify({
                "answer": response.text,
                "evidence": context,
                "gemini_used": True
            })
        except Exception as e:
            print(f"Gemini generation failed: {e}. Falling back to raw text output.")

    return jsonify({
        "answer": f"According to the document (Raw Output):\n\n{context}",
        "evidence": context,
        "gemini_used": False
    })


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, port=5000)
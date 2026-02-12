from flask import Flask, request, jsonify, render_template
from config import Config
from agents.controller import AgentController
from agents.q_agent import QueryAgent
from agents.a_agent import AnswerAgent
from llm.local_llm import LocalLLM
from rag.rag_engine import RAGEngine
from rag.embedding_model import EmbeddingModel
from rag.vector_store import VectorStore
import asyncio

app = Flask(__name__)
app.config.from_object(Config)

# Initialize components
print("🔄 Initializing LLM...")
llm = LocalLLM(
    model_name=Config.LLM_MODEL_NAME,  # Changed from LOCAL_LLM_PATH to LLM_MODEL_NAME
    context_size=Config.LLM_CONTEXT_SIZE,
    temperature=Config.LLM_TEMPERATURE
)

print("🔄 Initializing embedding model...")
embedding_model = EmbeddingModel(model_name=Config.EMBEDDING_MODEL)

print("🔄 Initializing vector store...")
vector_store = VectorStore(persist_directory=Config.VECTOR_STORE_PATH)

print("🔄 Initializing agents...")
q_agent = QueryAgent(llm)
a_agent = AnswerAgent(llm)
rag_engine = RAGEngine(embedding_model, vector_store)
controller = AgentController(q_agent, a_agent, rag_engine)

def run_async(coro):
    """Helper function to run async code in Flask"""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)

@app.route('/')
def index():
    try:
        return render_template('index.html')
    except Exception as e:
        return f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>RAG Multi-Agent Hackathon</title>
            <style>
                body {{ 
                    font-family: Arial, sans-serif; 
                    margin: 40px; 
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    text-align: center;
                    height: 100vh;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                }}
                .container {{
                    background: white;
                    color: #333;
                    padding: 40px;
                    border-radius: 10px;
                    box-shadow: 0 10px 40px rgba(0,0,0,0.2);
                    max-width: 600px;
                }}
                h1 {{ color: #667eea; }}
                .error {{ color: #f44336; margin-top: 20px; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>🤖 RAG Multi-Agent Hackathon</h1>
                <p>Server is running successfully!</p>
                <p>LLM Backend: <strong>{llm.backend}</strong></p>
                <p>Embedding Model: <strong>{embedding_model.model_name}</strong></p>
                <p>Vector Store: <strong>Ready ({vector_store.count()} documents)</strong></p>
                <div class="error">
                    <p>⚠️ Template error: {str(e)}</p>
                    <p>But don't worry! The API endpoints are working.</p>
                </div>
                <p style="margin-top: 30px;">
                    <a href="/api/health" style="background: #667eea; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px;">Check Health Status</a>
                </p>
            </div>
        </body>
        </html>
        """

@app.route('/api/query', methods=['POST'])
def process_query():
    data = request.json
    query = data.get('query')
    
    if not query:
        return jsonify({'error': 'No query provided'}), 400
    
    try:
        result = run_async(controller.process_query(query))
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'llm_backend': llm.backend,
        'llm_model': getattr(llm, 'model_name', 'mock'),
        'embedding_model': embedding_model.model_name,
        'embedding_backend': embedding_model.backend,
        'vector_store': {
            'initialized': True,
            'document_count': vector_store.count()
        },
        'config': {
            'debug': Config.DEBUG,
            'host': Config.HOST,
            'port': Config.PORT
        }
    })

@app.route('/api/documents', methods=['POST'])
def add_documents():
    """Add documents to the vector store"""
    try:
        data = request.json
        documents = data.get('documents', [])
        
        if not documents:
            return jsonify({'error': 'No documents provided'}), 400
        
        rag_engine.add_documents(documents)
        
        return jsonify({
            'status': 'success',
            'message': f'Added {len(documents)} documents',
            'total_documents': vector_store.count()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/documents', methods=['GET'])
def get_document_count():
    """Get document count"""
    return jsonify({
        'total_documents': vector_store.count()
    })

if __name__ == '__main__':
    print(f"\n🚀 Server starting at http://{Config.HOST}:{Config.PORT}")
    print(f"📚 Vector store contains {vector_store.count()} documents")
    print(f"🤖 LLM backend: {llm.backend}")
    print(f"🔧 Debug mode: {Config.DEBUG}\n")
    app.run(debug=Config.DEBUG, host=Config.HOST, port=Config.PORT)
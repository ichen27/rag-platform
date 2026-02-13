from flask import Flask, request, jsonify, render_template, send_from_directory, Response
from flask_cors import CORS
from datetime import datetime
import os
import logging
import threading

# Import our enhanced RAG system with conversation memory
from rag_system import EnhancedRAGSystem

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Get the path to the frontend directory
frontend_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'frontend')

app = Flask(__name__, static_folder=frontend_dir, static_url_path='')
CORS(app)

# Global variable to track enhanced RAG system
enhanced_rag = None
rag_initialized = False
rag_initialization_error = None

def load_enhanced_rag_async():
    """Load enhanced RAG system in background thread with conversation memory"""
    global enhanced_rag, rag_initialized, rag_initialization_error
    
    try:
        logger.info("Loading Enhanced SkillPulse RAG System with 20-turn memory...")
        
        # Load enhanced RAG system with conversation memory
        enhanced_rag = EnhancedRAGSystem(load_only=True)
        
        rag_initialized = True
        rag_initialization_error = None
        logger.info("Enhanced RAG system loaded successfully!")
        logger.info("Features: 20-turn conversation memory, SkillPulse branding, professional prompts")
            
    except Exception as e:
        rag_initialization_error = f"Enhanced RAG loading error: {str(e)}"
        logger.error(f"❌ Enhanced RAG system loading failed: {e}")

# Start enhanced RAG loading in background
rag_thread = threading.Thread(target=load_enhanced_rag_async, daemon=True)
rag_thread.start()

@app.route('/')
def index():
    """Serve the main application"""
    return send_from_directory(frontend_dir, 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    """Serve static files (CSS, JS, images, etc.)"""
    # Handle API routes first (don't serve them as static files)
    if path.startswith('api/'):
        return jsonify({'error': 'API endpoint not found'}), 404
    
    return send_from_directory(frontend_dir, path)

@app.route('/api/chat', methods=['POST'])
def chat():
    """Enhanced chat endpoint with conversation memory"""
    try:
        data = request.get_json()
        if not data or 'message' not in data:
            return jsonify({'error': 'Please provide a message'}), 400
        
        user_message = data['message'].strip()
        if not user_message:
            return jsonify({'error': 'Please provide a non-empty message'}), 400
        
        # Check if enhanced RAG system is ready
        if not rag_initialized or not enhanced_rag:
            if rag_initialization_error:
                return jsonify({
                    'response': f"I'm sorry, the enhanced knowledge system needs to be initialized first. Please run the initialization script and restart the server.",
                    'timestamp': datetime.now().isoformat(),
                    'error': 'rag_not_initialized',
                    'initialization_hint': 'Run: python src/backend/initialize_txt_rag_database.py'
                }), 200
            else:
                return jsonify({
                    'response': "I'm loading my enhanced knowledge base with conversation memory. Please wait a moment and try again.",
                    'timestamp': datetime.now().isoformat(),
                    'status': 'loading'
                }), 200
        
        # Get answer from enhanced RAG system (with conversation memory)
        logger.info(f"Processing question with conversation context: {user_message}")
        result = enhanced_rag.query(user_message)
        
        # Prepare response
        response_data = {
            'response': result.get('answer', 'I apologize, but I was unable to generate a response.'),
            'timestamp': datetime.now().isoformat(),
            'memory_status': 'Enhanced with 20-turn conversation memory'
        }
        
        # Add source information if available
        if 'sources' in result and result['sources']:
            response_data['sources'] = result['sources']
            response_data['source_count'] = result.get('source_count', len(result['sources']))
        
        # Add conversation context info
        if hasattr(enhanced_rag, 'memory') and enhanced_rag.memory:
            try:
                memory_messages = enhanced_rag.memory.chat_memory.messages
                response_data['conversation_turns'] = len(memory_messages) // 2  # Each turn has human + AI message
                response_data['memory_active'] = True
            except:
                response_data['memory_active'] = False
        
        # Add error information if present
        if 'error' in result:
            response_data['error'] = result['error']
            logger.warning(f"Enhanced RAG query error: {result['error']}")
        
        logger.info(f"Enhanced response generated successfully with conversation context")
        return jsonify(response_data)
        
    except Exception as e:
        logger.error(f"Enhanced chat endpoint error: {e}")
        return jsonify({
            'error': f'Server error: {str(e)}',
            'response': 'I apologize, but I encountered an error processing your request. Please try again later.',
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/api/chat/clear-memory', methods=['POST'])
def clear_conversation_memory():
    """Clear conversation memory - new endpoint for enhanced system"""
    try:
        if enhanced_rag and hasattr(enhanced_rag, 'clear_memory'):
            enhanced_rag.clear_memory()
            logger.info("Conversation memory cleared")
            return jsonify({
                'message': 'Conversation memory cleared successfully',
                'timestamp': datetime.now().isoformat()
            })
        else:
            return jsonify({
                'error': 'Memory clearing not available',
                'timestamp': datetime.now().isoformat()
            }), 400
            
    except Exception as e:
        logger.error(f"Memory clearing error: {e}")
        return jsonify({
            'error': f'Memory clearing failed: {str(e)}',
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Enhanced health check endpoint"""
    # Get enhanced RAG system status
    if rag_initialized and enhanced_rag:
        rag_status = {
            'ready': True,
            'type': 'Enhanced SkillPulse RAG System',
            'features': [
                '20-turn conversation memory',
                'SkillPulse branded prompts',
                'Professional customer service tone',
                'Anti-hallucination safeguards'
            ],
            'memory_active': hasattr(enhanced_rag, 'memory') and enhanced_rag.memory is not None
        }
        
        # Add conversation context info
        if hasattr(enhanced_rag, 'memory') and enhanced_rag.memory:
            try:
                memory_messages = enhanced_rag.memory.chat_memory.messages
                rag_status['conversation_turns'] = len(memory_messages) // 2
                rag_status['memory_window_size'] = 20
            except:
                rag_status['conversation_turns'] = 0
    else:
        rag_status = {
            'ready': False, 
            'error': rag_initialization_error or 'Enhanced system not loaded',
            'type': 'Enhanced SkillPulse RAG System'
        }
    
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'version': '2.0.0 - Enhanced with Memory',
        'frontend_dir': frontend_dir,
        'rag_system': {
            'initialized': rag_initialized,
            'status': rag_status,
            'error': rag_initialization_error
        }
    })

@app.route('/api/rag/status', methods=['GET'])
def rag_status():
    """Get detailed enhanced RAG system status"""
    try:
        if not rag_initialized or not enhanced_rag:
            return jsonify({
                'ready': False,
                'initialized': False,
                'error': rag_initialization_error or 'Enhanced system not loaded',
                'timestamp': datetime.now().isoformat(),
                'initialization_hint': 'Run: python src/backend/initialize_rag_database.py'
            })
        
        # Enhanced status information
        status = {
            'ready': True,
            'initialized': True,
            'type': 'Enhanced SkillPulse RAG System',
            'version': '2.0.0',
            'features': {
                'conversation_memory': True,
                'memory_window_size': 20,
                'custom_prompts': True,
                'skillpulse_branding': True,
                'anti_hallucination': True
            },
            'timestamp': datetime.now().isoformat()
        }
        
        # Add memory status
        if hasattr(enhanced_rag, 'memory') and enhanced_rag.memory:
            try:
                memory_messages = enhanced_rag.memory.chat_memory.messages
                status['memory_status'] = {
                    'active': True,
                    'conversation_turns': len(memory_messages) // 2,
                    'total_messages': len(memory_messages),
                    'max_turns': 20
                }
            except Exception as e:
                status['memory_status'] = {
                    'active': False,
                    'error': str(e)
                }
        
        return jsonify(status)
        
    except Exception as e:
        return jsonify({
            'ready': False,
            'error': f'Enhanced status check failed: {str(e)}',
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/api/rag/reload', methods=['POST'])
def reload_rag():
    """Reload the enhanced RAG system"""
    global rag_initialized, rag_initialization_error, enhanced_rag
    
    try:
        logger.info("Reloading Enhanced RAG system...")
        
        # Reset status
        rag_initialized = False
        rag_initialization_error = None
        enhanced_rag = None
        
        # Start reloading in background
        rag_thread = threading.Thread(target=load_enhanced_rag_async, daemon=True)
        rag_thread.start()
        
        return jsonify({
            'message': 'Enhanced RAG system reload started',
            'timestamp': datetime.now().isoformat(),
            'features': 'Will reload with 20-turn memory and SkillPulse branding'
        })
        
    except Exception as e:
        logger.error(f"Enhanced reload failed: {e}")
        return jsonify({
            'error': f'Enhanced reload failed: {str(e)}',
            'timestamp': datetime.now().isoformat()
        }), 500

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({'error': 'Not found'}), 404

@app.errorhandler(500)
def server_error(error):
    """Handle 500 errors"""
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Ensure the server runs in debug mode for development
    print(f"Starting Enhanced Flask server with SkillPulse RAG System...")
    print(f"Serving frontend from: {frontend_dir}")
    print(f"Access at: http://localhost:5001")
    print(f"Enhanced Chat API: http://localhost:5001/api/chat")
    print(f"Clear Memory API: http://localhost:5001/api/chat/clear-memory")
    print(f"RAG status: http://localhost:5001/api/rag/status")
    print(f"RAG reload: http://localhost:5001/api/rag/reload")
    print(f"Health check: http://localhost:5001/api/health")
    print()
    print(f"Enhanced Features:")
    print(f"   - 20-turn conversation memory")
    print(f"   - SkillPulse branded prompts")
    print(f"   - Professional customer service tone")
    print(f"   - Anti-hallucination safeguards")
    print()
    print(f"Enhanced RAG system will load existing database in the background...")
    print(f"If no database exists, run: python src/backend/initialize_txt_rag_database.py")
    app.run(debug=True, host='0.0.0.0', port=5001)

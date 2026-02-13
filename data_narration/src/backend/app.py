from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from datetime import datetime
import re
import random
import os
import logging
import threading
from pathlib import Path
import json

from dotenv import load_dotenv
from openai import OpenAI

# Import our RAG system
from rag_system import (
    load_rag_system,
    get_answer,
    get_system_status,
    get_analytics_answer,
    get_lowest_skills_from_analytics,
    get_coaching_snippets_for_skills,
)
from rag_system import rag_system

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Resolve important directories
BASE_DIR = Path(__file__).resolve().parent.parent
frontend_dir = BASE_DIR / 'frontend'

# Prefer lowercase 'analytics' (matches repo), but tolerate 'Analytics' for macOS users
_analytics_candidates = [
    BASE_DIR.parent / 'analytics',
    BASE_DIR.parent / 'Analytics',
]
analytics_dir = next((p for p in _analytics_candidates if p.exists()), _analytics_candidates[0])

app = Flask(__name__, static_folder=str(frontend_dir), static_url_path='')
CORS(app)

# Global init flags
rag_initialized = False
rag_initialization_error = None

# OpenAI setup
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
openai_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# Default image placeholder for narration
HARDCODED_IMAGE_BASE64 = "..."


def _load_course_catalog_text(docs_dir: Path) -> str:
    """Load the organized course list text to constrain LLM course suggestions."""
    try:
        path = docs_dir / 'organized_course_list.txt'
        if not path.exists():
            return ""
        text = path.read_text(encoding='utf-8')
        # Keep a compacted version to fit in prompt context window
        # Retain section headers and numbered items
        lines = [ln.rstrip() for ln in text.splitlines()]
        # Remove empty lines beyond single spacing
        compact: list[str] = []
        prev_blank = False
        for ln in lines:
            if ln.strip():
                compact.append(ln)
                prev_blank = False
            else:
                if not prev_blank:
                    compact.append("")
                prev_blank = True
        return "\n".join(compact)
    except Exception:
        return ""


def _extract_course_titles(catalog_text: str) -> list[str]:
    """Extract exact course titles from catalog text (numbered list items)."""
    import re
    titles: list[str] = []
    for ln in catalog_text.splitlines():
        # Matches: '1. Course Title – ...' OR '1. Course Title - ...' OR '1. Course Title'
        m = re.match(r"^\s*\d+\.\s+([^–\-]+)", ln)
        if m:
            titles.append(m.group(1).strip())
    return titles


# Preload course catalog for prompt constraints
docs_dir = BASE_DIR.parent / 'docs'
COURSE_CATALOG_TEXT = _load_course_catalog_text(docs_dir)
COURSE_TITLES = _extract_course_titles(COURSE_CATALOG_TEXT) if COURSE_CATALOG_TEXT else []


def load_rag_async():
    """Load RAG system in background thread (fast loading)"""
    global rag_initialized, rag_initialization_error
    try:
        logger.info("Loading Data Narration RAG system...")
        success = load_rag_system()
        if success:
            rag_initialized = True
            logger.info("RAG system loaded successfully!")
        else:
            rag_initialization_error = (
                "No existing database found. Initialize with: "
                "python src/backend/initialize_txt_rag_database.py"
            )
            logger.error("RAG system loading failed - no existing database")
    except Exception as e:
        rag_initialization_error = f"RAG loading error: {str(e)}"
        logger.error(f"RAG system loading failed: {e}")


# Start RAG loading in background
rag_thread = threading.Thread(target=load_rag_async, daemon=True)
rag_thread.start()


@app.route('/')
def index():
    return send_from_directory(str(frontend_dir), 'index.html')


@app.route('/<path:path>')
def serve_static(path):
    if path.startswith('api/'):
        return jsonify({'error': 'API endpoint not found'}), 404
    # Serve analytics if requested via static path
    if path.startswith('analytics/'):
        filename = path[len('analytics/'):]
        return send_from_directory(str(analytics_dir), filename)
    return send_from_directory(str(frontend_dir), path)


@app.after_request
def add_no_cache_headers(response):
    """Prevent aggressive browser caching during development so updated JS/CSS load."""
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response


@app.route('/analytics/<path:filename>')
def serve_analytics(filename: str):
    """Serve analytics images from data_narration/Analytics"""
    return send_from_directory(str(analytics_dir), filename)


@app.route('/api/health', methods=['GET'])
def health_check():
    rag_status = get_system_status() if rag_initialized else {
        'ready': False,
        'error': rag_initialization_error or 'Not loaded'
    }
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0',
        'frontend_dir': str(frontend_dir),
        'analytics_dir': str(analytics_dir),
        'rag_system': {
            'initialized': rag_initialized,
            'status': rag_status,
            'error': rag_initialization_error
        }
    })


@app.route('/api/narrate', methods=['POST'])
def narrate():
    """Generate a brief narration of the provided analytics image via OpenAI."""
    try:
        payload = request.get_json(silent=True) or {}
        image_base64 = payload.get('image_base64') or HARDCODED_IMAGE_BASE64

        global openai_client
        if openai_client is None:
            load_dotenv()
            key = os.getenv("OPENAI_API_KEY")
            if not key:
                return jsonify({'error': 'Missing OPENAI_API_KEY'}), 500
            openai_client = OpenAI(api_key=key)

        messages = [
            {
                'role': 'system',
                'content': (
                    "You are an interview training expert. Your responsibility is to evaluate the performance of each skill chart based on a trainee's test data. "
                    "For skills scoring above 80 points, you should give brief praise and redirect to other skills. For skills scoring between 41 and 80 points, offer supportive suggestions to refine performance further. "
                    "For low scores, provide direct prompts that highlight the issue, explain its impact, and suggest a concrete action"
                )
            },
            {'role': 'user', 'content': f"[chart]{image_base64}"}
        ]
        response = openai_client.chat.completions.create(
            model='gpt-4o-mini',
            messages=messages,
            max_tokens=500,
            temperature=0.7,
        )
        answer = response.choices[0].message.content
        return jsonify({'response': answer, 'timestamp': datetime.utcnow().isoformat()})
    except Exception as e:
        return jsonify({'error': f'OpenAI API Fail: {str(e)}'}), 500


@app.route('/api/rag/status', methods=['GET'])
def rag_status():
    try:
        if not rag_initialized:
            return jsonify({
                'ready': False,
                'initialized': False,
                'error': rag_initialization_error or 'System not loaded',
                'timestamp': datetime.now().isoformat(),
                'initialization_hint': 'Run: python src/backend/initialize_txt_rag_database.py'
            })
        status = get_system_status()
        status['timestamp'] = datetime.now().isoformat()
        return jsonify(status)
    except Exception as e:
        return jsonify({'ready': False, 'error': f'Status check failed: {str(e)}'}), 500


@app.route('/api/focus-of-the-day', methods=['POST'])
def focus_of_the_day():
    """Generate Focus of the Day coaching card via RAG."""
    try:
        if not rag_initialized:
            if rag_initialization_error:
                return jsonify({
                    'error': 'rag_not_initialized',
                    'message': 'Knowledge system not initialized',
                    'initialization_hint': 'Run: python src/backend/initialize_txt_rag_database.py'
                }), 200
            else:
                return jsonify({'status': 'loading', 'message': 'Loading knowledge base...'}), 200

        payload = request.get_json(silent=True) or {}
        user_metrics = payload.get('user_metrics')  # optional dict
        preferences = payload.get('preferences')  # optional dict

        # List available analytics images to surface in UI
        images = []
        try:
            if analytics_dir.exists():
                for name in sorted(os.listdir(analytics_dir)):
                    if name.lower().endswith(('.png', '.jpg', '.jpeg', '.gif')):
                        images.append(f"/analytics/{name}")
        except Exception:
            pass

        # Build instruction asking the RAG LLM to produce strict JSON
        metrics_text = json.dumps(user_metrics) if user_metrics else '{}'
        prefs_text = json.dumps(preferences) if preferences else '{}'
        image_list_text = "\n".join(Path(p).name for p in images) if images else ""

        # Build a strict prompt that:
        # - Injects full course catalog
        # - Grounds analysis in analytics-only retrieval
        # - Constrains roadmap courses to the catalog
        allowed_courses_text = "\n".join(COURSE_TITLES) if COURSE_TITLES else ""

        # Extract full skill ranking and practice stats via vision
        skills_text = ""
        ranking_lines: list[str] = []
        practice_lines: list[str] = []
        order_list: list[str] = []
        ps: dict = {}
        try:
            if rag_system:
                sr = rag_system.extract_skills_ranking(str(analytics_dir))
                skills = sr.get('skills') or []
                order = sr.get('strongest_to_weakest') or []
                if order:
                    order_list = list(order)
                    ranking_lines.append("Strongest→Weakest: " + ", ".join(order))
                if skills:
                    for s in skills:
                        name = s.get('name')
                        score = s.get('score')
                        rank = s.get('rank')
                        if name:
                            ranking_lines.append(f"- {name}: score={score if score is not None else 'null'}, rank={rank if rank is not None else 'null'}")
            if rag_system:
                ps = rag_system.extract_practice_stats(str(analytics_dir))
                if ps:
                    practice_lines.append("Practice (recent): " + ", ".join(
                        f"{k}={ps.get(k)}" for k in ["practice_sessions", "practice_minutes", "meetings", "window_days"] if k in ps
                    ))
        except Exception:
            pass
        extracted_ranking = "\n".join(ranking_lines) if ranking_lines else ""
        practice_text = "\n".join(practice_lines) if practice_lines else ""
        # Compute explicit Top 2 and Bottom 2 lists for the prompt
        top_two = order_list[:2] if len(order_list) >= 2 else order_list
        bottom_two = order_list[-2:] if len(order_list) >= 2 else order_list
        # Pull coaching snippets for bottom skills if we have an order
        lowest_skills = bottom_two if bottom_two else []
        coaching_snippets = get_coaching_snippets_for_skills(lowest_skills, per_skill_k=2) if lowest_skills else {}
        snippet_lines: list[str] = []
        for sk, arr in coaching_snippets.items():
            for a in arr:
                snippet_lines.append(f"[{sk}] {a}")
        snippets_text = "\n".join(snippet_lines)
        question = (
            "You are a daily communication coach. Your role is to be friendly and to provide users with a clear, actionable plan for improvement and motivate them to take immediate steps forward."
            " Use the Coaching Guide excerpts below as your starting point and helpful reference. Prioritize advice consistent with the guide and the user's analytics,"
            " but you are not strictly limited to the guide; you may add pragmatic, widely accepted best practices when helpful. Do not contradict the guide."
            " If specific signals are missing in analytics, don't mention it"
            " Look at skills analysis: top skills and bottom skills. Top skills are user's strongest skills and bottom skills are the user's weakest skills."
            " Respond with STRICT JSON containing EXACTLY these keys: overview, key_takeaway, motivational_nudge, recommendations, daily_drill, roadmap."
            "\n\n"
            "- overview: 3-5 sentences of in-depth, personalized coaching analysis from analytics."
            " Compliment the exact Top 2 skills (from ANALYTICS TOP 2) as strengths, and focus improvement on the exact Bottom 2 skills (from ANALYTICS BOTTOM 2)."
            " Incorporate practice stats when relevant."
            "\n- key_takeaway: 1-2 concise sentences summarizing what the user should focus on for today."
            "\n- motivational_nudge: a famous motivational quote or line — creative, warm, and encouraging."
            "\n- recommendations: an array of concrete, accurate, personalized suggestions (actionable steps) based on analytics and internal documents."
            "\n- roadmap: an array of 3-5 course items (MUST BE IN COURSE LIST) the user should take to improve a skill they are lacking. I want it to be ranked in order from weakest to stronger. (use this example format: Improve your empathy by pitching a product). If the course you are referencing is not in the course list, do not use it. Find a course that is in the course list"
            "\n\n"
            "Formatting rules:"
            "\n• Do NOT wrap JSON in code fences."
            "\n• Do NOT include any text outside of the JSON."
            "\n• Ground your analysis primarily in the provided analytics and use the Coaching Guide to inform tactics; add practical tips only when aligned."
            "\n• If analytics evidence is insufficient for a claim, avoid the claim."
            "\n• Keep language concise, clear, and action-oriented."
            "\n\n"
            f"User metrics (optional JSON): {metrics_text}\n"
            f"User preferences (optional JSON): {prefs_text}\n"
            f"Available analytics images (filenames for UI reference only):\n{image_list_text}\n"
            + ("\nCOACHING GUIDE (excerpts from coaching.txt):\n" + snippets_text + "\n" if snippets_text else "")
            + ("\nALLOWED COURSES (do not invent new ones):\n" + COURSE_CATALOG_TEXT + "\n" if COURSE_CATALOG_TEXT else "")
            + ("\nEXTRACTED SKILL RANKING (from analytics image):\n" + extracted_ranking + "\n" if extracted_ranking else "")
            + ("\nANALYTICS TOP 2 (strongest; reference exactly): " + ", ".join(top_two) + "\n" if top_two else "")
            + ("\nANALYTICS BOTTOM 2 (weakest; reference exactly): " + ", ".join(bottom_two) + "\n" if bottom_two else "")
            + ("\nPRACTICE STATS (from activity image):\n" + practice_text + "\n" if practice_text else "")
        )

        # Use coaching-only retrieval; analytics evidence is injected via lowest skills and snippets
        from rag_system import get_coaching_answer  # local import to avoid circular at top
        result = get_coaching_answer(question)
        if 'error' in result and result.get('source_count', 0) == 0:
            # Fallback to general answer if needed
            result = get_answer(question)
        answer_text = result.get('answer', '')

        # Helper: extract JSON from code fences or text if needed
        def extract_json(text: str) -> str:
            if not text:
                return text
            stripped = text.strip()
            # Remove common triple backtick fences with or without json
            if stripped.startswith('```') and stripped.endswith('```'):
                inner = stripped.strip('`')
                parts = inner.split('\n', 1)
                if len(parts) == 2 and parts[0].lower() in ('json', 'javascript'):
                    return parts[1].strip()
                return parts[-1].strip()
            # Try to find first { ... } span
            if '{' in stripped and '}' in stripped:
                try:
                    s = stripped[stripped.find('{'): stripped.rfind('}') + 1]
                    json.loads(s)  # validate
                    return s
                except Exception:
                    return stripped
            return stripped

        answer_text = extract_json(answer_text)

        # Try to parse JSON answer; if it fails, wrap as text fields
        overview = ""
        key_takeaway = ""
        motivational = ""
        recommendations = []
        daily_drill = ""
        try:
            parsed = json.loads(answer_text)
            overview = parsed.get('overview', '')
            key_takeaway = parsed.get('key_takeaway', '')
            motivational = parsed.get('motivational_nudge', '')
            recommendations = parsed.get('recommendations', [])
            daily_drill = parsed.get('daily_drill', '')
            roadmap = parsed.get('roadmap', [])
            # If multiple alternative nudges are provided, pick a rotating one for variety
            try:
                options = parsed.get('motivational_nudge_options') or []
                if isinstance(options, list) and options:
                    idx = datetime.now().minute % len(options)
                    motivational = options[idx]
            except Exception:
                pass
            # Enforce overview/key_takeaway to reference exact Top 2 and Bottom 2 if available
            try:
                if order_list:
                    top_two = order_list[:2] if len(order_list) >= 2 else order_list
                    bottom_two = order_list[-2:] if len(order_list) >= 2 else order_list
                    def contains_all(text: str, items: list[str]) -> bool:
                        t = (text or "").lower()
                        return all((it or "").lower() in t for it in items)
                    needs_fix = not contains_all(overview, top_two) or not contains_all(overview, bottom_two)
                    if needs_fix:
                        practiced = ""
                        if isinstance(ps, dict):
                            mins = ps.get('practice_minutes')
                            if mins is not None:
                                practiced = f" You have practiced {mins} minutes recently."
                        overview = (
                            f"Your top skills are {top_two[0]} and {top_two[1]}. "
                            f"Your weakest skills are {bottom_two[0]} and {bottom_two[1]}."
                            + practiced +
                            " Focus on targeted drills to strengthen your weakest areas while leveraging your strengths."
                        )
                    if not contains_all(key_takeaway, bottom_two):
                        key_takeaway = (
                            f"Prioritize improving {bottom_two[0]} and {bottom_two[1]} today to raise overall impact."
                        )
            except Exception:
                pass
        except Exception:
            # Fallback: use the raw text as overview
            overview = answer_text or "Here's your focus for today based on our guidance."
            roadmap = []

        response = {
            'overview': overview,
            'key_takeaway': key_takeaway,
            'motivational_nudge': motivational,
            'recommendations': recommendations,
            'daily_drill': daily_drill,
            'roadmap': roadmap,
            'analytics_images': images,
            'timestamp': datetime.now().isoformat(),
            'sources': result.get('sources', []),
            'source_count': result.get('source_count', 0)
        }
        if 'error' in result:
            response['rag_error'] = result['error']
        return jsonify(response)
    except Exception as e:
        logger.error(f"focus-of-the-day error: {e}")
        return jsonify({'error': f'Server error: {str(e)}'}), 500


@app.route('/api/rag/reload', methods=['POST'])
def reload_rag():
    global rag_initialized, rag_initialization_error
    try:
        logger.info("Reloading RAG system...")
        rag_initialized = False
        rag_initialization_error = None
        thread = threading.Thread(target=load_rag_async, daemon=True)
        thread.start()
        return jsonify({'message': 'RAG reload started', 'timestamp': datetime.now().isoformat()})
    except Exception as e:
        logger.error(f"Reload failed: {e}")
        return jsonify({'error': f'Reload failed: {str(e)}'}), 500


@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Not found'}), 404


@app.errorhandler(500)
def server_error(error):
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    print("Starting Data Narration Flask server...")
    print(f"Serving frontend from: {frontend_dir}")
    print(f"Analytics served from: {analytics_dir}")
    print("Access at: http://localhost:5010")
    print("Focus API: http://localhost:5010/api/focus-of-the-day")
    print("Narrate API: http://localhost:5010/api/narrate")
    print("Health: http://localhost:5010/api/health")
    app.run(debug=True, host='0.0.0.0', port=5010)

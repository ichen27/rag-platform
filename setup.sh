# Setup Instructions:


# 1:
# If you dont have uv, install it with: curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv
source .venv/bin/activate # run this each time you start a new terminal
uv pip install -r requirements.txt

# 2:
# Create an .env file with the following content:
# OPENAI_API_KEY=your_openai_api_key

# 3:
# Run the app with:
uv run python3 data_narration/src/backend/initialize_txt_rag_database.py

# 4:
# Run the frontend with:
uv run python3 faq_chatbot/src/backend/initialize_txt_rag_database.py


# 5:
# Run the chatbot with:
#uv run python3 faq_chatbot/src/backend/app.py

# Run the Narration with:
#uv run python3 data_narration/src/backend/app.py
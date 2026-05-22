# Cinematch

Cinematch is a movie recommendation system that combines collaborative filtering, semantic movie search, intent routing, and a chat-based interface. It uses the MovieLens 100K dataset to train a matrix factorization model, then exposes the system through a FastAPI backend and a React + Vite frontend.

## What This Project Does

- Recommends movies for a specific user based on their rating history.
- Answers questions like "Should user 12 watch Toy Story?"
- Suggests personalized movies based on mood, genre, or occasion.
- Searches movies by title, genre, or natural-language query.
- Shows user profile information such as age, occupation, liked movies, and preferred genres.
- Runs both as a command-line chatbot and as a web app.

## Tech Stack

Cinematch uses Python, FastAPI, Uvicorn for the backend flow, employing GROQ LLM models wherever needed. The frontend is build using React.

### Data and ML

- MovieLens 100K dataset
- Collaborative filtering with matrix factorization
- MSE training for calibrated rating prediction
- BPR fine-tuning for ranking quality
- TF-IDF based semantic search built with NumPy

## How It Works

### 1. Data loading

The project downloads and reads the MovieLens 100K dataset from GroupLens. It loads:

- `u.data` for ratings
- `u.item` for movie metadata and genres
- `u.user` for user demographics

### 2. Training the recommender

The core recommender is a matrix factorization model in `model.py`.

- First it trains with MSE to produce calibrated 1 to 5 star predictions.
- Then it fine-tunes with BPR to improve ranking metrics such as Hit Rate and NDCG.
- The final model keeps the MSE parameters for rating predictions and uses the BPR parameters for ranking.

### 3. Search and context building

The `rag_pipeline.py` module builds a lightweight TF-IDF search index over movie titles, genres, and release years.

- This supports queries such as "funny 90s movie" or "movies like The Matrix".
- The chatbot uses that search index to build richer prompts for the LLM.

### 4. Intent routing

The `intent_router.py` module uses Groq to classify each user message into one of these intents:

- `specific_recommendation`
- `personalized_recommendation`
- `movie_search`
- `user_profile`
- `general`

If the LLM classifier fails, it falls back to regex-based extraction.

### 5. Chat responses

The `chatbot.py` module combines:

- the user intent
- the rating model
- user profile information
- movie search results
- short conversation memory

It then sends a structured prompt to Groq so the reply can explain recommendations in natural language.

### 6. Web API

The `api.py` module wraps the same pipeline in FastAPI.

- It trains the model on startup.
- It creates sessions for chat history.
- It exposes endpoints for chat, session management, and health checks.

### 7. Frontend

The React frontend provides the chat UI.

- `Sidebar.jsx` handles session navigation.
- `ChatArea.jsx` renders the conversation.
- `MessageBubble.jsx` renders individual messages.
- `WelcomeScreen.jsx` shows the empty state.
- `api.js` connects the UI to the FastAPI backend.

## Project Structure

```text
Project/
	api.py                FastAPI backend and chat endpoints
	chatbot.py            Groq-powered conversational recommender
	config.py             Central configuration and environment variables
	data_loader.py        MovieLens dataset loading and split logic
	evaluation.py         NDCG@K and Hit Rate@K evaluation
	intent_router.py      Intent classification and entity extraction
	main.py               Command-line entry point for training + chatbot
	model.py              Matrix factorization recommender model
	rag_pipeline.py       TF-IDF search index for movie lookup
	utils.py              Movie, user, and recommendation helper functions
	requirements.txt      Python dependencies
	frontend/             React + Vite UI
	ml-100k/              MovieLens 100K dataset files
```

## Files Used In The System

- `main.py` runs the full pipeline from the command line.
- `api.py` exposes the backend over HTTP.
- `config.py` stores dataset paths, model parameters, and the Groq model name.
- `data_loader.py` downloads and prepares the dataset.
- `model.py` trains and scores the recommender.
- `evaluation.py` reports ranking metrics.
- `rag_pipeline.py` builds semantic search over movie metadata.
- `intent_router.py` classifies user messages and extracts entities.
- `chatbot.py` creates the final assistant reply.
- `utils.py` formats user profiles and top recommendations.
- `frontend/src/api.js` calls the backend from the browser.
- `frontend/src/components/*` contains the UI pieces.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Ishaaann/Cinematch.git
cd Cinematch
```

### 2. Create a Python environment

Use your preferred Python environment manager, then install the backend dependencies.

```bash
pip install -r requirements.txt
```

### 3. Set environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

The project loads `.env` automatically through `python-dotenv`.

### 4. Install frontend dependencies

```bash
cd frontend
npm install
```

## Running The Project

Simply run 
```
./start.bat
```
in your terminal.

## API Endpoints

- `POST /api/chat` sends a message and receives a reply.
- `POST /api/sessions/new` creates a new chat session.
- `GET /api/sessions` lists existing sessions.
- `GET /api/history/{session_id}` returns the message history for a session.
- `DELETE /api/history/{session_id}` deletes a session.
- `GET /api/health` returns readiness plus evaluation metrics.

## Dependencies Used

### Python packages

- `fastapi`
- `uvicorn[standard]`
- `groq`
- `numpy`
- `pandas`
- `python-dotenv`

### Frontend packages

- `react`
- `react-dom`
- `react-markdown`
- `vite`
- `@vitejs/plugin-react`
- `eslint`
- `eslint-plugin-react-hooks`
- `eslint-plugin-react-refresh`
- `globals`
- `@eslint/js`
- `@types/react`
- `@types/react-dom`

## Model Details

- Collaborative filtering uses matrix factorization with user and item embeddings.
- The model predicts calibrated ratings on a 1 to 5 scale.
- Ranking is improved with Bayesian Personalized Ranking.
- Evaluation uses leave-one-out testing with NDCG@10 and Hit Rate@10.

## Search Details

The semantic search system is intentionally lightweight.

- It does not use FAISS.
- It does not use scikit-learn.
- It does not use LangChain.
- It uses a pure NumPy TF-IDF implementation for movie retrieval.

## Environment Variables

- `GROQ_API_KEY` required for chatbot and intent routing.



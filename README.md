# GemAgent AI — Smart Gemstone Identifier & Market Evaluator

GemAgent AI is a high-end agentic AI web application built with Streamlit, Python, LangChain, Groq, OpenRouter, and ChromaDB vector RAG. It uses a dual-agent workflow and Mohs Hardness Reflection Testing to identify gemstones, evaluate market pricing in USD & LKR, and eliminate look-alike substitutes.

## Features
- **Sleek Dark Mode Design**: Dark theme (`#0E1117` background, `#10B981` Emerald primary accent) with glassmorphism cards, metric badges, and callouts.
- **Agent 1 (Physical Identifier)**: Analyzes physical parameters (Mohs Hardness, Carat Weight, Cut/Shape, Primary/Secondary Colors, Refractive Index, Clarity) to output a structured Pydantic `IdentificationPayload`. Powered by Groq `llama-3.1-8b-instant` with deterministic gemological fallback.
- **Agent 2 (Market Valuation & Reflection)**: Queries ChromaDB RAG vector corpus (Sri Lanka NGJA regulations & market price benchmarks) and evaluates pricing in USD and LKR (1 USD = 300 LKR). Powered by OpenRouter `anthropic/claude-3.5-sonnet`.
- **Mohs Hardness Reflection Pattern**: Evaluates physical constraints (especially Mohs Hardness) to rule out optical look-alikes (e.g. Sapphire Mohs 9.0 vs Tanzanite 6.5-7.0 & Blue Topaz 8.0).
- **Export Valuation Report**: Downloadable markdown valuation report.

## Setup Instructions

1. **Create & Activate Virtual Environment**:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API Keys (Optional for live LLM inference)**:
   Add your keys in `.streamlit/secrets.toml`:
   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   OPENROUTER_API_KEY = "your_openrouter_api_key"
   ```
   *(Note: The app contains a built-in gemological engine fallback so it runs fully even without API keys!)*

4. **Run Streamlit Application**:
   ```bash
   streamlit run app.py
   ```
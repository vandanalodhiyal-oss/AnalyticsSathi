# 📊 AnalyticsSathi — AI Data Analyst Mentor

**AnalyticsSathi** is a sleek, dark-mode SaaS AI Data Analyst copilot built with **Streamlit**, **DuckDB**, **Plotly**, and **Google Gemini**. Designed to work naturally in **English, Hindi, and Hinglish**, it helps analysts and learners inspect datasets, write and execute live SQL, visualize insights, practice technical interviews, and export job-ready portfolio assets.

---

## ✨ Key Features

- **⚡ In-Memory DuckDB SQL & Data Health Score (0–100)**
  - Upload **CSV**, **Excel (`.xlsx` / `.xls`)**, or **Parquet** files directly in the browser.
  - Automatically computes total rows, schema types, duplicate rows, per-column missing values (`NULL` count and `%`), and a color-coded **Data Health Score (0–100)**.
  - Includes a one-click **🧹 Auto-Clean & Download CSV** button that removes 100% empty columns and duplicate rows.
- **💬 Natural Language to Live SQL + Auto Plotly Charts**
  - Ask analytical questions via text or voice; generates valid **DuckDB SQL**, runs it live against your dataset, renders interactive result tables and **Plotly** line/bar charts, and explains key insights.
- **🧠 Mentor Mode vs. ⚡ Direct Mode**
  - **Direct Mode**: Delivers immediate SQL queries, charts, and answers.
  - **Mentor Mode**: Acts as a Socratic coach—offers hints first, asks you to try writing the logic/SQL, and gently corrects mistakes before revealing the final solution.
- **👔 CEO View vs. 💻 Analyst View**
  - **Analyst View**: Shows SQL queries, technical breakdowns, tables, charts, and exact metrics.
  - **CEO View**: Hides raw SQL clutter and distills every insight into 2–3 crisp executive lines focused on revenue, cost savings, and action.
- **🎙️ Integrated Voice Input**
  - Compact circular microphone button embedded inside the bottom chat bar with an animated recording state, powered by Gemini multimodal audio transcription.
- **🗺️ 12-Step Data Analytics Workflow Tracker**
  - Interactive sidebar checklist spanning *Business Context & Goal* through *Presentation & Portfolio Summary* with a live progress bar (`Step X/12`).
- **🎤 Interview Viva Mode**
  - Switches the AI into a strict **Data Analyst Hiring Manager** that asks up to 5 dataset-grounded questions one at a time, scores each answer out of 10, and provides targeted feedback.
- **🚀 1-Click Portfolio Pack**
  - Generates a 3-tab career kit from your real dataset stats and SQL findings:
    1. **GitHub `README.md`** (with `.md` download button)
    2. **3 ATS-Friendly Resume Bullet Points** with exact metrics
    3. **60-Second Portfolio Video / LinkedIn Script**
- **🗂️ Persistent Multi-Chat History & ⚙️ Settings**
  - ChatGPT-style sidebar with `+ New Chat`, auto-titled **Recent Chats**, per-chat delete buttons, and automatic local persistence (`chat_history.json`).
  - **⚙️ Settings** panel for switching Coaching Mode, Audience View, Preferred Language (`Auto` / `Hinglish` / `English` / `Hindi`), clearing saved chats, or entering a **🔑 Custom Gemini API Key (Optional)** if the default quota hits a limit.
- **🛡️ Resilient AI Calls**
  - `safe_generate_content` handles `503 UNAVAILABLE` / `ServerError` with automatic retries, fallback from `gemini-2.5-flash` to `gemini-2.5-flash-lite`, and clear `st.warning` diagnostics.

---

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| **UI & App Framework** | Streamlit (custom dark-mode SaaS CSS) |
| **In-Memory SQL Engine** | DuckDB |
| **LLM & Voice Transcription** | Google Gemini API (`google-genai` — `gemini-2.5-flash` & `gemini-2.5-flash-lite`) |
| **Data Processing** | Pandas, OpenPyXL |
| **Charts** | Plotly Express (`plotly_dark`) |
| **Configuration & Secrets** | `python-dotenv`, `st.secrets`, and in-app custom API key override |

---

## 🚀 How to Run Locally

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd analystsathi
   ```

2. **Create and activate a virtual environment**
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # macOS / Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set your Gemini API key**
   Create a `.env` file in the project root:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

5. **Start the app**
   ```bash
   streamlit run app.py
   ```

---

## ☁️ Deploying on Streamlit Community Cloud

1. Push the project to GitHub (`.gitignore` excludes `.env`, `chat_history.json`, `venv/`, `__pycache__/`, and `*.pyc`).
2. Open [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Choose your repository and branch, and set **`app.py`** as the main file path.
4. Under **App settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_gemini_api_key_here"
   ```
5. Click **Deploy**. `app.py` resolves keys in priority order: **(1)** custom key entered in `⚙️ Settings`, **(2)** `os.getenv("GEMINI_API_KEY")`, **(3)** `st.secrets.get("GEMINI_API_KEY")`.

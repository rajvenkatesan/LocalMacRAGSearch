2. Install dependencies
bash>
cd ~/vscode/LocalMacRAGSearch
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
3. Pull Ollama models (one-time)
bash>
brew install ollama
brew services start ollama
ollama pull nomic-embed-text
ollama pull llama3
4. Run
bash>
python LocalMacRAG.py

What LocalMacRAG.py does, end to end:

Reads SOURCE_DIRS from .env, walks all subdirectories, finds every .pdf, .xls, .xlsx, .doc, .docx
Parses each file with the right library (fitz, pandas/openpyxl, python-docx), chunks with LangChain's RecursiveCharacterTextSplitter, embeds in batches of 32 via nomic-embed-text, and upserts into an in-memory ChromaDB collection
Drops into a You> REPL — each question is embedded, top-5 chunks retrieved, a grounded prompt built, and the answer streamed token-by-token from Ollama
On exit, quit, or Ctrl-C — the finally block and signal handlers both call cleanup(), which deletes the ChromaDB collection before exiting
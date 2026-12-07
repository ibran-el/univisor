# Univisor

A Telegram chatbot that helps students and parents in Tanzania navigate university admissions. It answers questions from official guidebooks (retrieval-augmented generation) and remembers the conversation, so follow-up questions like "what about the entry requirements?" work.

## How it works

1. PDFs in `doc/` (NTA guidebook, TCU guidebook 2023/24, UDSM document) are loaded, split into overlapping chunks and embedded with Eden AI embeddings into an in-memory vector store.
2. A history-aware retriever rewrites each follow-up question into a standalone one using the chat history.
3. A Groq-hosted Llama 3 model (`llama3-8b-8192`) answers from the retrieved passages.
4. Each message is logged to a Google Sheet (`gsheets_db.py`).

## Stack

Python, [pyTelegramBotAPI](https://github.com/eternnoir/pyTelegramBotAPI), LangChain, Groq, Eden AI, Google Sheets (gspread).

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # then fill in your own keys
python univisor_app.py
```

### Environment variables

| Variable | Purpose |
| --- | --- |
| `BOT_TOKEN` | Telegram bot token from [@BotFather](https://t.me/BotFather) |
| `GROQ_API_KEY` | Groq API key for the language model |
| `EDEN_API_KEY` | Eden AI key for embeddings |
| `GOOGLE_CRED_BASE64` | Base64-encoded Google service-account JSON used for the Sheets log |

The `Shipfile` holds the install and run commands used for deployment.

## Related

[`univiz`](https://github.com/ibran-el/univiz) is an earlier web (Flask) prototype of the same idea.

# Voice-to-SQL Analytics Assistant

An AI-powered web application that connects to your local MySQL server, letting you query any database using **natural language (text or voice)**, visualize results with **auto-generated charts**, and manage databases securely using **AI Face Recognition Admin Login**.

## Key Features
- **Dynamic Database & Table Explorer:** Automatically lists all MySQL databases on your system and displays tables upon selection.
- **Text & Voice-to-SQL:** Ask questions by typing or speaking (powered by Groq Whisper + LLM).
- **Auto-Charts:** Automatically renders bar charts (Chart.js) for numeric query results.
- **Smart Irrelevant Query Handling:** Politely answers out-of-scope or general questions in Hinglish/English instead of throwing SQL errors.
- **AI Face Recognition Admin Mode:** Uses OpenCV's YuNet & SFace deep learning models + password authentication. Normal users have read-only (`SELECT`) access, while verified Admins unlock full database control (`CREATE`, `UPDATE`, `DELETE`, `DROP`).

## Tech Stack
- **Backend:** Python, Flask, MySQL Connector
- **AI & Vision:** Groq API (Whisper + LLM), OpenCV (`YuNet` + `SFace`)
- **Frontend:** HTML, Tailwind CSS, JavaScript, Chart.js

---

## Setup Instructions (Run on Your System)

### Prerequisites
- Python 3.9+
- Local MySQL Server running (XAMPP / MySQL Workbench)
- A free [Groq API Key](https://console.groq.com/)
- Webcam (for Admin Face Recognition)

### 1. Clone the Repository
```bash
git clone [https://github.com/YOUR_USERNAME/voice-sql-assistant.git](https://github.com/YOUR_USERNAME/voice-sql-assistant.git)
cd voice-sql-assistant
**ChatBot**

ChatBot is a simple chatbot built using the ChatterBot library in Python. It uses several logic adapters to handle different types of user inputs and can even integrate with APIs to fetch data.

 Install the requirements and the English language model that ChatterBot 1.2 uses:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Usage

To start the chatbot, run the following command:

```bash
python chatbot.py
```

To try the API integration, point it at a JSON endpoint first:

```bash
CHATBOT_API_URL=https://your.api/endpoint python chatbot.py
```

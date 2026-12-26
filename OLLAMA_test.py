import ollama

response = ollama.chat(
    #model="llama3.2:3b",
    model="qwen3:8b",
    messages=[
        {
            "role": "user",
            # "content": "Explain what RAG (AI abbreviation of Retrieval-Augmented Generation) is in one short paragraph."
            "content": "Explain what RAG is in one short paragraph."
        }
    ],
)

print(response["message"]["content"])
input("Press Enter to finish...")
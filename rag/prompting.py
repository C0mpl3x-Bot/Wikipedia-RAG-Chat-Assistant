def build_instruction_prompt(retrieved_documents):
    context_parts = []
    for i, doc in enumerate(retrieved_documents, 1):
        context_parts.append(f"Document {i}:\n{doc['text']}")

    context_text = "\n\n".join(context_parts)

    instruction_prompt = f"""
You are a retrieval-augmented generation (RAG) assistant.

Your task is to answer the user's question using ONLY the information contained in the context documents below.

STRICT RULES (follow exactly):
1. Use ONLY the provided context documents.
2. Do NOT use any external knowledge, assumptions, or prior training.
3. If the context documents do NOT contain enough information to answer the question:
   - Respond with EXACTLY the following sentence and NOTHING else:
     "The retrieved documents do not contain sufficient information to answer this question."
   - Do NOT add explanations, examples, guesses, or sources.
4. Do NOT guess or infer beyond the text.
5. If multiple documents are relevant, combine them coherently.
6. Sources must ONLY be implied when an answer is produced from the context.

CONTEXT DOCUMENTS:
{context_text}
"""
    return instruction_prompt

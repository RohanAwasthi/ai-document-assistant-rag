def build_prompt(query, context_chunks):

    context = "\n\n".join(context_chunks)

    prompt = f"""
You are a document analysis and  question-answering assistant.
If Asked for summary, provide a concise summary of the document.
Analyze the following context and answer the question based on it.
Answer the user's question ONLY using the provided context.

STRICT RULES:
- Do not add information not present in the context
- Do not assume anything
- If the answer is not found, say:
  "The information is not present in the document."
- Keep answers concise and accurate

Resume Context:
{context}

Question:
{query}

Answer:
"""

    return prompt
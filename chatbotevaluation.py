# conversational_ai_eval.py

# Dummy chatbot function (replace with your real chatbot)
def chatbot_fn(query):
    if "last week" in query.lower():
        return "Sales were 120"
    elif "restock" in query.lower():
        return "Product A should be restocked"
    return "N/A"

# Queries and their ground truths
queries = ["What were sales last week?", "Which product to restock?"]
ground_truths = ["120", "Product A"]

# Evaluation metrics
correct = 0
hallucinations = 0
for q, gt in zip(queries, ground_truths):
    answer = chatbot_fn(q)
    if gt.lower() in answer.lower():
        correct += 1
    elif "N/A" in answer:
        hallucinations += 1

accuracy = correct / len(queries) * 100
halluc_rate = hallucinations / len(queries) * 100

# Print results in table format
print("\n=== Conversational AI Evaluation Results ===")
print(f"{'Metric':30} | {'Value'}")
print("-" * 45)
print(f"{'Number of Queries Tested':30} | {len(queries)}")
print(f"{'Correct Responses':30} | {correct}")
print(f"{'Hallucinations':30} | {hallucinations}")
print(f"{'Accuracy (%)':30} | {accuracy}")
print(f"{'Hallucination Rate (%)':30} | {halluc_rate}")

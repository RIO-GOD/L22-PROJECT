import requests
from config import hf_API_Key

MODEL_ID = "facebook/bart-large-mnli" 
API_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL_ID}"
headers = {
    "Authorization":f"Bearer {hf_API_Key}"
}

Topics = ["sports","technology","business","politics","health"]

def classify(headline): 
    payload = { 
        "inputs": headline, 
        "parameters": {"candidate_labels": Topics} 
    }
    response = requests.post( 
        API_URL, 
        headers=headers, 
        json=payload, 
        timeout=30 
    )
    if not response.ok:
        raise Exception(response.text)
    return response.json()

def show_result(headline, results):  
    results = sorted(results, key=lambda x: x["score"], reverse=True) 

    print("\n" + "=" * 50) 
    print("📰 News Topic Classifier") 
    print("=" * 50) 
    print("Headline:", headline) 

    for i, result in enumerate(results[:3], 1): 
        score = result["score"] * 100 
        print(f"{i}. {result['label']:<12} {score:.1f}%") 
    print("=" * 50) 

def main(): 
    print("Welcome! Type a news headline.") 
    print("Topics:", ", ".join(Topics)) 
    print("Type 'exit' to stop.\n") 

    while True: 
        headline = input("Headline: ").strip() 
        if headline.lower() == "exit": 
            print("Bye! Keep coding 👋") 
            break 
        if not headline: 
            print("Please enter a headline.\n") 
            continue 
        try: 
            results = classify(headline) 
            show_result(headline, results) 
        except Exception as e: print("Error:", e) 

if __name__ == "__main__": 
    main()
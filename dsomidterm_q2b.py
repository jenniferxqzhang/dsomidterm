import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import requests
import json

# Load and cluster the data (same as before)
df = pd.read_csv('cereal.csv')

variables = ['calories', 'protein', 'fat', 'sodium', 'fiber', 'carbo', 'sugars']
df_cluster = df[['name'] + variables].copy()
df_cluster = df_cluster.dropna(subset=variables)

# Standardize and cluster
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_cluster[variables])
np.random.seed(42)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)
df_cluster['cluster'] = clusters

# Get cluster statistics
cluster_stats = []
for cluster_id in range(3):
    cluster_data = df_cluster[df_cluster['cluster'] == cluster_id][variables]
    stats = {
        'cluster_id': cluster_id,
        'count': len(cluster_data),
        'mean_values': cluster_data.mean().to_dict(),
        'cereals': df_cluster[df_cluster['cluster'] == cluster_id]['name'].tolist()[:5]  # Sample cereals
    }
    cluster_stats.append(stats)

# Function to call OpenRouter API
def call_openrouter(prompt, api_key):
    """Call OpenRouter API with the given prompt"""
    url = "https://openrouter.ai/api/v1/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    data = {
        "model": "anthropic/claude-3.5-sonnet",  # Using a good model for analysis
        "messages": [
            {"role": "user", "content": prompt}
        ]
    }
    
    response = requests.post(url, headers=headers, json=data)
    
    if response.status_code == 200:
        return response.json()['choices'][0]['message']['content']
    else:
        print(f"Error: {response.status_code}")
        print(response.text)
        return None

# OpenRouter API Key
API_KEY = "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"

print("="*80)
print("AUTOMATED CLUSTER ANALYSIS FOR CEREAL MARKETING")
print("="*80)

# Analyze each cluster with LLM
for stats in cluster_stats:
    cluster_id = stats['cluster_id']
    mean_vals = stats['mean_values']
    sample_cereals = stats['cereals']
    
    # Create prompt for LLM
    prompt = f"""You are a marketing consultant analyzing cereal clusters for a retail client. 

Here are the average nutritional characteristics of Cluster {cluster_id} (based on {stats['count']} cereals):
- Calories: {mean_vals['calories']:.1f} per serving
- Protein: {mean_vals['protein']:.1f}g
- Fat: {mean_vals['fat']:.1f}g
- Sodium: {mean_vals['sodium']:.1f}mg
- Fiber: {mean_vals['fiber']:.1f}g
- Carbohydrates: {mean_vals['carbo']:.1f}g
- Sugars: {mean_vals['sugars']:.1f}g

Example cereals in this cluster: {', '.join(sample_cereals)}

Please provide:
1. A short, catchy name for this cluster (2-4 words)
2. A compelling marketing tagline (one sentence, max 15 words)
3. A health classification: "Healthy" or "Not Healthy" with brief justification (1-2 sentences)

Format your response EXACTLY as:
NAME: [cluster name]
TAGLINE: [tagline]
HEALTH: [Healthy/Not Healthy]
JUSTIFICATION: [brief explanation]"""

    print(f"\nAnalyzing Cluster {cluster_id}...")
    print("-" * 80)
    
    # Call LLM
    response = call_openrouter(prompt, API_KEY)
    
    if response:
        print(f"\n{response}")
        print("\n" + "-" * 80)
        print(f"Cluster {cluster_id} Nutritional Profile:")
        print(f"  Calories: {mean_vals['calories']:.1f}")
        print(f"  Protein: {mean_vals['protein']:.1f}g | Fat: {mean_vals['fat']:.1f}g")
        print(f"  Sodium: {mean_vals['sodium']:.1f}mg | Fiber: {mean_vals['fiber']:.1f}g")
        print(f"  Carbs: {mean_vals['carbo']:.1f}g | Sugars: {mean_vals['sugars']:.1f}g")
        print(f"  Sample cereals: {', '.join(sample_cereals)}")
    else:
        print(f"Failed to get response for Cluster {cluster_id}")
    
    print("\n" + "="*80)

# Summary table
print("\n\nSUMMARY FOR CLIENT")
print("="*80)
print("Detailed analysis with cluster names, taglines, and health classifications")
print("has been generated above. Use this information to tailor your advertising")
print("campaigns for each cereal segment.")
print("="*80)
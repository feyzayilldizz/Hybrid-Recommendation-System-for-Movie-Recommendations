# Hybrid Recommendation System: Association Rules + Demographic Clustering

This project implements a **hybrid movie recommendation system** that combines:

1. **Association rule mining (Apriori)** on user–movie “purchase” behavior (high ratings).  
2. **K-Means clustering** on user demographics (age, gender, occupation).  

The system is based on the methodology proposed by **Udokwu et al. (2022)** and adapted to the **MovieLens 100K** dataset. It aims to discover:

- Which movies tend to be liked together (association rules), and  
- Which **user demographic profiles** are strongly connected to these movie associations,  
in order to generate **interpretable, profile-aware recommendations** for both existing and new users.

---

## 1. Project Overview

The pipeline has three main stages:

1. **Association rule mining**  
   - Treat ratings ≥ 4 as “purchases”.  
   - Convert each user’s highly rated movies into a basket/transaction.  
   - Use Apriori to discover frequent itemsets and association rules (one movie → another).

2. **Demographic clustering per rule**  
   - For each rule, find users who highly rated the **antecedent** movie.  
   - Cluster these users into 3 groups using **K-Means** on (age, gender, occupation).  
   - For each cluster with enough mass (proportion > 0.3), derive a **profile signature**  
     (most frequent age, gender, occupation) and label it (e.g. *Young Female Student*).  
   - Mark clusters as **strong** or **weak** connections to that rule based on cluster size.

3. **Recommendation engine**  
   - Identify a user’s dominant profile (from history + rules, or demographics for new users).  
   - Recommend movies that appear as **consequents** of rules linked to that profile.  
   - For existing users, only recommend movies they have **not** already rated highly.

---

## 2. Data and Files

The implementation uses the **MovieLens 100K** dataset, notably:

- `u.data` – user–item ratings:  
  - Columns: `userId`, `movieId`, `rating`, `timestamp`  
- `u.item` – movie metadata:  
  - Used columns: `movieId`, `title`  
- `u.user` – user demographics:  
  - Columns: `userId`, `age`, `gender`, `occupation`, `zip` (zip is dropped)

Generated HTML outputs (for inspection) include:

- `final_rules.html` – filtered 1→1 association rules  
- `rule_cluster_df.html` – rule–cluster–profile mapping  
- `profile_labels_df.html` – profile IDs, signatures, and human-readable labels  
- `profile_summary.html` – high-granularity profile summary  
- `profile_summary2.html` – aggregated profile summary by label  
- `strong_connections.html` – strongly connected rule–profile–movie relationships  
- `recommendations.html` – example recommendations for test users

---

## 3. Methodology

### 3.1 Association Rule Mining (Apriori)

1. **Transaction construction**

   - Read ratings from `u.data`.  
   - Keep only ratings with `rating >= 4` and group by `userId` to form transactions (lists of `movieId`), simulating “purchases”.

2. **One-hot encoding and frequent itemsets**

   - Use `TransactionEncoder` to one-hot encode the transactions.  
   - Run `apriori` with:
     - `min_support = 0.05`  
     - `max_len = 2` (up to 2-item sets)

3. **Association rules**

   - Generate rules with:
     - `metric = "confidence"`  
     - `min_threshold = 0.55`  
   - Filter:
     - `lift >= 1.5` (remove near-chance associations)  
     - Only **1 antecedent** and **1 consequent** (1→1 rules for interpretability).  
   - Map movie IDs to titles via `u.item`.  
   - Compute:
     - `support_pct`, `confidence_pct`, `rule_support_pct`
     - `lift`
     - `rule_id` labels (`Rule 1`, `Rule 2`, …)

   The final per-rule table is saved as `final_rules.html`.

### 3.2 Demographic Clustering and Profile Extraction

1. **User feature construction**

   - Load `u.user` → columns: `userId`, `age`, `gender`, `occupation`.  
   - Map `gender`: `M → 0`, `F → 1`.  
   - One‑hot encode `occupation`.  
   - Combine to form a feature matrix:
     - `age`, `gender`, `occ_*`  
   - Standardize features with `StandardScaler`.

2. **Rule-specific clustering**

   For each association rule (antecedent → consequent):

   - Find users who highly rated the **antecedent** movie.  
   - Extract their demographic feature vectors.  
   - Run **K-Means (k=3)** on these features.  
   - For each cluster:
     - Compute the **proportion** of users in that cluster.  
     - Keep clusters with `proportion > 0.3`.  
     - Label the largest cluster as **strong**, others as **weak** (if kept).  
     - Derive a **profile signature** (mode of age, gender, occupation in that cluster).  
   - Collect all (rule, cluster, profile_signature) triples in `rule_cluster_mapping`.

3. **Profile IDs and labels**

   - Convert each `profile_signature` (age, gender, occupation) into a stable `profile_id`.  
   - Map profile signatures to human-readable **profile labels**, e.g.:
     - Age group: `Young` (<25), `Middle-aged` (25–45), `Older` (>45).  
     - Gender: `Male` / `Female`.  
     - Occupation: capitalized string.  
     - Example: `"Young Female Student"`.  
   - Summaries:
     - `profile_summary.html` – distinct profile signatures and how many rules they span.  
     - `profile_summary2.html` – profile labels with the number of connected rules.  
     - `strong_connections.html` – rules strongly associated with profiles, including movie titles.

---

## 4. Recommendation Engine

### 4.1 User Profile Identification

The function:

```python
get_user_profile(user_id, user_features, rule_user_cluster_map, rule_cluster_df)

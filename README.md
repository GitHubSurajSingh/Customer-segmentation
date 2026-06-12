# 🛍️ Customer Segmentation with K-Means Clustering

A simple end-to-end data analysis project that segments mall customers into meaningful groups using **K-Means clustering**.

---

## 📌 Project Overview

| Item | Detail |
|------|--------|
| **Goal** | Group customers by Age, Income & Spending behaviour |
| **Algorithm** | K-Means Clustering |
| **Dataset** | Simulated Mall Customers (200 records) |
| **Language** | Python 3.10+ |

---

## 📁 Project Structure

```
customer-segmentation/
│
├── data/
│   └── customers.csv          # Auto-generated dataset
│
├── outputs/
│   ├── eda_distributions.png  # Feature histograms
│   ├── elbow_silhouette.png   # Optimal-k selection plots
│   ├── clusters.png           # Scatter plots of segments
│   ├── cluster_sizes.png      # Bar chart of cluster sizes
│   └── segmented_customers.csv# Final labelled data
│
├── customer_segmentation.py   # Main analysis script
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

```bash
# 1. Clone the repo
git clone https://github.com/your-username/customer-segmentation.git
cd customer-segmentation

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the analysis
python customer_segmentation.py
```

All outputs are saved automatically in the `outputs/` folder.

---

## 📊 What the Script Does

1. **Generates** a realistic synthetic dataset (saves to `data/customers.csv`)  
2. **EDA** — histograms for Age, Income, and Spending Score  
3. **Elbow + Silhouette** — finds the optimal number of clusters  
4. **K-Means** — clusters customers and prints a summary table  
5. **Visualisations** — scatter plots coloured by segment  
6. **Saves** the labelled dataset to `outputs/segmented_customers.csv`

---

## 📈 Sample Output

```
─── Cluster Summary ──────────────────────────────────────────
         Avg Age  Avg Income (k$)  Avg Spending Score
Cluster
0           27.4             42.1                72.3
1           55.2             85.6                28.4
2           38.7            118.3                65.1
3           44.1             34.8                38.6
```

---

## 🛠️ Tech Stack

- **pandas** — data loading & manipulation  
- **NumPy** — numerical operations  
- **scikit-learn** — K-Means, StandardScaler, silhouette score  
- **Matplotlib / Seaborn** — visualisations  

---

## 📄 License

MIT — free to use and modify.

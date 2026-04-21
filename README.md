# 🎬 Movie Recommendation System

A high-performance collaborative filtering system built from scratch using
Matrix Factorization, trained on 20 million ratings with vectorized NumPy
and SciPy sparse matrix operations.

---

## 📌 About
This project implements a Matrix Factorization (SVD-style) recommendation engine
that learns latent user and item embeddings purely from historical rating data.
No pre-built ML libraries used — built entirely with NumPy and SciPy.

---

## 🛠️ Tech Stack
| Tool | Purpose |
|------|---------|
| Python | Core language |
| NumPy | Matrix math & vectorized ops |
| SciPy | Sparse matrix gradient computation |
| Pandas | Data loading & preprocessing |

---

## 📂 Dataset
| Metric | Value |
|--------|-------|
| Total Ratings | 20,000,263 |
| Total Users | 138,493 |
| Total Movies | 26,744 |
| Source | MovieLens 20M |

---

## ⚙️ How It Works
User Ratings (20M)
↓
Index Mapping (userId / movieId → matrix index)
↓
Random Init: P (138,493 × 10)  Q (26,744 × 10)
↓
SGD Training with Sparse Matrix Gradients (20 epochs)
↓
Dot Product Prediction: P[u] · Q[i]
↓
Top-N Recommendations (unseen movies only)

**Key idea:** Every user and movie is represented as a vector of
10 latent factors. The model learns these vectors so that
`P[u] · Q[i] ≈ actual rating` given by user `u` for movie `i`.

---

## 📊 Results
- ✅ Trained on **20,000,263** ratings from **138,493** users across **26,744** movies
- ✅ Training time: **~2 minutes** on CPU using vectorized sparse ops
- ✅ Baseline MSE (predict mean): ~1.05 — model beats this significantly

---

## 🚀 Optimizations Applied
- Replaced `np.add.at` with `csr_matrix.dot()` → **~85% faster training**
- Used `np.einsum` for predictions → avoids temporary array allocation
- Extracted index arrays outside loop → no redundant recomputation
- Cast all arrays to `float32` → 2× memory reduction, better cache hits
- Added gradient & weight clipping → prevents NaN explosion on large data

---

## 💻 How to Run

1. Clone the repo
```bash
   git clone https://github.com/Tiasha-0504/movie-recommendation-system.git
```

2. Install dependencies
```bash
   pip install numpy scipy pandas
```

3. Add your dataset files
   rating.csv  →  userId, movieId, rating
   movie.csv   →  movieId, title

4. Run the notebook
```bash
   jupyter notebook Movie_Recommend.ipynb
```

5. Get recommendations
```python
   get_recommendations_from_scratch(user_id=5, n_items=10)
```

---

## 📁 Project Structure
movie-recommendation-system/
│
├── Movie_Recommend.ipynb   # Main notebook
├── rating.csv              # Ratings dataset (not included)
├── movie.csv               # Movies dataset (not included)
└── README.md

---

## 📈 Model Parameters
| Parameter | Value |
|-----------|-------|
| Latent Factors (K) | 10 |
| Learning Rate | 0.001 |
| Regularization | 0.01 |
| Epochs | 20 |
| Optimizer | SGD |
| Loss Function | MSE |

---

## 👤 Author
**Tiasha Mishra**
[GitHub]([https://github.com/Tiasha-0504]) · [LinkedIn](https://www.linkedin.com/in/tiasha-mishra-4a360129a)

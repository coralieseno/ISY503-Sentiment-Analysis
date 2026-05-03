# ISY503 Assessment 3 – Sentiment Analysis NLP Project
**Author:** Tayab Din Memon  
**Subject:** ISY503 Intelligent Systems – Torrens University Australia  

---

## Project Overview
A deep learning sentiment analysis system trained on Amazon product reviews.  
The model uses a **bidirectional LSTM neural network** to classify reviews as *Positive* or *Negative*.

---

## Project Structure
```
sentiment_project/
├── model.py          # Neural network architecture, training, inference
├── app.py            # Flask web application
├── templates/
│   └── index.html    # Web interface
├── best_model.pt     # Saved trained model weights (generated after training)
├── vocab.pkl         # Vocabulary pickle (generated after training)
├── requirements.txt  # Python dependencies
└── README.md
```

---

## Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Download the Dataset
Download from: http://www.cs.jhu.edu/~mdredze/datasets/sentiment/index2.html  
Extract into a `data/` folder inside the project directory.  
If not present, the system uses synthetic training data automatically.

### 3. Train the Model
```bash
python model.py
```
This will:
- Load and clean the data
- Remove outliers (reviews < 5 or > 500 words)
- Build vocabulary from training data only
- Train the LSTM model for 5 epochs
- Save `best_model.pt` and `vocab.pkl`

### 4. Run the Web Application
```bash
python app.py
```
Open your browser at: **http://localhost:5000**

---

## How It Works

### Data Pipeline
1. **Load** – Reads Amazon product reviews (positive/negative folders)
2. **Ethical re-labelling** – Reviews are re-labelled by numeric rating (≥4 = positive, ≤2 = negative), addressing potential bias in the original dataset split
3. **Clean** – Removes URLs, HTML tags, punctuation; lowercases text
4. **Outlier removal** – Removes reviews with fewer than 5 or more than 500 words
5. **Encode** – Maps words to integer indices using vocabulary
6. **Pad/Truncate** – All sequences fixed to length 200
7. **Split** – 80% train / 10% validation / 10% test

### Model Architecture
```
Input (200 tokens)
    ↓
Embedding Layer (128 dimensions)
    ↓
Bidirectional LSTM (256 hidden units, 2 layers, dropout=0.5)
    ↓
Dropout Layer (0.5)
    ↓
Fully Connected Layer (512 → 1)
    ↓
Sigmoid Activation → Binary Classification
```

### Ethical Considerations
- **Re-labelling by rating** – The original dataset separates reviews into positive/negative folders, but this split may contain mislabelled examples. We re-label based on the numeric star rating to reduce annotation bias.
- **Neutral exclusion** – Reviews with ratings of 3/5 are excluded as they are inherently ambiguous, preventing misleading training signals.
- **No demographic profiling** – The model analyses text only; no user identity information is used.
- **Transparency** – Model confidence is displayed alongside predictions to help users make informed judgements.

---

## GitHub Repository
[https://github.com/tayabdinmemon/isy503-sentiment-analysis](https://github.com/tayabdinmemon/isy503-sentiment-analysis)

---

## Dependencies
- Python 3.8+
- PyTorch 2.0+
- Flask 3.0+
- NumPy
- scikit-learn

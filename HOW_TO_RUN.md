# How to Run — Intelligent Firewall System

## QUICK START (3 commands)

```bash
cd intelligent_firewall
pip install -r requirements.txt
python app.py
```
Then open http://localhost:5000 in your browser.

---

## Where to put your datasets

```
intelligent_firewall/
└── data/
    └── raw/               ← PUT YOUR DATASET FILES HERE
        ├── Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv   (CIC-IDS-2017)
        ├── UNSW_NB15_training-set.csv                         (UNSW-NB15)
        └── KDDTrain+.txt                                      (NSL-KDD)
```

## On the website dashboard:

1. Click "Upload" on the Train page — OR — just drop files into data/raw/ directly
2. Click the file to select it
3. Choose dataset format (or leave Auto Detect)
4. Choose model(s)
5. Click START TRAINING
6. Watch the live terminal log
7. Results appear in Results tab automatically
8. Plots appear in Plots tab
9. Try the Firewall Inspector with live presets!

---

## Using Real Datasets

### CIC-IDS-2017
- Download the "MachineLearningCSV" folder from unb.ca/cic/datasets/ids-2017.html
- Each CSV file works independently (DoS, DDoS, Brute Force, etc.)
- Select format: CIC-IDS-2017

### UNSW-NB15
- Download UNSW_NB15_training-set.csv from research.unsw.edu.au
- Select format: UNSW-NB15

### NSL-KDD
- Download KDDTrain+.txt
- Select format: NSL-KDD (or Auto Detect)

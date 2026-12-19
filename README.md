# AI-NIDS
## Intelligent Network Intrusion Detection and Threat Monitoring System

### 1. Project Overview
AI-NIDS is a machine learning-based Network Intrusion Detection System designed to analyze network traffic and identify potentially malicious activities.

The system uses a Random Forest classification model trained on the CICIDS2017 dataset to classify network traffic as BENIGN or ATTACK. It also provides a Streamlit dashboard for traffic analysis, live monitoring, threat alerts, analytics, and report generation.

### 2. Key Features
- Machine learning-based network traffic classification.
- Random Forest intrusion detection model.
- CSV-based traffic analysis.
- Live network traffic capture and monitoring.
- Threat alerts based on attack predictions and severity.
- Interactive security dashboard.
- Traffic analytics and visualization.
- Downloadable detection reports.

### 3. Technologies Used
- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Scapy
- CICFlowMeter
- Plotly
- Joblib

### 4. Dataset
The project uses the CICIDS2017 dataset for training and evaluating the detection model.

The dataset contains benign and attack-related network traffic, including DDoS and PortScan traffic.

### 5. Machine Learning Model
- Algorithm: Random Forest Classifier
- Training dataset: Prepared CICIDS2017 data
- Number of input features: 78
- Test accuracy: 99.73%

Note: The reported accuracy is from the project's train-test evaluation. It should not be interpreted as a guarantee of performance on all real-world network traffic.

### 6. Project Structure

```text
AI-NIDS/
├── app.py
├── detection.py
├── live_monitor.py
├── convert_live_flows.py
├── prepare_training_data.py
├── train_binary_model.py
├── dataset/
├── models/
├── captures/
├── reports/
├── screenshots/
├── requirements.txt
└── README.md
```

### 7. Installation and Setup

Clone or extract the project, then open its directory.

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

CICFlowMeter and tcpdump are also required for live traffic monitoring.

### 8. Running the Dashboard

Activate the virtual environment and run:

```bash
streamlit run app.py
```

Open the local dashboard address shown in the terminal, usually:

```text
http://localhost:8501
```

### 9. Usage
1. Open the AI-NIDS dashboard.
2. Load sample traffic or upload a compatible CICIDS2017 CSV file.
3. Analyze traffic to generate predictions.
4. Review detected threats and severity levels.
5. Use Live Monitoring to capture and analyze network traffic.
6. View analytics and download reports.

### 10. Project Purpose
The purpose of AI-NIDS is to demonstrate how machine learning can support network security by identifying suspicious traffic patterns and presenting detection results through an interactive monitoring dashboard.

Project: AI-NIDS  
Category: Artificial Intelligence and Network Security
# PROJECT AGAMOTTO

### Anomaly Detection in Flight Sensor Data

**PS Code:** ML-E1
**Track:** Machine Learning
**Tier:** Easy

## 1. Team Details

- **Team Name:** NAND_OF_YOUR_BUSINESS
- **Team Leader: BARNAK DAS [20265046]**
- **Team Members: ANMOL GHATE [20265023] , MOKSH JAIN [20265093] ,AKHAND PRATAP SINGH [20265012]**
- **Branch & Year:** ELECTRONICS AND COMMUNICATION ENGINEERING, 1ST YEAR&#x20;

## &#x20;2. Problem Understanding

The objective is to detect abnormal behaviour in flight sensor data using machine learning.

The dataset contains 36 flight CSV files with sensor readings recorded during flight. The model aims to identify unusual patterns that may indicate potential flight anomalies.

## 3. Proposed Solution

We use the **Isolation Forest** algorithm to detect anomalies in flight sensor data.

The approach involves:

- Loading and preprocessing the flight datasets.
- Selecting relevant sensor features.
- Training the Isolation Forest model.
- Testing the model on unseen data.
- Identifying and reporting anomalous readings.

## 4. Dataset

The dataset consists of flight CSV files.

The uploaded sample contains the following columns:

- Timestamp
- Groundspeed
- Altitude
- Roll
- Pitch
- Yaw
- Roll Rate
- Pitch Rate
- Yaw Rate
- Throttle
- Is Anomaly (label)

## 5. Technology Stack

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Interface:** Streamlit
- **Version Control:** Git and GitHub

## 6. Model Approach

**Algorithm:** Isolation Forest

The model learns patterns from flight sensor readings and identifies observations that differ significantly from normal behaviour.

The dataset is divided into training and testing sets to evaluate the model.

**Features:** Flight sensor parameters such as altitude, groundspeed, roll, pitch, yaw, sensor rates and throttle.

**Validation Score:** [To be updated after model evaluation]

## 7. Setup and Execution

1. Clone the repository:

```bash
git clone <repository-link>
```

2. Navigate to the project directory:

```bash
cd anomaly_detection
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

*Note: Update the application filename and dependency instructions if they differ in the final implementation.*

## 8. Limitations and Future Improvements

- Improve anomaly detection accuracy.
- Reduce false anomaly alerts.
- Test the model on different flight datasets.
- Improve real-time detection and response.

## 9. Credits

- Dataset and problem statement provided by the Project Agamotto event coordinators.
- Machine learning libraries and tools are credited to their respective developers.
- Additional external resources: [Mention if used].

## 10. Time Stone Twist – Live Telemetry Stream

Upload a flight CSV and select the number of rows per replay window and pause between windows. The app scores each window in arrival order, updates live progress, and raises an alert as soon as an anomaly is found. If the CSV includes `is_anomaly` labels, detection delay is the time from the first labeled fault to the first detected anomaly at or after it, plus measured model-scoring time. Without labels, the alert reports scoring time and notes that fault-to-detection delay cannot be measured.

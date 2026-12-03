import pandas as pd, glob 

def data_load(files_="ML-E1_flight_data/ML-E1_flight_data/flights/*.csv",file_index=0):
    files = sorted(glob.glob(files_)) 
    df = pd.read_csv(files[file_index]) 

    X = df.drop(columns=["is_anomaly"])
    Y = df["is_anomaly"]

    X = X.dropna()
    X = X.interpolate(method="linear").ffill().bfill()

    return X,Y

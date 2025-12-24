import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

data = {
    'login_hour': [9, 10, 9, 11, 23, 1, 10, 9],
    'messages_sent': [5, 7, 6, 8, 50, 45, 6, 7],
    'device_change': [0, 0, 0, 0, 1, 1, 0, 0],
    'access_frequency': [3, 4, 3, 5, 20, 18, 4, 3]
}

df = pd.DataFrame(data)

features = df[['login_hour', 'messages_sent', 'device_change', 'access_frequency']]

model = IsolationForest(contamination=0.25, random_state=42)
model.fit(features)

df['anomaly'] = model.predict(features)

print(df)

import matplotlib.pyplot as plt

plt.figure(figsize=(8,5))
plt.scatter(df.index, df['messages_sent'], c=df['anomaly'])
plt.xlabel("User Session")
plt.ylabel("Messages Sent")
plt.title("Insider Threat Detection using Isolation Forest")
plt.show()
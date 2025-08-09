import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. โหลดข้อมูลจากไฟล์ CSV
try:
    df = pd.read_csv('AI_Regression/land_40_khon-kaen.csv')
    print("Data loaded successfully.")
    print("Shape of the dataset:", df.shape)
except FileNotFoundError:
    print("Error: 'land_40_khon-kaen.csv' not found. Please check the file path.")
    exit()

# ทำความสะอาดข้อมูล (ในกรณีนี้ข้อมูลค่อนข้างสะอาด)
df.dropna(inplace=True)

# 2. แยกข้อมูลฟีเจอร์ (X) และเป้าหมาย (y)
X = df[['UTMMAP1', 'UTMMAP2', 'UTMMAP3', 'UTMMAP4', 'UTMSCALE', 'LAND_NO']]
y = df['EVAPRICE']

# แบ่งข้อมูลออกเป็นชุดฝึกฝน (Training) และชุดทดสอบ (Testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. ปรับขนาดข้อมูล (Scaling)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. สร้างและคอมไพล์โมเดล Neural Network
model = tf.keras.models.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1)
])

model.compile(optimizer='adam',
              loss='mean_squared_error',
              metrics=['mean_absolute_error'])

# 5. เทรนโมเดล
print("\nStarting model training...")
model.fit(X_train_scaled, y_train, epochs=50, batch_size=32, verbose=1, validation_split=0.2)
print("Training finished.")

# 6. บันทึกโมเดล
model.save('AI_Regression/land_price_model.h5')
print("\nModel saved successfully as 'land_price_model.h5'")

# 7. โหลดโมเดลกลับมาเพื่อทดสอบการใช้งาน
print("\nLoading the saved model for testing...")
loaded_model = tf.keras.models.load_model('AI_Regression/land_price_model.h5')

# 8. ประเมินผลโมเดลที่โหลดมาด้วยชุดข้อมูลทดสอบ
loss, mae = loaded_model.evaluate(X_test_scaled, y_test, verbose=1)
print(f"Test Loss (MSE) from loaded model: {loss:,.2f}")
print(f"Test MAE (Mean Absolute Error) from loaded model: {mae:,.2f}")

# 9. ทำนายราคาจากข้อมูลทดสอบ
predictions = loaded_model.predict(X_test_scaled).flatten()
print("\nPredictions vs Actual values (first 5 samples):")
for i in range(5):
    print(f"Predicted: {predictions[i]:,.2f} | Actual: {y_test.iloc[i]:,.2f}")
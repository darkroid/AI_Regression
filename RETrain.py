import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# สมมติว่ามีไฟล์โมเดลเก่าอยู่แล้ว
model_path = 'AI_Regression/land_price_model.h5'

# 1. โหลดโมเดลเก่า
try:
    existing_model = tf.keras.models.load_model(model_path)
    print("Existing model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    # ถ้าโหลดไม่สำเร็จ ให้สร้างโมเดลใหม่ขึ้นมาแทน
    print("Creating a new model instead.")
    existing_model = tf.keras.models.Sequential([
        tf.keras.layers.Dense(64, activation='relu', input_shape=(6,)),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1)
    ])
    existing_model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mean_absolute_error'])

# 2. โหลดและเตรียมข้อมูลใหม่
# (ในที่นี้ใช้ข้อมูลเดิมเพื่อสาธิต แต่ในความเป็นจริงควรเป็นข้อมูลชุดใหม่)
df = pd.read_csv('AI_Regression/land_40_khon-kaen.csv')
df.dropna(inplace=True)
X = df[['UTMMAP1', 'UTMMAP2', 'UTMMAP3', 'UTMMAP4', 'UTMSCALE', 'LAND_NO']]
y = df['EVAPRICE']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# 3. เทรนโมเดลเก่าต่อด้วยข้อมูลใหม่
print("\nContinuing training with existing model...")
# ใช้ .fit() เพื่อเทรนโมเดลเก่าต่อ โดยกำหนด epochs เพิ่มเติม
history = existing_model.fit(X_train_scaled, y_train, epochs=20, batch_size=32, verbose=1)
print("Training finished.")

# 4. บันทึกโมเดลที่ปรับปรุงแล้วเป็นไฟล์ใหม่
existing_model.save('AI_Regression/improved_land_price_model.h5')
print("\nImproved model saved as 'improved_land_price_model.h5'")
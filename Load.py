import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. กำหนดชื่อไฟล์โมเดลและไฟล์ข้อมูล
# MODEL_PATH = 'AI_Regression/improved_land_price_model.h5'
# DATA_PATH = 'AI_Regression/land_40_khon-kaen.csv'
# 1. กำหนดชื่อไฟล์สำหรับโมเดลเวอร์ชันล่าสุดและไฟล์ข้อมูล
MODEL_PATH = 'AI_Regression/land_price_model_v2.h5'
DATA_PATH = 'AI_Regression/land_40_khon-kaen.csv'

# 2. โหลดโมเดลที่บันทึกไว้
try:
    loaded_model = tf.keras.models.load_model(MODEL_PATH)
    print(f"Model '{MODEL_PATH}' loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Please check if the model file exists at the specified path.")
    exit()

# 3. โหลดและเตรียมข้อมูล (ต้องทำเหมือนกับตอนเทรนโมเดล)
# โหลดข้อมูลทั้งหมดเพื่อสร้าง StandardScaler ที่ถูกต้อง
try:
    df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    print(f"Error: '{DATA_PATH}' not found. Please check the file path.")
    exit()

df.dropna(inplace=True)

# 4. กำหนดฟีเจอร์และเป้าหมาย
features = ['UTMMAP1', 'UTMMAP2', 'UTMMAP3', 'UTMMAP4', 'UTMSCALE', 'LAND_NO']
target = 'EVAPRICE'

X = df[features]
y = df[target]

# 5. แบ่งข้อมูลและสร้าง StandardScaler
# จำเป็นต้องสร้าง StandardScaler จากข้อมูล Training set เดิม เพื่อให้การปรับขนาดข้อมูลถูกต้อง
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. ประเมินผลโมเดลที่โหลดมาด้วยชุดข้อมูลทดสอบ
print("\nEvaluating the loaded model on test data...")
loss, mae = loaded_model.evaluate(X_test_scaled, y_test, verbose=1)
print(f"Test Loss (MSE) from loaded model: {loss:,.2f}")
print(f"Test MAE (Mean Absolute Error) from loaded model: {mae:,.2f}")

# 7. ทำนายราคาจากข้อมูลทดสอบ
predictions = loaded_model.predict(X_test_scaled).flatten()
print("\nPredictions vs Actual values (first 10 samples):")
for i in range(10):
    print(f"Predicted: {predictions[i]:,.2f} | Actual: {y_test.iloc[i]:,.2f}")
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# สมมติว่ามีไฟล์โมเดลเก่าอยู่แล้ว
# model_path = 'AI_Regression/improved_land_price_model.h5'
OLD_MODEL_PATH = 'AI_Regression/improved_land_price_model.h5'
DATA_PATH = 'AI_Regression/land_40_khon-kaen.csv'
NEW_MODEL_PATH = 'AI_Regression/land_price_model_v2.h5'

# 2. โหลดข้อมูล (ต้องทำเหมือนกับตอนเทรนโมเดลครั้งแรก)
try:
    df = pd.read_csv(DATA_PATH)
    print("Data loaded successfully.")
except FileNotFoundError:
    print(f"Error: '{DATA_PATH}' not found. Please check the file path.")
    exit()

df.dropna(inplace=True)

# 3. แยกฟีเจอร์ (X) และเป้าหมาย (y)
features = ['UTMMAP1', 'UTMMAP2', 'UTMMAP3', 'UTMMAP4', 'UTMSCALE', 'LAND_NO']
target = 'EVAPRICE'

X = df[features]
y = df[target]

# 4. แบ่งข้อมูลและสร้าง StandardScaler
# ขั้นตอนนี้สำคัญมาก ต้องใช้ StandardScaler ที่ fit_transform ด้วยข้อมูล train set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. โหลดโมเดลเก่าที่บันทึกไว้
print("\nLoading the existing model...")
try:
    existing_model = tf.keras.models.load_model(OLD_MODEL_PATH)
    print(f"Model '{OLD_MODEL_PATH}' loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Exiting as the old model file is required.")
    exit()

# 6. เทรนโมเดลเก่าต่อด้วยข้อมูลใหม่
# ในตัวอย่างนี้ เราจะเทรนต่ออีก 20 Epochs
# หากคุณมีข้อมูลใหม่ สามารถนำมาใช้เทรนในขั้นตอนนี้ได้เลย
print("\nContinuing training with the existing model for 20 more epochs...")
history = existing_model.fit(X_train_scaled, y_train, epochs=20, batch_size=32, verbose=1, validation_split=0.2)
print("Training finished.")

# 7. ประเมินผลโมเดลที่ปรับปรุงแล้ว
loss, mae = existing_model.evaluate(X_test_scaled, y_test, verbose=1)
print(f"\nTest Loss (MSE) of improved model: {loss:,.2f}")
print(f"Test MAE (Mean Absolute Error) of improved model: {mae:,.2f}")

# 8. บันทึกโมเดลที่ปรับปรุงแล้วเป็นเวอร์ชันใหม่
existing_model.save(NEW_MODEL_PATH)
print(f"\nImproved model saved as '{NEW_MODEL_PATH}'")
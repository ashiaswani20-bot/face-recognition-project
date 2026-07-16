import mysql.connector

DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "akku28",
    "database": "face_recognition_db"
}

def get_connection():
    return mysql.connector.connect(**DB_CONFIG)

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INT AUTO_INCREMENT PRIMARY KEY,
            class_name VARCHAR(50),
            person_name VARCHAR(100),
            confidence FLOAT,
            timestamp DATETIME
        )
    """)
    conn.commit()
    cursor.close()
    conn.close()
    print("Database ready - table 'detections' checked/created")

def save_detection(class_name, person_name, confidence, timestamp):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO detections (class_name, person_name, confidence, timestamp)
        VALUES (%s, %s, %s, %s)
    """, (class_name, person_name, confidence, timestamp))
    conn.commit()
    cursor.close()
    conn.close()
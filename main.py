import os
import json
import numpy as np
import face_recognition
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

known_face_encodings = []
known_face_ids = []

# सर्वर शुरू होते ही पहले से बनी हुई फाइल से डेटा तुरंत लोड करना (Takes 0.5 Seconds!)
@app.on_event("startup")
def load_saved_database():
    global known_face_encodings, known_face_ids
    print("पहले से सेव की गई JSON फाइल से AI डेटा लोड किया जा रहा है...")
    try:
        # रिपॉजिटरी में मौजूद फाइल को रीड करें
        if os.path.exists("student_db.json"):
            with open("student_db.json", "r") as f:
                database = json.load(f)
            
            for mid, encoding_list in database.items():
                known_face_encodings.append(np.array(encoding_list))
                known_face_ids.append(mid)
            print(f"🎉 रेडी! डेटाबेस से {len(known_face_ids)} बच्चों का डेटा 0.5 सेकंड में लोड हो गया।")
        else:
            print("त्रुटि: student_db.json फाइल रिपॉजिटरी में नहीं मिली!")
    except Exception as err:
        print("डेटा लोड करने में विफल:", err)

@app.post("/scan-group")
async def scan_group(file: UploadFile = File(...)):
    global known_face_encodings, known_face_ids
    
    if not known_face_encodings:
        return {"status": "error", "message": "डेटाबेस लोड नहीं है।"}
        
    group_image = face_recognition.load_image_file(file.file)
    group_face_locations = face_recognition.face_locations(group_image)
    group_face_encodings = face_recognition.face_encodings(group_image, group_face_locations)
    
    matched_ids = []
    
    for face_encoding in group_face_encodings:
        # 19,000 बच्चों की तुलना अब बिना किसी इंटरनेट देरी के पलक झपकते ही होगी
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.50)
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        
        if len(face_distances) > 0:
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                matched_ids.append(known_face_ids[best_match_index])
                
    return {"status": "success", "matches": list(set(matched_ids))}

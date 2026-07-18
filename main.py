import os
import requests
import json
import numpy as np
import face_recognition
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Firebase से कनेक्शन के लिए CORS चालू करें
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 🔗 आपका Apps Script URL जहाँ से 19,000+ बच्चों की लिस्ट आती है
MACRO_URL = "https://script.google.com/macros/s/AKfycbyUhdcjAzgg4MniL7I_4vePkCBI-rQVAIlLa04eA9b8lp4hBtxylfpYpP7eaYdTpHsroQ/exec"

known_face_encodings = []
known_face_ids = []

# सर्वर शुरू होते ही डेटाबेस का AI फीचर्स में बदलना (केवल एक बार लोड होगा)
@app.on_event("startup")
def load_database():
    global known_face_encodings, known_face_ids
    print("Google Drive से बच्चों का डेटा सिंक किया जा रहा है...")
    try:
        response = requests.get(MACRO_URL).json()
        for idx, student in enumerate(response):
            try:
                # लाइटवेट थंबनेल डाउनलोड करें
                img_url = f"https://docs.google.com/thumbnail?id={student['fileId']}&sz=w300"
                img_data = requests.get(img_url, stream=True).raw
                image = face_recognition.load_image_file(img_data)
                encodings = face_recognition.face_encodings(image)
                
                if encodings:
                    known_face_encodings.append(encodings[0])
                    known_face_ids.append(student['id'])
            except Exception as e:
                continue
        print(f"सफलतापूर्वक {len(known_face_ids)} बच्चों का AI डेटाबेस तैयार है!")
    except Exception as err:
        print("डेटाबेस लोड करने में त्रुटि:", err)

@app.post("/scan-group")
async def scan_group(file: UploadFile = File(...)):
    global known_face_encodings, known_face_ids
    
    if not known_face_encodings:
        return {"status": "error", "message": "डेटाबेस अभी लोड नहीं हुआ है।"}
        
    # ग्रुप फोटो को लोड करें
    group_image = face_recognition.load_image_file(file.file)
    group_face_locations = face_recognition.face_locations(group_image)
    group_face_encodings = face_recognition.face_encodings(group_image, group_face_locations)
    
    matched_ids = []
    
    for face_encoding in group_face_encodings:
        # 19000 बच्चों के वेक्टर डेटा से 0.1 सेकंड में मैच करें
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.55)
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        
        if len(face_distances) > 0:
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                matched_ids.append(known_face_ids[best_match_index])
                
    return {"status": "success", "matches": list(set(matched_ids))}

from flask import Flask, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
from PIL import Image
import base64, io, os

app = Flask(__name__)
CORS(app)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "best (1).pt")

print(f"[+] Memuat model: {MODEL_PATH}")
model = YOLO(MODEL_PATH)
print(f"[+] Model siap. Kelas: {model.names}")

VEHICLE_IDS = {2, 3, 5, 7}  # COCO: car, motorcycle, bus, truck

@app.route("/")
def index():
    return jsonify({"status": "Car Parking Detection API", "model": os.path.basename(MODEL_PATH)})

@app.route("/ping")
def ping():
    return jsonify({
        "ok": True,
        "model": os.path.basename(MODEL_PATH),
        "classes": model.names,
        "nc": len(model.names)
    })

@app.route("/detect", methods=["POST"])
def detect():
    try:
        data  = request.get_json(force=True)
        conf  = float(data.get("conf", 0.25))
        iou   = float(data.get("iou",  0.45))

        b64   = data["image"].split(",")[-1]
        img   = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        w, h  = img.size

        res   = model.predict(img, conf=conf, iou=iou, verbose=False)[0]
        nc    = len(model.names)

        boxes = []
        for box in res.boxes:
            cls_id = int(box.cls[0])
            label  = model.names[cls_id]
            if nc > 10 and cls_id not in VEHICLE_IDS:
                continue
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            boxes.append({
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "conf": round(float(box.conf[0]), 4),
                "label": label
            })

        return jsonify({"ok": True, "count": len(boxes), "boxes": boxes, "w": w, "h": h})

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"ok": False, "error": str(e)}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)

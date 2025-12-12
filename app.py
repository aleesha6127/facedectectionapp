from flask import Flask, render_template, request, Response
import os
import cv2
from ultralytics import YOLO

app = Flask(__name__)

# Folder to save uploaded images
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load YOLO model
model = YOLO("yolov8n.pt")


# ---------------- HOME PAGE ----------------
@app.route('/')
def index():
    return render_template('index.html')


# ---------------- IMAGE DETECTION ----------------
@app.route('/detect', methods=['POST'])
def detect():
    if 'image' not in request.files:
        return "No file uploaded"

    file = request.files['image']

    if file.filename == '':
        return "No selected file"

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    results = model(filepath)
    img = cv2.imread(filepath)

    for box in results[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        label = model.names[int(box.cls)]
        conf = float(box.conf)

        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
        cv2.putText(img, f"{label} {conf:.2f}",
                    (int(x1), int(y1)-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    result_path = os.path.join(app.config['UPLOAD_FOLDER'], "result_"+file.filename)
    cv2.imwrite(result_path, img)

    return render_template("result.html",
                           input_image=file.filename,
                           output_image="result_"+file.filename)


# ---------------- LIVE DETECTION PAGE ----------------
@app.route('/live')
def live():
    return render_template("live.html")


# ---------------- WEBCAM STREAM ----------------
def generate_frames():
    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break

        results = model(frame)

        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            label = model.names[int(box.cls)]
            conf = float(box.conf)

            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
            cv2.putText(frame, f"{label} {conf:.2f}",
                        (int(x1), int(y1)-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# ---------------- RUN APP ----------------
if __name__ == '__main__':
    app.run(debug=True)

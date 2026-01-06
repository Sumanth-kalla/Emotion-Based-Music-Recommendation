from flask import Flask, render_template, Response, jsonify
from camera import VideoCamera, music_rec

app = Flask(__name__)

df1 = music_rec()

@app.route('/')
def index():
    return render_template('index.html')

def gen(camera):
    global df1
    while True:
        frame, df1 = camera.get_frame()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen(VideoCamera()),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/t')
def gen_table():
    return df1.to_json(orient='records')

@app.route('/capture')
def capture():
    import camera
    camera.freeze_frame = False
    camera.capture_now = True
    return jsonify(status="captured")

if __name__ == '__main__':
    app.run(debug=True)

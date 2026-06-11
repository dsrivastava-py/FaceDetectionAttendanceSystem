import urllib.request
req = urllib.request.Request('https://github.com/lindevs/yolov8-face/releases/download/1.0.1/yolov8n-face-lindevs.pt', headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req) as response, open('yolov8n-face.pt', 'wb') as out_file:
    out_file.write(response.read())

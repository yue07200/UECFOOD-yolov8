from flask import Flask, request, render_template
import torch, cv2, numpy as np, base64, re, requests
from PIL import Image
from requests_oauthlib import OAuth1
from deep_translator import GoogleTranslator
from ultralytics import YOLO

app = Flask(__name__)

# ---------------- YOLOv8（改為自訓練模型） ----------------
# 請修改這裡為你的 best.pt 路徑
model = YOLO(r"runs/detect/train/weights/best.pt")  # ✅ 你訓練的模型路徑
CONF_THRESHOLD = 0.5  # 信心閾值

# ---------------- FatSecret API ----------------
API_BASE = "https://platform.fatsecret.com/rest/server.api"
CONSUMER_KEY = "ba46d91448844c4ba3aa81ff09e605df"
CONSUMER_SECRET = "60302dd6c9c240d1a1118a75677e3967"

def translate_text(text, target='zh-TW'):
    try:
        return GoogleTranslator(source='auto', target=target).translate(text)
    except:
        return text

def parse_nutrition(description):
    nutrition = {}
    cal_match = re.search(r"Calories:\s*([\d.]+)kcal", description)
    fat_match = re.search(r"Fat:\s*([\d.]+)g", description)
    carb_match = re.search(r"Carbs:\s*([\d.]+)g", description)
    protein_match = re.search(r"Protein:\s*([\d.]+)g", description)

    if cal_match: nutrition["熱量 (kcal)"] = cal_match.group(1)
    if fat_match: nutrition["脂肪 (g)"] = fat_match.group(1)
    if carb_match: nutrition["碳水化合物 (g)"] = carb_match.group(1)
    if protein_match: nutrition["蛋白質 (g)"] = protein_match.group(1)

    return nutrition

def search_food(food_name):
    """查詢 FatSecret 並翻譯結果"""
    auth = OAuth1(CONSUMER_KEY, CONSUMER_SECRET)
    params = {
        "method": "foods.search",
        "search_expression": food_name,
        "format": "json"
    }
    res = requests.get(API_BASE, params=params, auth=auth)
    food_list = []
    if res.status_code == 200:
        data = res.json()
        if "foods" in data and "food" in data["foods"]:
            for food_item in data["foods"]["food"]:
                food_name_cn = translate_text(food_item["food_name"])
                desc_cn = translate_text(food_item["food_description"])
                nutrition = parse_nutrition(food_item["food_description"])
                food_list.append({
                    "food_name": food_name_cn,
                    "food_description": desc_cn,
                    "nutrition": nutrition
                })
    return food_list

# ---------------- Flask Routes ----------------
@app.route('/', methods=['GET', 'POST'])
def index():
    detected_foods, food_infos, img_base64 = [], [], None

    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template("index.html", error="請上傳圖片")

        file = request.files['file']
        img = Image.open(file.stream).convert('RGB')
        img_array = np.array(img)

        # ---------------- YOLOv8 偵測 ----------------
        results = model.predict(img_array, imgsz=640, conf=CONF_THRESHOLD)[0]
        labels = results.names

        detected_foods_conf = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf_score = float(box.conf[0])
            if conf_score >= CONF_THRESHOLD:
                detected_foods_conf.append({
                    "name": labels[cls_id],
                    "confidence": round(conf_score, 2)
                })

        detected_foods = detected_foods_conf

        # ---------------- 查詢 FatSecret ----------------
        seen = set()
        for f in detected_foods:
            food_name = f["name"]
            if food_name in seen:
                continue
            seen.add(food_name)

            infos = search_food(food_name)
            if infos:
                info = infos[0]
                info["confidence"] = f["confidence"]
                food_infos.append(info)
            else:
                food_infos.append({
                    "food_name": food_name,
                    "food_description": "查無資料",
                    "confidence": f["confidence"],
                    "nutrition": {}
                })

        # ---------------- 繪製結果圖片 ----------------
        result_img = results.plot()
        result_img = cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR)
        _, buffer = cv2.imencode(".jpg", result_img)
        img_base64 = base64.b64encode(buffer).decode("utf-8")

    return render_template("index.html",
                           detected_foods=detected_foods,
                           food_infos=food_infos,
                           result_img=img_base64)

if __name__ == '__main__':
    app.run(debug=True)

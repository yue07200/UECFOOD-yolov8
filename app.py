from flask import Flask, request, render_template
from ultralytics import YOLO
from PIL import Image
import io
import cv2
import numpy as np
import base64
import requests
from requests_oauthlib import OAuth1
from deep_translator import GoogleTranslator
import re

app = Flask(__name__)

# ===============================================================
# 1. 載入模型與 API 設定
# ===============================================================

# 載入您訓練好的 YOLO 模型
model = YOLO('best.pt')

# FatSecret API 金鑰 (您可以使用這組公用金鑰進行測試)
CONSUMER_KEY = "ba46d91448844c4ba3aa81ff09e605df"
CONSUMER_SECRET = "60302dd6c9c240d1a1118a75677e3967"
API_BASE = "https://platform.fatsecret.com/rest/server.api"

# 您的物品名稱中英文字典
item_translation = {
    'rice': '米飯', 'eels on rice': '鰻魚飯', 'pilaf': '抓飯', 'chicken-\'n\'-egg on rice': '親子丼',
    'pork cutlet on rice': '豬排飯', 'beef curry': '牛肉咖哩', 'sushi': '壽司', 'chicken rice': '雞肉飯',
    'fried rice': '炒飯', 'tempura bowl': '天婦羅丼', 'bibimbap': '韓式拌飯', 'toast': '吐司',
    'croissant': '可頌', 'roll bread': '餐包', 'raisin bread': '葡萄乾麵包', 'chip butty': '薯條三明治',
    'hamburger': '漢堡', 'pizza': '披薩', 'sandwiches': '三明治', 'udon noodle': '烏龍麵',
    'tempura udon': '天婦羅烏龍麵', 'soba noodle': '蕎麥麵', 'ramen noodle': '拉麵',
    'beef noodle': '牛肉麵', 'tensin noodle': '天津麵', 'fried noodle': '炒麵', 'spaghetti': '義大利麵',
    'Japanese-style pancake': '日式大阪燒', 'takoyaki': '章魚燒', 'gratin': '焗烤',
    'sauteed vegetables': '炒蔬菜', 'croquette': '可樂餅', 'grilled eggplant': '烤茄子',
    'sauteed spinach': '炒菠菜', 'vegetable tempura': '蔬菜天婦羅', 'miso soup': '味噌湯',
    'potage': '法式濃湯', 'sausage': '香腸', 'oden': '關東煮', 'omelet': '歐姆蛋',
    'ganmodoki': '日式炸豆腐丸', 'jiaozi': '餃子', 'stew': '燉菜', 'teriyaki grilled fish': '照燒烤魚',
    'fried fish': '炸魚', 'grilled salmon': '烤鮭魚', 'salmon meuniere': '法式香煎鮭魚',
    'sashimi': '生魚片', 'grilled pacific saury': '烤秋刀魚', 'sukiyaki': '壽喜燒',
    'sweet and sour pork': '糖醋排骨', 'lightly roasted fish': '炙燒魚',
    'steamed egg hotchpotch': '茶碗蒸', 'tempura': '天婦羅', 'fried chicken': '炸雞',
    'sirloin cutlet': '沙朗牛排', 'nanbanzuke': '南蠻漬', 'boiled fish': '水煮魚',
    'seasoned beef with potatoes': '馬鈴薯燉牛肉', 'hambarg steak': '漢堡排', 'steak': '牛排',
    'dried fish': '魚乾', 'ginger pork saute': '薑汁燒肉', 'spicy chili-flavored tofu': '麻婆豆腐',
    'yakitori': '日式烤雞串', 'cabbage roll': '高麗菜捲', 'egg sunny-side up': '太陽蛋', 'natto': '納豆',
    'cold tofu': '冷豆腐', 'egg roll': '蛋捲', 'chilled noodle': '涼麵',
    'stir-fried beef and peppers': '青椒炒牛肉', 'simmered pork': '控肉',
    'boiled chicken and vegetables': '水煮雞肉蔬菜', 'sashimi bowl': '生魚片丼', 'sushi bowl': '壽司丼',
    'fish-shaped pancake with bean jam': '鯛魚燒', 'shrimp with chili sauce': '乾燒蝦仁',
    'roast chicken': '烤雞', 'steamed meat dumpling': '燒賣', 'omelet with fried rice': '蛋包飯',
    'cutlet curry': '炸豬排咖哩', 'spaghetti meat sauce': '義大利肉醬麵', 'fried shrimp': '炸蝦',
    'potato salad': '馬鈴薯沙拉', 'green salad': '生菜沙拉', 'macaroni salad': '通心粉沙拉',
    'Japanese tofu and vegetable chowder': '日式豆腐蔬菜雜燴', 'pork miso soup': '豬肉味噌湯',
    'chinese soup': '中式湯', 'beef bowl': '牛丼', 'kinpira-style sauteed burdock': '金平牛蒡',
    'rice ball': '飯糰', 'pizza toast': '披薩吐司', 'dipping noodles': '沾麵', 'hot dog': '熱狗',
    'french fries': '薯條', 'mixed rice': '什錦飯', 'goya chanpuru': '沖繩苦瓜炒什錦',
    'green curry': '綠咖哩', 'okinawa soba': '沖繩麵', 'mango pudding': '芒果布丁',
    'almond jelly': '杏仁豆腐', 'jjigae': '韓式鍋物', 'dak galbi': '辣炒雞排', 'dry curry': '乾咖哩',
    'kamameshi': '釜飯', 'rice vermicelli': '米粉', 'paella': '西班牙海鮮飯', 'tanmen': '湯麵',
    'kushikatu': '串炸', 'yellow curry': '黃咖哩', 'pancake': '鬆餅', 'champon': '強棒麵',
    'crepe': '可麗餅', 'tiramisu': '提拉米蘇', 'waffle': '鬆餅', 'rare cheese cake': '生乳酪蛋糕',
    'shortcake': '草莓蛋糕', 'chop suey': '炒雜碎', 'twice cooked pork': '回鍋肉',
    'mushroom risotto': '蘑菇燉飯', 'samul': '四物', 'zoni': '日式年糕湯', 'french toast': '法式吐司',
    'fine white noodles': '素麵', 'minestrone': '義大利蔬菜湯', 'pot au feu': '法式燉菜鍋',
    'chicken nugget': '雞塊', 'namero': '生魚たたき', 'french bread': '法國麵包', 'rice gruel': '粥',
    'broiled eel bowl': '鰻魚丼', 'clear soup': '清湯', 'yudofu': '湯豆腐', 'mozuku': '水雲',
    'inarizushi': '稻荷壽司', 'pork loin cutlet': '里肌豬排', 'pork fillet cutlet': '菲力豬排',
    'chicken cutlet': '雞排', 'ham cutlet': '火腿排', 'minced meat cutlet': '絞肉排',
    'thinly sliced raw horsemeat': '生馬肉', 'bagel': '貝果', 'scone': '司康', 'tortilla': '墨西哥薄餅',
    'tacos': '塔可', 'nachos': '墨西哥玉米片', 'meat loaf': '肉塊', 'scrambled egg': '炒蛋',
    'rice gratin': '焗烤飯', 'lasagna': '千層麵', 'Caesar salad': '凱薩沙拉', 'oatmeal': '燕麥片',
    'fried pork dumplings served in soup': '湯餃', 'oshiruko': '日式紅豆湯', 'muffin': '瑪芬',
    'popcorn': '爆米花', 'cream puff': '泡芙', 'doughnut': '甜甜圈', 'apple pie': '蘋果派',
    'parfait': '百匯', 'fried pork in scoop': '炸豬排', 'lamb kebabs': '羊肉串',
    'dish consisting of stir-fried potato, eggplant and green pepper': '地三鮮', 'roast duck': '烤鴨',
    'hot pot': '火鍋', 'pork belly': '五花肉', 'xiao long bao': '小籠包', 'moon cake': '月餅',
    'custard tart': '蛋塔', 'beef noodle soup': '牛肉麵', 'pork cutlet': '豬排',
    'minced pork rice': '滷肉飯', 'fish ball soup': '魚丸湯', 'oyster omelette': '蚵仔煎',
    'glutinous oil rice': '油飯', 'turnip pudding': '蘿蔔糕', 'stinky tofu': '臭豆腐',
    'lemon fig jelly': '檸檬無花果凍', 'khao soi': '泰北咖哩麵', 'Sour prawn soup': '泰式酸辣蝦湯',
    'Thai papaya salad': '涼拌青木瓜', 'boned, sliced Hainan-style chicken with marinated rice': '海南雞飯',
    'hot and sour, fish and vegetable ragout': '酸辣魚蔬菜燴', 'stir-fried mixed vegetables': '炒時蔬',
    'beef in oyster sauce': '蠔油牛肉', 'pork satay': '豬肉沙嗲', 'spicy chicken salad': '涼拌辣雞',
    'noodles with fish curry': '魚咖哩麵', 'Pork Sticky Noodles': '豬肉羹麵', 'Pork with lemon': '檸檬豬肉',
    'stewed pork leg': '燉豬腳', 'charcoal-boiled pork neck': '炭烤豬頸肉', 'fried mussel pancakes': '泰式淡菜煎',
    'Deep Fried Chicken Wing': '炸雞翅', 'Barbecued red pork in sauce with rice': '叉燒飯',
    'Rice with roast duck': '燒鴨飯', 'Rice crispy pork': '脆皮燒肉飯', 'Wonton soup': '雲吞湯',
    'Chicken Rice Curry With Coconut': '椰漿咖哩雞飯', 'Crispy Noodles': '廣州炒麵',
    'Egg Noodle In Chicken Yellow Curry': '黃咖哩雞肉麵', 'coconut milk soup': '椰奶湯',
    'pho': '越南河粉', 'Hue beef rice vermicelli soup': '順化牛肉米粉湯', 'Vermicelli noodles with snails': '螺螄粉',
    'Fried spring rolls': '炸春捲', 'Steamed rice roll': '腸粉', 'Shrimp patties': '蝦餅',
    'ball shaped bun with pork': '肉包', 'Coconut milk-flavored crepes with shrimp and beef': '越南煎餅',
    'Small steamed savory rice pancake': '越式碗粿', 'Glutinous Rice Balls': '湯圓',
    'loco moco': '夏威夷漢堡飯', 'haupia': '夏威夷椰子布丁', 'malasada': '夏威夷甜甜圈',
    'laulau': '勞勞', 'spam musubi': '午餐肉飯糰', 'oxtail soup': '牛尾湯', 'adobo': '菲律賓醋烹雞',
    'lumpia': '菲律賓春捲', 'brownie': '布朗尼', 'churro': '吉拿棒', 'jambalaya': '什錦飯',
    'nasi goreng': '印尼炒飯', 'ayam goreng': '印尼炸雞', 'ayam bakar': '印尼烤雞', 'bubur ayam': '印尼雞粥',
    'gulai': '古來', 'laksa': '叻沙', 'mie ayam': '雞肉麵', 'mie goreng': '印尼炒麵', 'nasi campur': '印尼什錦飯',
    'nasi padang': '巴東飯', 'nasi uduk': '椰漿飯', 'babi guling': '烤乳豬', 'kaya toast': '咖椰吐司',
    'bak kut teh': '肉骨茶', 'curry puff': '咖哩餃', 'chow mein': '炒麵', 'zha jiang mian': '炸醬麵',

    'kung pao chicken': '宮保雞丁', 'crullers': '油條', 'eggplant with garlic sauce': '魚香茄子',
    'three cup chicken': '三杯雞', 'bean curd family style': '家常豆腐',
    'salt & pepper fried shrimp with shell': '椒鹽蝦', 'baked salmon': '烤鮭魚',
    'braised pork meat ball with napa cabbage': '紅燒獅子頭', 'winter melon soup': '冬瓜湯',
    'steamed spareribs': '蒸排骨', 'chinese pumpkin pie': '南瓜餅', 'eight treasure rice': '八寶飯',
    'hot & sour soup': '酸辣湯'
}

# ===============================================================
# 2. 輔助函式
# ===============================================================

def translate_text(text, target='zh-TW'):
    """翻譯文字"""
    if not text:
        return ""
    try:
        return GoogleTranslator(source='auto', target=target).translate(text)
    except Exception:
        return text

def parse_index(description):
    """從 FatSecret 的描述文字中解析營養成分"""
    index = {}
    cal_match = re.search(r"Calories:\s*([\d.]+)kcal", description)
    fat_match = re.search(r"Fat:\s*([\d.]+)g", description)
    carb_match = re.search(r"Carbs:\s*([\d.]+)g", description)
    protein_match = re.search(r"Protein:\s*([\d.]+)g", description)

    if cal_match: index["熱量 (kcal)"] = f"{float(cal_match.group(1)):.2f}"
    if fat_match: index["脂肪 (g)"] = f"{float(fat_match.group(1)):.2f}"
    if carb_match: index["碳水化合物 (g)"] = f"{float(carb_match.group(1)):.2f}"
    if protein_match: index["蛋白質 (g)"] = f"{float(protein_match.group(1)):.2f}"
    return index

def search_food_index(food_name):
    """查詢單一食物的營養資訊"""
    auth = OAuth1(CONSUMER_KEY, CONSUMER_SECRET)
    params = {
        "method": "foods.search",
        "search_expression": food_name,
        "format": "json",
        "max_results": 1  # 只取最相關的一筆
    }
    try:
        res = requests.get(API_BASE, params=params, auth=auth)
        res.raise_for_status()  # 如果請求失敗則拋出例外
        data = res.json()

        if "foods" in data and "food" in data["foods"] and data["foods"]["food"]:
            food_item = data["foods"]["food"]
            # API 回傳的 food 有時是 list 有時是 dict, 做個統一處理
            if isinstance(food_item, list):
                food_item = food_item[0]

            food_name_cn = translate_text(food_item.get("food_name"))
            desc_cn = translate_text(food_item.get("food_description"))
            index = parse_index(food_item.get("food_description", ""))
            
            return {
                "food_name": food_name_cn,
                "food_description": desc_cn,
                "index": index
            }
    except requests.exceptions.RequestException as e:
        print(f"查詢 API 時發生錯誤: {e}")
    
    return None

# ===============================================================
# 3. Flask 路由
# ===============================================================

@app.route("/", methods=["GET", "POST"])
def main_page():
    if request.method == "POST":
        if 'file' not in request.files:
            return render_template("index.html", error="沒有上傳檔案")
        
        file = request.files['file']
        if file.filename == '':
            return render_template("index.html", error="沒有選擇檔案")

        try:
            # --- 影像處理與辨識 ---
            image_bytes = file.read()
            pil_image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            
            # 進行 YOLO 推論
            results = model(pil_image)
            
            # 準備繪圖用的 OpenCV 圖片
            cv_image = np.array(pil_image)
            cv_image = cv2.cvtColor(cv_image, cv2.COLOR_RGB2BGR)

            detected_foods = []
            food_infos = []
            seen_foods = set() # 用來避免重複查詢

            # --- 處理辨識結果 ---
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    conf = round(float(box.conf[0]), 2)
                    if conf < 0.5: # 信心度太低就忽略
                        continue

                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cls = int(box.cls[0])
                    
                    eng_name = model.names[cls]
                    
                    # 翻譯成中文
                    chi_name = item_translation.get(eng_name, eng_name)

                    # 加入偵測到的食物清單 (給前端顯示用)
                    detected_foods.append({'name': chi_name, 'confidence': f"{conf:.2f}"})
                    
                    # 在圖片上繪製方框與標籤
                    label = f"{chi_name} {conf}"
                    cv2.rectangle(cv_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(cv_image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    # --- 查詢營養資訊 (避免重複) ---
                    if eng_name not in seen_foods:
                        seen_foods.add(eng_name)
                        index_data = search_food_index(eng_name)
                        
                        if index_data:
                            # 成功查到資料
                             food_infos.append({
                                'food_name': chi_name, # 使用我們字典的中文名
                                'confidence': f"{conf:.2f}",
                                'food_description': index_data['food_description'],
                                'index': index_data['index']
                            })
                        else:
                            # 查無資料
                            food_infos.append({
                                'food_name': chi_name,
                                'confidence': f"{conf:.2f}",
                                'food_description': "查無此食物的詳細營養資訊。",
                                'index': None
                            })
            
            # --- 將標記後的圖片轉為 Base64 ---
            _, buffer = cv2.imencode('.jpg', cv_image)
            result_img_base64 = base64.b64encode(buffer).decode('utf-8')

            return render_template("index.html", 
                                   result_img=result_img_base64,
                                   detected_foods=detected_foods,
                                   food_infos=food_infos)

        except Exception as e:
            return render_template("index.html", error=f"處理過程中發生錯誤: {e}")

    # 如果是 GET 請求，只顯示上傳頁面
    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)

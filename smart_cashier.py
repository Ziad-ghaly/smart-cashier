import cv2
import numpy as np
import time
import os
import urllib.request
from collections import deque, Counter
from ultralytics import YOLO
import mediapipe as mp

# ===== قايمة الأسعار (غيروها براحتكم) =====
PRICES = {
    "cell phone": 25000.0, "laptop": 40000.0, "mouse": 300.0, "keyboard": 600.0,
    "backpack": 800.0, "handbag": 1200.0, "book": 40.0, "scissors": 25.0,
    "bottle": 10.0, "cup": 15.0, "apple": 5.0, "banana": 3.0,
    "orange": 4.0, "donut": 20.0,
}
CURRENCY = "EGP"
CONF = 0.45
WINDOW = 10
HOLD_FRAMES = 12          # كام فريم الإشارة لازم تفضل عشان تتنفذ
FONT = cv2.FONT_HERSHEY_SIMPLEX

try:
    import winsound
    def beep():
        winsound.Beep(1500, 120)
except ImportError:
    def beep():
        pass

# ===== موديل كشف المنتجات =====
model = YOLO("yolov8n.pt")
class_ids = [i for i, n in model.names.items() if n in PRICES]

# ===== موديل الإشارات (بيتحمل أوتوماتيك أول مرة) =====
GESTURE_MODEL = "gesture_recognizer.task"
if not os.path.exists(GESTURE_MODEL):
    print("Downloading gesture model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
        "gesture_recognizer/float16/1/gesture_recognizer.task", GESTURE_MODEL)

options = mp.tasks.vision.GestureRecognizerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=GESTURE_MODEL),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2)
recognizer = mp.tasks.vision.GestureRecognizer.create_from_options(options)

cap = cv2.VideoCapture(0)
history = deque(maxlen=WINDOW)
os.makedirs("receipts", exist_ok=True)

cart = Counter()
added_log = []
pending, pending_time = None, 0      # المنتج اللي قدام الكاميرا دلوقتي
gesture_name, hold, armed = None, 0, True
paid_until, paid_cart = 0, {}
msg, msg_until = "", 0
last_ts = 0


# ---------- أدوات مساعدة ----------
def flash(text):
    global msg, msg_until
    msg, msg_until = text, time.time() + 1.5


def stable_counts():
    result = {}
    for name in PRICES:
        values = [c.get(name, 0) for c in history]
        n = int(round(np.median(values))) if values else 0
        if n > 0:
            result[name] = n
    return result


def get_gesture(frame):
    global last_ts
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    ts = max(last_ts + 1, int(time.time() * 1000))
    last_ts = ts
    res = recognizer.recognize_for_video(image, ts)
    found = [g[0].category_name for g in res.gestures if g and g[0].score > 0.6]
    for g in ("Thumb_Up", "Thumb_Down", "Victory"):
        if g in found:
            return g, res.hand_landmarks
    return None, res.hand_landmarks


# ---------- أوامر السلة ----------
def add_item(name):
    if not name:
        flash("No item detected!")
        return
    cart[name] += 1
    added_log.append(name)
    beep()
    flash(f"Added: {name}")


def undo():
    if not added_log:
        flash("Cart is empty")
        return
    name = added_log.pop()
    cart[name] -= 1
    if cart[name] <= 0:
        del cart[name]
    flash(f"Removed: {name}")


def pay(screen, total):
    global paid_cart, paid_until
    if not cart:
        flash("Cart is empty")
        return
    save_receipt(dict(cart), total, screen)
    paid_cart = dict(cart)
    paid_until = time.time() + 4
    cart.clear()
    added_log.clear()


def save_receipt(items, total, image):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    lines = ["SMART CASHIER", time.strftime("%Y-%m-%d %H:%M:%S"), "-" * 34]
    for name, n in items.items():
        lines.append(f"{n} x {name:<14}{n * PRICES[name]:>12.2f}")
    lines += ["-" * 34, f"TOTAL: {total:.2f} {CURRENCY}"]
    with open(f"receipts/receipt_{stamp}.txt", "w") as f:
        f.write("\n".join(lines))
    cv2.imwrite(f"receipts/receipt_{stamp}.png", image)
    print("\n".join(lines))


# ---------- الرسم ----------
def draw_boxes(frame, boxes):
    for (x1, y1, x2, y2, name) in boxes:
        color = (0, 255, 120) if name == pending else (0, 200, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{name}  {PRICES[name]:.0f} {CURRENCY}"
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.55, 2)
        ty = max(y1, th + 10)
        cv2.rectangle(frame, (x1, ty - th - 10), (x1 + tw + 8, ty), color, -1)
        cv2.putText(frame, label, (x1 + 4, ty - 6), FONT, 0.55, (0, 0, 0), 2)


def draw_hands(frame, hands):
    h, w = frame.shape[:2]
    for hand in hands:
        for lm in hand:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 3, (255, 200, 0), -1)


def draw_status(frame):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 60), (w, h), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    if pending:
        cv2.putText(frame, f"Detected: {pending} ({PRICES[pending]:.0f} {CURRENCY})",
                    (15, h - 35), FONT, 0.6, (0, 255, 120), 2)
        cv2.putText(frame, "Thumbs up to add to cart", (15, h - 12), FONT, 0.5, (220, 220, 220), 1)
    else:
        cv2.putText(frame, "Show an item to the camera", (15, h - 25), FONT, 0.6, (180, 180, 180), 1)

    if gesture_name and armed:          # شريط تحميل الإشارة
        p = min(hold / HOLD_FRAMES, 1.0)
        cv2.putText(frame, gesture_name, (w - 170, h - 35), FONT, 0.55, (255, 200, 0), 2)
        cv2.rectangle(frame, (w - 170, h - 25), (w - 20, h - 15), (80, 80, 80), -1)
        cv2.rectangle(frame, (w - 170, h - 25), (w - 170 + int(150 * p), h - 15), (255, 200, 0), -1)

    if time.time() < msg_until:         # رسالة "Added" أو "Removed"
        (tw, th), _ = cv2.getTextSize(msg, FONT, 0.8, 2)
        x = (w - tw) // 2
        cv2.rectangle(frame, (x - 15, 15), (x + tw + 15, 30 + th), (0, 170, 60), -1)
        cv2.putText(frame, msg, (x, 22 + th), FONT, 0.8, (255, 255, 255), 2)


def draw_panel(h, items, paid=False):
    W = 380
    panel = np.full((h, W, 3), (35, 30, 28), np.uint8)
    cv2.putText(panel, "SMART CASHIER", (20, 45), FONT, 0.9, (0, 220, 255), 2)
    cv2.putText(panel, time.strftime("%Y-%m-%d  %H:%M"), (20, 72), FONT, 0.45, (180, 180, 180), 1)
    cv2.line(panel, (20, 85), (W - 20, 85), (90, 90, 90), 1)

    y = 120
    total = sum(n * PRICES[name] for name, n in items.items())
    if not items:
        cv2.putText(panel, "Your cart is empty", (20, y), FONT, 0.55, (150, 150, 150), 1)

    for name, n in items.items():
        if y > h - 175:
            cv2.putText(panel, "...", (20, y), FONT, 0.6, (255, 255, 255), 1)
            break
        txt = f"{n * PRICES[name]:.2f}"
        cv2.putText(panel, f"{n} x {name}", (20, y), FONT, 0.6, (255, 255, 255), 1)
        (tw, _), _ = cv2.getTextSize(txt, FONT, 0.6, 1)
        cv2.putText(panel, txt, (W - 20 - tw, y), FONT, 0.6, (255, 255, 255), 1)
        y += 32

    cv2.line(panel, (20, h - 150), (W - 20, h - 150), (90, 90, 90), 1)
    cv2.putText(panel, "TOTAL", (20, h - 115), FONT, 0.9, (255, 255, 255), 2)
    t = f"{total:.2f} {CURRENCY}"
    (tw, _), _ = cv2.getTextSize(t, FONT, 0.9, 2)
    cv2.putText(panel, t, (W - 20 - tw, h - 115), FONT, 0.9, (0, 255, 120), 2)

    if paid:
        cv2.rectangle(panel, (20, h - 100), (W - 20, h - 65), (0, 170, 60), -1)
        cv2.putText(panel, "PAID - THANK YOU!", (45, h - 75), FONT, 0.75, (255, 255, 255), 2)

    cv2.putText(panel, "Like: Add | Dislike: Remove | Peace: Pay", (20, h - 40), FONT, 0.42, (255, 200, 0), 1)
    cv2.putText(panel, "Keys: A Add  U Undo  ENTER Pay  R Reset  Q Quit", (20, h - 15), FONT, 0.4, (200, 200, 200), 1)
    return panel, total


# ---------- البرنامج الرئيسي ----------
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    now = time.time()
    paid = now < paid_until

    # 1) كشف المنتجات
    result = model(frame, conf=CONF, classes=class_ids, verbose=False)[0]
    boxes, c = [], Counter()
    for b in result.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        name = model.names[int(b.cls[0])]
        boxes.append((x1, y1, x2, y2, name))
        c[name] += 1
    history.append(c)
    seen_now = stable_counts()

    if boxes:   # المنتج المختار = أكبر حاجة قدام الكاميرا
        biggest = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        if biggest[4] in seen_now:
            pending, pending_time = biggest[4], now
    if now - pending_time > 0.7:
        pending = None

    # 2) قراءة الإشارة
    g, hands = get_gesture(frame)
    if g != gesture_name:
        gesture_name, hold, armed = g, 0, True
    if g:
        hold += 1

    do_pay = False
    if g and armed and hold >= HOLD_FRAMES and not paid:
        armed = False
        if g == "Thumb_Up":
            add_item(pending)
        elif g == "Thumb_Down":
            undo()
        elif g == "Victory":
            do_pay = True

    # 3) الرسم
    draw_boxes(frame, boxes)
    draw_hands(frame, hands)
    draw_status(frame)
    items = paid_cart if paid else dict(cart)
    panel, total = draw_panel(frame.shape[0], items, paid)
    screen = np.hstack([frame, panel])

    if do_pay:
        pay(screen, total)

    cv2.imshow("Smart Cashier", screen)

    # 4) الكيبورد (احتياطي لو الإشارات مش شغالة)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('a') and not paid:
        add_item(pending)
    elif key == ord('u'):
        undo()
    elif key in (13, 10) and not paid:
        pay(screen, total)
    elif key == ord('r'):
        cart.clear()
        added_log.clear()
        paid_until = 0

cap.release()
cv2.destroyAllWindows()
recognizer.close()
import cv2
import numpy as np
import datetime
import os
import pickle
import mediapipe as mp
import time
import math  
from Tone import Tone  

# --- Parametrii ORIGINALI pentru detecția Dwell + Speed ---
PRESS_DURATION = 0.08   # secunde necesare pentru apăsare la viteză mică
SPEED_THRESHOLD = 60    # pixeli/secundă, sub care se consideră apăsarea validă
PER_KEY_COOLDOWN = 0.25  # cooldown între apăsări repetate ale aceleiași taste
FINGER_TIP_INDEX = 8    # Folosim indexul 8 pentru vârful arătătorului

# --- Parametrul ORIGINAL pentru EMA ---
EMA_ALPHA = 0.7  # Factorul de netezire original

# --- Parametrul ORIGINAL pentru redimensionarea imaginii ---
detection_scale = 0.5 # Procesare la 50% din rezoluția originală

# Dicționare pentru urmărire (globale în implementarea originală)
last_finger_positions = {}
last_finger_times = {}
press_start_times = {}
last_press_times = {}
smoothed_positions = {}

# --- Cale pentru salvarea pozelor ---
SAVE_PATH = "D:/LICENTA/poze_tastaturi"
if not os.path.exists(SAVE_PATH):
    os.makedirs(SAVE_PATH)

def get_layouts():
    # Layout-urile originale, inclusiv cel științific
    return {
        "numeric": [
            ['CE','C','DEL',' '],
            ['7', '8', '9', '+'],
            ['4', '5', '6', '-'],
            ['1', '2', '3', '*'],
            ['0', '.', '=', '/']
        ],
        "piano": [
            ['C',  'D',  'E',  'F',  'G',  'A',  'B'],
            [' ',  'C#', 'D#', 'F#', 'G#', 'A#',  ' '],
        ],
        "scientific": [
            ['sin', 'cos', 'tan', 'log', 'ln' ], # log=log10, ln=log natural
            ['(',   ')',   '^',   '√',   '%'  ], # ^ = putere, √ = sqrt, % = modulo
            ['7',   '8',   '9',   '/',   'CE' ],
            ['4',   '5',   '6',   '*',   'C'  ],
            ['1',   '2',   '3',   '-',   'Ans'], # Ans = ultimul rezultat
            ['0',   '.',   '=',   '+',   'Mem']  # Mem = momentan doar inserează/citește 0.0
        ],
        "piano_warped": [
            ['C',  'D',  'E',  'F',  'G',  'A',  'B'],
            [' ',  'C#', 'D#', 'F#', 'G#', 'A#',  ' '],
        ],
    }

def order_points(pts):
    # Funcția originală
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

# --- Funcția de evaluare modificată pentru corectitudine științifică ---
def evaluate_expression(expression: str) -> str:
    """Evaluează expresia matematică în mod sigur, permițând funcții math."""
    processed_expr = expression # Inițializează cu expresia originală

    try:
        # 1. Pre-procesare și înlocuiri
        processed_expr = expression.replace('^', '**')
        processed_expr = processed_expr.replace('√', 'sqrt')
        # Înlocuiește etichetele funcțiilor cu cele interne
        processed_expr = processed_expr.replace('ln(', 'log(')     # ln devine math.log (natural)
        processed_expr = processed_expr.replace('log(', 'log10(')  # log devine math.log10 (zecimal)

        # 2. Definirea contextului sigur pentru eval()
        def sin_deg(x): return math.sin(math.radians(x))
        def cos_deg(x): return math.cos(math.radians(x))
        def tan_deg(x): return math.tan(math.radians(x))
        def asin_deg(x): return math.degrees(math.asin(x))
        def acos_deg(x): return math.degrees(math.acos(x))
        def atan_deg(x): return math.degrees(math.atan(x))

        safe_locals = {
            "sin": sin_deg, "cos": cos_deg, "tan": tan_deg,
            "asin": asin_deg, "acos": acos_deg, "atan": atan_deg,
            "sqrt": math.sqrt,
            "log": math.log, "log10": math.log10,
            "abs": abs, "max": max, "min": min, "round": round,
            "exp": math.exp, "pow": pow,
            "pi": math.pi, "e": math.e,
        }
        safe_globals = {"__builtins__": {}}

        # 3. Evaluare
        result = eval(processed_expr, safe_globals, safe_locals)

        # 4. Post-procesare și formatare rezultat
        if isinstance(result, (int, float)):
             result_str = ('%.10f' % result).rstrip('0').rstrip('.')
             if 'e' in result_str or (abs(result) > 1e12 or (abs(result) < 1e-9 and result != 0)):
                  result_str = f"{result:.6e}"
        else:
             result_str = str(result)

        if len(result_str) > 30: return result_str[:27] + "..."
        return result_str

    except (SyntaxError, NameError, TypeError, ZeroDivisionError, OverflowError, ValueError) as e:
        print(f"Eroare evaluare: {type(e).__name__} - {e}, Expr: '{expression}', Procesat: '{processed_expr}'")
        return "Error"
    except Exception as e:
        print(f"Eroare necunoscută: {type(e).__name__} - {e}, Expr: '{expression}', Procesat: '{processed_expr}'")
        return "Error: Unknown"


class NumericKeyboardDetector:
    def __init__(self, margin_percent=0.2, key_spacing=5, layout=None):
        self.layout_name = "unknown"
        self.keys_file = f'{self.layout_name}_keyboard_keys.pkl'
        self.keys = []
        self.is_calibrated = False
        self.margin_percent = margin_percent
        self.key_spacing = key_spacing
        self.layout = layout if layout is not None else get_layouts()["numeric"]
        # Adăugare stare pentru Ans și Mem
        self.last_result = None
        self.memory_value = 0.0

    def set_layout_name(self, name):
        # Metoda originală
        self.layout_name = name
        self.keys_file = f'{self.layout_name}_keyboard_keys.pkl'
        self.load_keys()

    def load_keys(self):
        # Metoda originală
        if os.path.exists(self.keys_file):
            try:
                with open(self.keys_file, 'rb') as f:
                    self.keys = pickle.load(f)
                self.is_calibrated = True
                print(f"S-au încărcat {len(self.keys)} taste din fișier: {self.keys_file}")
            except Exception as e:
                print(f"Eroare la încărcarea tastelor ({self.keys_file}): {e}")
                self.keys = []
                self.is_calibrated = False
        else:
            print(f"Fișierul de calibrare nu există: {self.keys_file}")
            self.is_calibrated = False

    def save_keys(self):
        # Metoda originală
        if not self.layout_name or self.layout_name == "unknown":
            print("EROARE: Numele layout-ului nu este setat, salvarea a eșuat.")
            return
        # Am adăugat verificarea calibrării și existenței tastelor
        if not self.is_calibrated or not self.keys:
             print("Avertisment: Tastatura nu este calibrată sau nu are taste definite. Salvare anulată.")
             return
        try:
            with open(self.keys_file, 'wb') as f:
                pickle.dump(self.keys, f)
            print(f"S-au salvat {len(self.keys)} taste în fișier: {self.keys_file}")
        except Exception as e:
            print(f"EROARE la salvarea tastelor ({self.keys_file}): {e}")

    def set_layout(self, new_layout_name):
        # Metodă modificată ușor pentru a actualiza layout-ul intern
        layouts = get_layouts()
        new_layout = layouts.get(new_layout_name)
        if new_layout:
            self.layout = new_layout
            self.set_layout_name(new_layout_name) # Asta se ocupă și de load_keys
            if not self.is_calibrated:
                self.keys = [] # Asigură resetarea tastelor dacă nu s-a încărcat din fișier
            print(f"Layout schimbat în: {new_layout_name}")
            # Resetăm starea specifică la schimbarea layout-ului
            self.last_result = None
            self.memory_value = 0.0
        else:
            print(f"Eroare: Layout-ul '{new_layout_name}' nu a fost găsit.")


    def calibrate(self, frame, fixed_position=None):
        # Metoda originală (cu mici corecții la calculul dimensiunilor)
        height, width = frame.shape[:2]
        if fixed_position:
            x, y, keyboard_width, keyboard_height = fixed_position
            x = max(0, x); y = max(0, y)
            keyboard_width = min(width - x, keyboard_width)
            keyboard_height = min(height - y, keyboard_height)
        else:
            if isinstance(self.margin_percent, dict):
                margin_top = int(height * self.margin_percent['top'])
                margin_bottom = int(height * self.margin_percent['bottom'])
                margin_left = int(width * self.margin_percent['left'])
                margin_right = int(width * self.margin_percent['right'])
            else:
                margin_top = int(height * self.margin_percent)
                margin_bottom = int(height * self.margin_percent)
                margin_left = int(width * self.margin_percent)
                margin_right = int(width * self.margin_percent)
            keyboard_width = width - margin_left - margin_right
            keyboard_height = height - margin_top - margin_bottom
            x, y = margin_left, margin_top

        if keyboard_width <= 0 or keyboard_height <= 0:
            print(f"Eroare: Dimensiuni invalide pentru calibrare ({keyboard_width}x{keyboard_height}).")
            self.is_calibrated = False; self.keys = []
            return frame

        rows = len(self.layout)
        cols = max(len(row) for row in self.layout) if rows > 0 and any(self.layout) else 0

        if rows == 0 or cols == 0:
            print("Eroare: Layout invalid."); self.is_calibrated = False; self.keys = []
            return frame

        total_h_spacing_max = (cols - 1) * self.key_spacing
        total_v_spacing = (rows - 1) * self.key_spacing
        net_w_max = max(1, keyboard_width - total_h_spacing_max)
        net_h = max(1, keyboard_height - total_v_spacing)
        base_key_width = net_w_max / cols
        base_key_height = net_h / rows

        self.keys = []
        current_y = float(y)
        for row in self.layout:
            current_x = float(x)
            row_len = len(row)
            if row_len == 0:
                current_y += base_key_height + self.key_spacing
                continue
            row_total_spacing = (row_len - 1) * self.key_spacing
            row_net_w = max(1, keyboard_width - row_total_spacing)
            row_key_width = row_net_w / row_len if row_len > 0 else base_key_width
            for label in row:
                x1 = current_x; y1 = current_y
                x2 = current_x + row_key_width; y2 = current_y + base_key_height
                self.keys.append({'coords': (int(x1), int(y1), int(x2), int(y2)), 'label': label})
                current_x = x2 + self.key_spacing
            current_y += base_key_height + self.key_spacing

        self.is_calibrated = True
        self.save_keys()
        print(f"Calibrare finalizată. {len(self.keys)} taste definite.")
        return frame

    def draw_keyboard(self, frame):
        # Metoda originală (fără efectul de apăsare separat)
        if not self.is_calibrated:
            cv2.putText(frame, "Tastatura NU este calibrata! Apasa 'c' sau 'a'.",
                        (50, frame.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0, 0, 255), 2)
            return frame

        for key in self.keys:
            x1, y1, x2, y2 = key['coords']
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = key['label']
            if label and label.strip():
                padding = 5; w = x2 - x1; h = y2 - y1
                if w <= 0 or h <= 0: continue
                font_scale = 1.0; font = cv2.FONT_HERSHEY_SIMPLEX; thickness = 2
                while True:
                    (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
                    if tw < w - 2 * padding and th < h - 2 * padding: break
                    if font_scale <= 0.2: break
                    font_scale -= 0.1
                tx = x1 + (w - tw) // 2; ty = y1 + (h + th) // 2
                cv2.putText(frame, label, (tx, ty), font, font_scale, (255, 0, 0), thickness)
        return frame

    def display_input(self, frame, input_text):
        # Metoda originală (fără împărțire pe rânduri)
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (10, 10), (w - 10, 50), (255, 255, 255), -1)
        cv2.rectangle(frame, (10, 10), (w - 10, 50), (0, 0, 0), 2)
        cv2.putText(frame, input_text, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        return frame

    def auto_calibrate(self, frame):
        # Metoda originală (fără CLAHE sau Morph Close)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        edged = cv2.Canny(blurred, 40, 120) # Praguri originale
        contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        screenCnt = None
        frame_area = frame.shape[0] * frame.shape[1]
        min_area = frame_area * 0.08 # Prag arie original
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area: continue
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                screenCnt = approx
                print(f"Contur patrulater găsit cu aria: {area:.0f}")
                break
        if screenCnt is None:
            print("AUTO-CALIBRARE EȘUATĂ: Nu s-a detectat un contur patrulater adecvat.")
            self.is_calibrated = False; return frame
        cv2.drawContours(frame, [screenCnt], -1, (0, 255, 255), 3)
        pts = screenCnt.reshape(4, 2)
        rect = order_points(pts)
        (tl, tr, br, bl) = rect
        widthA = np.sqrt(((br[0] - bl[0])**2) + ((br[1] - bl[1])**2))
        widthB = np.sqrt(((tr[0] - tl[0])**2) + ((tr[1] - tl[1])**2))
        maxWidth = max(int(widthA), int(widthB))
        heightA = np.sqrt(((tr[0] - br[0])**2) + ((tr[1] - br[1])**2))
        heightB = np.sqrt(((tl[0] - bl[0])**2) + ((tl[1] - bl[1])**2))
        maxHeight = max(int(heightA), int(heightB))
        if maxWidth <= 0 or maxHeight <= 0:
            print("AUTO-CALIBRARE EȘUATĂ: Dimensiuni calculate invalide pentru warp.")
            self.is_calibrated = False; return frame
        dst = np.array([[0, 0], [maxWidth - 1, 0], [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]], dtype="float32")
        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(frame.copy(), M, (maxWidth, maxHeight)) # Folosim copie
        self.calibrate(warped, fixed_position=(0, 0, maxWidth, maxHeight)) # Calibrează pe warped
        if not self.is_calibrated:
            print("AUTO-CALIBRARE EȘUATĂ: Calibrarea pe imaginea warped nu a reușit.")
            return frame
        try:
            if M is None or abs(np.linalg.det(M)) < 1e-6: raise ValueError("Matricea M invalidă.")
            M_inv = np.linalg.inv(M)
        except Exception as e:
            print(f"AUTO-CALIBRARE EȘUATĂ: Calcul inversă: {e}"); self.is_calibrated = False; self.keys=[]; return frame
        original_keys_coords = []
        for key in self.keys:
            x1, y1, x2, y2 = key['coords']
            pts_warped = np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype="float32")
            try:
                pts_original = cv2.perspectiveTransform(pts_warped, M_inv)
                if pts_original is None: continue
                pts_original_int = np.int32(pts_original.reshape(-1, 2))
                ox1, oy1 = np.min(pts_original_int[:, 0]), np.min(pts_original_int[:, 1])
                ox2, oy2 = np.max(pts_original_int[:, 0]), np.max(pts_original_int[:, 1])
                original_keys_coords.append({'coords': (ox1, oy1, ox2, oy2), 'label': key['label']})
            except cv2.error as e:
                print(f"Avertisment: Eroare la transformarea inversă a tastei '{key['label']}': {e}"); continue
        if not original_keys_coords:
            print("AUTO-CALIBRARE EȘUATĂ: Nicio tastă transformată."); self.is_calibrated = False; self.keys=[]; return frame
        self.keys = original_keys_coords; self.is_calibrated = True; self.save_keys()
        print("AUTO-CALIBRARE finalizată cu succes (warp).")
        return frame

# --- Funcții separate pentru procesarea inputului (pentru a păstra structura originală) ---

def _process_simple_numeric_key(key_label, current_input, keyboard_ref):
    """Procesează tastele pentru layout-ul numeric simplu."""
    result_val = None # Pentru a stoca rezultatul numeric
    if key_label == '=':
        if "=" in current_input: return ""
        result = evaluate_expression(current_input)
        if "Error" not in result:
             try:
                  # Încercăm să stocăm rezultatul numeric pentru Ans
                  result_val = float(result) # Sau int, depinde de rezultat
                  keyboard_ref.last_result = result_val
             except ValueError:
                  keyboard_ref.last_result = None # Nu s-a putut converti
        return f"{current_input} = {result}" if "Error" not in result else result
    elif key_label == 'DEL':
        if "=" in current_input: return ""
        return current_input[:-1]
    elif key_label in ['CE', 'C']:
        return ""
    elif key_label == ' ': return current_input
    else:
        if "=" in current_input: current_input = ""
        if len(current_input) > 50: return current_input
        return current_input + key_label

def _process_scientific_key(key_label, current_input, keyboard_ref):
    """Procesează tastele pentru layout-ul științific."""
    processed_input = current_input

    # Resetare input după rezultat la apăsarea unei noi cifre/funcții etc.
    if "=" in current_input and key_label not in ['+', '-', '*', '/', '^', '%', ')']:
         processed_input = ""

    if key_label == 'DEL':
        processed_input = processed_input[:-1]
    elif key_label in ['CE', 'C']:
        processed_input = ""
    elif key_label == ' ': pass
    elif key_label in ['sin', 'cos', 'tan', 'log', 'ln', '√']:
        func_name = 'sqrt' if key_label == '√' else key_label
        processed_input += func_name + "("
    elif key_label == '^': processed_input += "^"
    elif key_label == '%': processed_input += "%"
    elif key_label == 'Ans':
        if keyboard_ref.last_result is not None:
             # Folosim o formatare similară cu cea din evaluate_expression
             lr_str = ('%.10f' % keyboard_ref.last_result).rstrip('0').rstrip('.')
             processed_input += lr_str
    elif key_label == 'Mem':
        # Simplu: Inserează valoarea din memorie.
        mem_str = ('%.10f' % keyboard_ref.memory_value).rstrip('0').rstrip('.')
        processed_input += mem_str
    elif key_label in "0123456789.+-*/()":
        processed_input += key_label

    if len(processed_input) > 70: return current_input
    return processed_input


# Clasa WarpedPiano - neschimbată din original
class WarpedPianoKeyboardDetector(NumericKeyboardDetector):
    def auto_calibrate(self, frame):
        print("Se rulează auto-calibrarea specifică pentru Piano (Warped)...")
        return super().auto_calibrate(frame)

# Funcția init_keyboard - neschimbată din original
def init_keyboard(layout_type="numeric", margin_percent=None, key_spacing=5):
    layouts = get_layouts()
    selected_layout = layouts.get(layout_type, layouts["numeric"])
    print(f"Inițializare tastatură cu layout: {layout_type}")
    if margin_percent is None:
        margin_percent = 0.2
    # Alegem clasa corespunzătoare
    if layout_type == "piano_warped":
        keyboard = WarpedPianoKeyboardDetector(margin_percent=margin_percent, key_spacing=key_spacing, layout=selected_layout)
    # Folosim clasa de bază pentru celelalte
    else:
        keyboard = NumericKeyboardDetector(margin_percent=margin_percent, key_spacing=key_spacing, layout=selected_layout)

    # Setăm numele și încărcăm cheile salvate dacă există
    # Acum set_layout face parte din clasă, deci folosim direct set_layout_name
    keyboard.set_layout_name(layout_type)
    # Dacă set_layout_name nu a încărcat (fișier inexistent), is_calibrated va fi False
    return keyboard


# Funcția compute_speed - neschimbată
def compute_speed(prev_pos, current_pos, dt):
    if dt <= 1e-6: return 0.0
    dx = current_pos[0] - prev_pos[0]
    dy = current_pos[1] - prev_pos[1]
    distance = math.sqrt(dx**2 + dy**2) # sau math.hypot(dx, dy)
    return distance / dt

# Funcția update_smoothed_position - neschimbată
def update_smoothed_position(current_raw_pos, previous_smoothed_pos, alpha=EMA_ALPHA):
    alpha = max(0.0, min(1.0, alpha)) # Clamp alpha
    inv_alpha = 1.0 - alpha
    new_x = alpha * current_raw_pos[0] + inv_alpha * previous_smoothed_pos[0]
    new_y = alpha * current_raw_pos[1] + inv_alpha * previous_smoothed_pos[1]
    return (int(new_x), int(new_y))

# Definim notele de pian global dacă nu sunt în Tone.py
piano_notes = {
    "C": 261.63, "C#": 277.18, "D": 293.66, "D#": 311.13,
    "E": 329.63, "F": 349.23, "F#": 369.99, "G": 392.00,
    "G#": 415.30, "A": 440.00, "A#": 466.16, "B": 493.88
}

def main():
    layout_type = "numeric"
    keyboard_detector = init_keyboard(layout_type=layout_type, key_spacing=5)
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands_detector = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2, # Original permitea 2 mâini
        min_detection_confidence=0.6, # Praguri originale
        min_tracking_confidence=0.6
    )
    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): print("Eroare: Nu se poate deschide camera!"); return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    mode = "normal"
    current_input = ""
    manual_position = None
    drag_start = None
    is_dragging = False
    cv2.namedWindow("Virtual Keyboard")

    # Callback mouse original (cu mic fix la temp_rect)
    def mouse_callback(event, x, y, flags, param):
        nonlocal manual_position, drag_start, is_dragging, mode
        if mode != "position": return
        if event == cv2.EVENT_LBUTTONDOWN:
            drag_start = (x, y); manual_position = None; is_dragging = True; param['temp_rect'] = None
        elif event == cv2.EVENT_MOUSEMOVE and is_dragging:
            if drag_start:
                param['temp_rect'] = (drag_start[0], drag_start[1], x - drag_start[0], y - drag_start[1])
        elif event == cv2.EVENT_LBUTTONUP:
            if is_dragging and drag_start:
                x1_final=min(drag_start[0],x); y1_final=min(drag_start[1],y)
                w_final=abs(x - drag_start[0]); h_final=abs(y - drag_start[1])
                if w_final > 30 and h_final > 30: manual_position = (x1_final, y1_final, w_final, h_final)
                else: manual_position = None; print("Zona selectată manual este prea mică.")
            is_dragging = False; drag_start = None; param['temp_rect'] = None
    mouse_param = {'temp_rect': None}
    cv2.setMouseCallback("Virtual Keyboard", mouse_callback, mouse_param)

    available_layouts = list(get_layouts().keys())
    # Resetare dicționare globale la start
    last_finger_positions.clear(); last_finger_times.clear()
    press_start_times.clear(); last_press_times.clear(); smoothed_positions.clear()

    while True:
        ret, frame = cap.read()
        if not ret: print("Eroare: Frame gol."); time.sleep(0.5); continue

        # Flip original
        frame = cv2.flip(frame, -1)
        display = frame.copy()
        current_time = time.time()

        # Detecție mâini cu scalare originală
        if detection_scale < 1.0:
             frame_small = cv2.resize(frame, (0,0), fx=detection_scale, fy=detection_scale, interpolation=cv2.INTER_LINEAR)
        else:
             frame_small = frame
        rgb_frame_small = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)
        rgb_frame_small.flags.writeable = False
        results = hands_detector.process(rgb_frame_small)
        # rgb_frame_small.flags.writeable = True # Nu e necesar

        # --- Logică Moduri (Position, Calibrate, Auto-Calibrate) - Originală ---
        if mode == "position":
            cv2.putText(display, "Deseneaza zona tastaturii cu mouse-ul. Apasa Enter.", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if is_dragging and mouse_param.get('temp_rect'):
                x_s, y_s, w_t, h_t = mouse_param['temp_rect']
                cv2.rectangle(display, (x_s, y_s), (x_s + w_t, y_s + h_t), (0, 165, 255), 2)
            elif not is_dragging and manual_position:
                x, y, w, h = manual_position
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 255), 2)
                cv2.putText(display, f"Arie: {w}x{h}", (x, y - 10 if y > 10 else y + h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        elif mode == "calibrate":
            print("Se calibrează...")
            display = keyboard_detector.calibrate(frame, fixed_position=manual_position)
            manual_position = None; mode = "normal"
            last_press_times.clear(); press_start_times.clear(); smoothed_positions.clear()
            last_finger_positions.clear(); last_finger_times.clear()
            print("Calibrare finalizată." if keyboard_detector.is_calibrated else "Calibrare EȘUATĂ.")
        elif mode == "auto_calibrate":
            print("Auto-calibrare...")
            display = keyboard_detector.auto_calibrate(frame)
            mode = "normal"
            last_press_times.clear(); press_start_times.clear(); smoothed_positions.clear()
            last_finger_positions.clear(); last_finger_times.clear()
            print("Auto-calibrare finalizată." if keyboard_detector.is_calibrated else "Auto-calibrare EȘUATĂ.")

        # --- Logică Mod Normal ---
        elif mode == "normal":
            pressed_key_labels_this_frame = []
            active_finger_tips = {}

            # Procesare detecție mâini (ca în original)
            if keyboard_detector.is_calibrated and results.multi_hand_landmarks:
                for hand_index, hand_landmarks in enumerate(results.multi_hand_landmarks):
                     mp_drawing.draw_landmarks(display, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                          mp_drawing.DrawingSpec(color=(121,22,76), thickness=1, circle_radius=2),
                          mp_drawing.DrawingSpec(color=(245,117,66), thickness=1, circle_radius=1))

                     fingertip = hand_landmarks.landmark[FINGER_TIP_INDEX]
                     img_h, img_w = frame.shape[:2] # Folosim dimensiunile frame-ului original
                     x_pos = int(fingertip.x * img_w)
                     y_pos = int(fingertip.y * img_h)
                     current_raw_pos = (x_pos, y_pos)

                     finger_id = (hand_index, FINGER_TIP_INDEX)
                     if finger_id in smoothed_positions:
                         smoothed_pos = update_smoothed_position(current_raw_pos, smoothed_positions[finger_id], alpha=EMA_ALPHA)
                     else: smoothed_pos = current_raw_pos
                     smoothed_positions[finger_id] = smoothed_pos
                     active_finger_tips[hand_index] = smoothed_pos

                     speed = 0.0
                     if finger_id in last_finger_positions:
                         dt = current_time - last_finger_times.get(finger_id, current_time)
                         speed = compute_speed(last_finger_positions[finger_id], smoothed_pos, dt)
                     last_finger_positions[finger_id] = smoothed_pos
                     last_finger_times[finger_id] = current_time

                     finger_over_key = None; key_label_under_finger = None
                     for key_obj in keyboard_detector.keys:
                         x1, y1, x2, y2 = key_obj['coords']
                         if x1 <= smoothed_pos[0] <= x2 and y1 <= smoothed_pos[1] <= y2:
                             if key_obj['label'] and key_obj['label'].strip():
                                 finger_over_key = key_obj
                                 key_label_under_finger = key_obj['label']
                                 break

                     current_key_timer_id = (hand_index, FINGER_TIP_INDEX, key_label_under_finger)
                     if finger_over_key:
                         if current_key_timer_id not in press_start_times:
                             press_start_times[current_key_timer_id] = current_time
                         else:
                             time_on_key = current_time - press_start_times[current_key_timer_id]
                             # Logica originală de apăsare (fără resetare la viteză mare în timpul dwell)
                             if (time_on_key >= PRESS_DURATION and speed < SPEED_THRESHOLD):
                                 last_press = last_press_times.get(key_label_under_finger, 0)
                                 if current_time - last_press > PER_KEY_COOLDOWN:
                                     if key_label_under_finger not in pressed_key_labels_this_frame:
                                         pressed_key_labels_this_frame.append(key_label_under_finger)
                                         last_press_times[key_label_under_finger] = current_time
                                         # Ștergem timerul DUPĂ apăsare
                                         if current_key_timer_id in press_start_times:
                                              del press_start_times[current_key_timer_id]
                                         print(f"***** ACTION: Key '{key_label_under_finger}' PRESSED ***** (Duration: {time_on_key:.2f}s, Speed: {speed:.1f})")

                # Curățare timere (logica originală)
                keys_to_remove = []
                for timer_id, start_time in list(press_start_times.items()):
                     t_hand, t_finger, t_label = timer_id
                     current_smoothed_pos_for_hand = active_finger_tips.get(t_hand)
                     is_still_on_key = False
                     if current_smoothed_pos_for_hand and t_label is not None:
                         for key_obj in keyboard_detector.keys:
                             if key_obj['label'] == t_label:
                                 x1, y1, x2, y2 = key_obj['coords']
                                 if x1 <= current_smoothed_pos_for_hand[0] <= x2 and y1 <= current_smoothed_pos_for_hand[1] <= y2:
                                     is_still_on_key = True; break
                     if not is_still_on_key: keys_to_remove.append(timer_id)
                for key_id in keys_to_remove:
                     if key_id in press_start_times: del press_start_times[key_id]

            # --- Procesare taste apăsate ---
            if pressed_key_labels_this_frame:
                active_layout_type = keyboard_detector.layout_name
                for pkey in pressed_key_labels_this_frame:
                    if active_layout_type == "scientific":
                        # Caz special pentru '=' - evaluare
                        if pkey == '=':
                            result_eval = evaluate_expression(current_input)
                            if "Error" not in result_eval:
                                try:
                                     # Încercăm să stocăm rezultatul numeric pentru Ans
                                     keyboard_detector.last_result = float(result_eval)
                                except ValueError:
                                     keyboard_detector.last_result = None # Nu s-a putut converti
                                current_input += f" = {result_eval}"
                            else:
                                current_input = result_eval # Afișează direct eroarea
                                keyboard_detector.last_result = None # Resetăm Ans la eroare
                        else:
                            # Procesează tasta pentru a actualiza șirul de input
                            current_input = _process_scientific_key(pkey, current_input, keyboard_detector)

                    elif active_layout_type == "numeric":
                        # Folosim funcția simplă, pasând referința la detector pentru a seta last_result
                        current_input = _process_simple_numeric_key(pkey, current_input, keyboard_detector)

                    elif active_layout_type in ["piano", "piano_warped"]:
                        try:
                            Tone.stop()
                            if pkey in piano_notes:
                                Tone.sine(piano_notes[pkey], duration=0.4)
                                current_input = f"Play: {pkey}"
                        except Exception as e: print(f"Eroare sunet: {e}")

            # --- Desenare UI ---
            # Desenare tastatură (fără efect apăsare)
            display = keyboard_detector.draw_keyboard(display)

            # Desenare vârfuri degete și viteză (ca în original)
            for hand_idx, tip_pos_smoothed in active_finger_tips.items():
                cv2.circle(display, tip_pos_smoothed, 8, (0, 255, 255), -1) # Galben plin
                finger_id_debug = (hand_idx, FINGER_TIP_INDEX)
                speed_debug = 0.0
                if finger_id_debug in last_finger_positions and finger_id_debug in last_finger_times:
                    dt_debug = current_time - last_finger_times[finger_id_debug]
                    speed_debug = compute_speed(last_finger_positions[finger_id_debug], tip_pos_smoothed, dt_debug)
                cv2.putText(display, f"v:{speed_debug:.0f}", (tip_pos_smoothed[0]+10, tip_pos_smoothed[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1) # Text galben

            # Afișare highlight la apăsare (efectul original)
            if pressed_key_labels_this_frame:
                for key_obj in keyboard_detector.keys:
                    if key_obj['label'] in pressed_key_labels_this_frame:
                        x1, y1, x2, y2 = key_obj['coords']
                        overlay = display.copy()
                        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), -1)
                        alpha = 0.6 # Transparență originală
                        cv2.addWeighted(overlay, alpha, display, 1 - alpha, 0, display)

            # Afișare input
            display = keyboard_detector.display_input(display, current_input)

        # --- Afișare Status/Ajutor (original) ---
        h_disp, w_disp = display.shape[:2]
        calib_status = "CALIBRAT" if keyboard_detector.is_calibrated else "NECALIBRAT"
        status_color = (0, 255, 0) if keyboard_detector.is_calibrated else (0, 0, 255)
        cv2.putText(display, f"Layout: {keyboard_detector.layout_name} ({calib_status})", (10, h_disp - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)
        help_text = "'c':Calib Standard 'p':Poz Manuala 'a':Auto-Calib 'l':Layout 'r':Reset 's':Salvare 'q':Iesire"
        cv2.putText(display, help_text, (10, h_disp - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("Virtual Keyboard", display)

        # --- Procesare Taste Tastatură Fizică (original) ---
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        elif key == ord('c'):
            mode = "calibrate"; manual_position = None; print("MOD: Calibrare standard."); keyboard_detector.is_calibrated = False
        elif key == ord('p'):
            mode = "position"; manual_position = None; is_dragging = False; mouse_param['temp_rect']=None; print("MOD: Poziționare manuală."); keyboard_detector.is_calibrated = False
        elif key == 13: # Enter
            if mode == "position" and manual_position: mode = "calibrate"; print("Poziție manuală confirmată -> Calibrare...")
            elif mode == "position": mode = "normal"; print("Poziționare manuală anulată.")
        elif key == ord('a'):
            mode = "auto_calibrate"; manual_position = None; print("MOD: Auto-Calibrare (Warp)."); keyboard_detector.is_calibrated = False
        elif key == ord('l'):
            current_idx = available_layouts.index(keyboard_detector.layout_name)
            next_idx = (current_idx + 1) % len(available_layouts)
            new_layout_name = available_layouts[next_idx]
            print(f"Schimbare layout la: {new_layout_name}")
            # Reinițializare tastatură - folosim metoda set_layout a clasei
            keyboard_detector.set_layout(new_layout_name) # Acum resetează și starea internă (Ans/Mem)
            current_input = "" # Resetăm inputul vizual
            mode = "normal"
            # Resetăm dicționarele globale de tracking
            last_press_times.clear(); press_start_times.clear(); smoothed_positions.clear()
            last_finger_positions.clear(); last_finger_times.clear()
        elif key == ord('r'):
            current_input = ""; keyboard_detector.last_result = None; print("Input resetat.")
        elif key == ord('s'):
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(SAVE_PATH, f"keyboard_{timestamp}.png")
            cv2.imwrite(filename, frame) # Salvează frame-ul original
            print(f"Imagine salvată ca: {filename}")

    cap.release(); cv2.destroyAllWindows(); hands_detector.close()
    print("Resurse eliberate.")

if __name__ == '__main__':
    main()
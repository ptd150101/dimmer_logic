import cv2
import glob
import numpy as np
import os
import time

data_dir = r"C:\Users\doandv\Desktop\DIM\2810\20251028_tl"
save_dir = r"C:\Users\doandv\Desktop\DIM\2810\20251028_tl-crop"
img_paths = glob.glob(f'{data_dir}/*.png')

try:
    import cupy as cp
    import cupyx.scipy.ndimage as cndi

    ON_GPU = cp.cuda.runtime.getDeviceCount() > 0
    # pinned メモリを有効化（H↔D転送の帯域向上）
    pm = cp.cuda.PinnedMemoryPool();
    cp.cuda.set_pinned_memory_allocator(pm.malloc)
    SE5 = cp.ones((5, 5), dtype=cp.bool_)  # ループ外で一度だけ確保
except Exception:
    cp = None;
    cndi = None;
    ON_GPU = False
    SE5 = None


def _normalize_u8_gpu(gray_np: np.ndarray):
    """16bit 等を GPU 上で [0,255] に正規化→uint8"""
    g = cp.asarray(gray_np, dtype=cp.float32)
    mn = g.min();
    mx = g.max()
    # 画素がフラットな時のゼロ除算回避
    g = cp.where(mx > mn, (g - mn) * (255.0 / (mx - mn)), 0.0)
    return g.astype(cp.uint8)


def cut_object_precise_gpu(gray_np: np.ndarray, threshold_value=50, padding=20, sigma=1.0):
    """
    1) 8bit化 → 2) Gaussian(3x3相当) → 3) 二値化 → 4) Close×2, Open×1
    5) ラベル付け → 最大連結成分をマスク化 → 6) bbox + padding
    戻り値: (mask_np[uint8 0/255], [x1,y1,x2,y2])
    """
    # --- H→D: 入力を GPU に
    gray8 = _normalize_u8_gpu(gray_np) if gray_np.dtype != np.uint8 else cp.asarray(gray_np)

    # OpenCV の (3,3), sigmaX=0 はおおよそ sigma ≈ 1.0 なので合わせる
    f = cndi.gaussian_filter(gray8.astype(cp.float32), sigma=sigma)

    # 二値化 & 形態学
    binary = f > cp.float32(threshold_value)
    binary = cndi.binary_closing(binary, structure=SE5)
    binary = cndi.binary_closing(binary, structure=SE5)
    binary = cndi.binary_opening(binary, structure=SE5, iterations=1)

    # ラベル付け（0 は背景）
    labels, num = cndi.label(binary)
    if int(num) == 0:
        h, w = gray_np.shape[:2]
        return np.zeros((h, w), np.uint8), [0, 0, 0, 0]

    # 最大連結成分を選択
    cnt = cp.bincount(labels.ravel())
    cnt[0] = 0
    largest = int(cp.argmax(cnt).get())
    sel = (labels == largest)

    # bbox を GPU で算出
    ys, xs = cp.where(sel)
    y1 = int(cp.min(ys).get());
    y2 = int(cp.max(ys).get()) + 1
    x1 = int(cp.min(xs).get());
    x2 = int(cp.max(xs).get()) + 1

    # padding & クリップ
    H, W = gray_np.shape[:2]
    x1 = max(0, x1 - padding);
    y1 = max(0, y1 - padding)
    x2 = min(W, x2 + padding);
    y2 = min(H, y2 + padding)

    # --- D→H: 最終成果物のみ
    mask_np = (sel.astype(cp.uint8) * 255).get()
    return mask_np, [x1, y1, x2, y2]


def cut_object_precise(gray, threshold_value=50, padding=20):
    corrected_image_for_mask = cv2.GaussianBlur(gray, (3, 3), 0)
    mask = np.zeros(shape=gray.shape, dtype=np.uint8)
    if gray.dtype != np.uint8:
        gray = cv2.normalize(corrected_image_for_mask, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    else:
        gray = corrected_image_for_mask

    _, binary = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)

    kernel = np.ones((5, 5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        None, None

    largest_contour = max(contours, key=cv2.contourArea)
    mask = cv2.fillPoly(mask, [largest_contour], 255)
    x, y, w, h = cv2.boundingRect(largest_contour)

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(gray.shape[1], x + w + padding)
    y2 = min(gray.shape[0], y + h + padding)

    box = [x1, y1, x2, y2]
    return mask, box


# ----------------- main loop (GPU or CPU 自動分岐) -----------------
def cut_object_precise_auto(gray_np, threshold_value=50, padding=20):
    if ON_GPU:
        return cut_object_precise_gpu(gray_np, threshold_value, padding)
    else:
        # CPU フォールバック（上の安全版関数を呼ぶ）
        return cut_object_precise(gray_np, threshold_value, padding)


# ループ本体
for i, img_path in enumerate(img_paths):

    gray = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if gray is None:
        continue

    t0 = time.time()
    mask, box = cut_object_precise_auto(gray, threshold_value=50, padding=20)
    t1 = time.time()

    x1, y1, x2, y2 = box
    gray8 = gray if gray.dtype == np.uint8 else cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    cut_img = gray8[y1:y2, x1:x2]
    img_box = gray8.copy()
    cv2.rectangle(img_box, (x1, y1), (x2, y2), 255, 2)  # グレイなのでスカラー

    black_img = np.zeros_like(gray8)
    black_img[y1:y2, x1:x2] = cut_img

    result = cv2.hconcat([gray8, mask, img_box, black_img])

    save_path = img_path.replace(data_dir, save_dir)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, result)

    print(f"{i + 1}/{len(img_paths)} {os.path.basename(img_path)}: {(t1 - t0) * 1000:.2f} ms (ON_GPU={ON_GPU})")

    show = cv2.resize(result, (1280, 720))
    cv2.imshow('Sensor', show)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()

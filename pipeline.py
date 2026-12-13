import cv2, numpy as np
from skimage.feature import local_binary_pattern
SEED = 42

def estimasi_impuls(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    med = cv2.medianBlur(gray, 3)
    extreme = (gray <= 2) | (gray >= 253)
    isolated = np.abs(gray.astype(np.int16) - med.astype(np.int16)) > 80
    return float((extreme & isolated).mean())

def standardize_lab_pixels(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    flat = lab.reshape(-1, 3)
    mu = flat.mean(axis=0)
    sd = flat.std(axis=0)
    sd[sd < 0.001] = 1.0
    z = (lab - mu) / sd
    return z.astype(np.float32)

def centrality_scores(labels, center_fraction=0.5, border_fraction=0.12):
    h, w = labels.shape
    cy0, cy1 = (int((1 - center_fraction) / 2 * h), int((1 + center_fraction) / 2 * h))
    cx0, cx1 = (int((1 - center_fraction) / 2 * w), int((1 + center_fraction) / 2 * w))
    center = labels[cy0:cy1, cx0:cx1].ravel()
    b = max(1, int(min(h, w) * border_fraction))
    border = np.concatenate([labels[:b].ravel(), labels[-b:].ravel(), labels[:, :b].ravel(), labels[:, -b:].ravel()])
    scores = []
    for k in np.unique(labels):
        scores.append((k, (center == k).mean() - (border == k).mean()))
    return dict(scores)

def kmeans_lab_mask(bgr, k=2, random_seed=SEED):
    z = standardize_lab_pixels(bgr)
    flat = z.reshape(-1, 3)
    cv2.setRNGSeed(int(random_seed))
    _, labels, _ = cv2.kmeans(flat, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2), 5, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(bgr.shape[:2])
    scores = centrality_scores(labels)
    selected = max(scores, key=scores.get)
    mask = (labels == selected).astype(np.uint8) * 255
    return (mask, labels, selected)

def otsu_gray_mask(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, m = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.r_[m[0], m[-1], m[:, 0], m[:, -1]]
    if (border > 0).mean() > 0.5:
        m = 255 - m
    return m

def otsu_saturation_mask(bgr):
    sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1]
    sat = cv2.GaussianBlur(sat, (5, 5), 0)
    _, m = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.r_[m[0], m[-1], m[:, 0], m[:, -1]]
    if (border > 0).mean() > 0.5:
        m = 255 - m
    return m

def refine_mask(mask, kernel_size=5, min_rel=0.05):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((closed > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        return closed
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.where(areas >= min_rel * areas.max())[0] + 1
    refined = np.isin(labels, keep).astype(np.uint8) * 255
    return refined
NAMA_WARNA = ['w_S_mean', 'w_S_std', 'w_V_mean', 'w_V_std', 'w_Hcos', 'w_Hsin', 'w_L_mean', 'w_L_std', 'w_a_mean', 'w_a_std', 'w_b_mean', 'w_b_std']
NAMA_LBP = [f't_lbp_{i}' for i in range(10)]
ARAH_GLCM = ['0deg', '45deg', '90deg', '135deg']
NAMA_GLCM = [f't_glcm_{ang}_{metric}' for ang in ARAH_GLCM for metric in ['contrast', 'homogeneity']]
NAMA_TEKS = NAMA_LBP + NAMA_GLCM + ['t_edge_density']
NAMA_BENTUK = ['b_area_ratio', 'b_circularity', 'b_solidity', 'b_extent', 'b_aspect_ratio', 'b_component_count', 'b_hu1', 'b_hu2']
NAMA_CIRI = NAMA_WARNA + NAMA_TEKS + NAMA_BENTUK

def weighted_hue_features(h, s):
    theta = h.astype(np.float64) * (2 * np.pi / 180.0)
    weights = s.astype(np.float64)
    if weights.sum() <= 1e-08:
        return (0.0, 0.0)
    weights = weights / weights.sum()
    return (float(np.sum(weights * np.cos(theta))), float(np.sum(weights * np.sin(theta))))

def shape_features(mask):
    m = (mask > 0).astype(np.uint8)
    area_pixels = int(m.sum())
    if area_pixels < 5:
        return {k: np.nan for k in NAMA_BENTUK}
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    component_ids = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 3]
    contours, _ = cv2.findContours(m * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {k: np.nan for k in NAMA_BENTUK}
    ys, xs = np.where(m > 0)
    x0, x1 = (xs.min(), xs.max() + 1)
    y0, y1 = (ys.min(), ys.max() + 1)
    bbox_area = max((x1 - x0) * (y1 - y0), 1)
    aspect = (x1 - x0) / max(y1 - y0, 1)
    areas, perimeters, solidities, extents, circularities = ([], [], [], [], [])
    for c in contours:
        a = float(cv2.contourArea(c))
        p = float(cv2.arcLength(c, True))
        if a <= 0 or p <= 0:
            continue
        hull_area = float(cv2.contourArea(cv2.convexHull(c)))
        x, y, w, h = cv2.boundingRect(c)
        rect_area = max(w * h, 1)
        circ = min(1.0, max(0.0, 4 * np.pi * a / (p * p)))
        sol = min(1.0, a / max(hull_area, 1e-08))
        ext = min(1.0, a / rect_area)
        areas.append(a)
        perimeters.append(p)
        circularities.append(circ)
        solidities.append(sol)
        extents.append(ext)
    if not areas:
        circ_mean = solidity_mean = extent_mean = np.nan
    else:
        weights = np.asarray(areas) / np.sum(areas)
        circ_mean = float(np.sum(weights * np.asarray(circularities)))
        solidity_mean = float(np.sum(weights * np.asarray(solidities)))
        extent_mean = float(np.sum(weights * np.asarray(extents)))
    hu = cv2.HuMoments(cv2.moments(m, binaryImage=True)).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    return {'b_area_ratio': float(area_pixels / m.size), 'b_circularity': circ_mean, 'b_solidity': solidity_mean, 'b_extent': extent_mean, 'b_aspect_ratio': float(aspect), 'b_component_count': float(len(component_ids)), 'b_hu1': float(hu[0]), 'b_hu2': float(hu[1])}

def glcm_direction_features(gray, mask, levels=16):
    q = (gray.astype(np.uint8) // (256 // levels)).clip(0, levels - 1)
    m = mask > 0
    H, W = q.shape
    result = {}
    offsets = [(0, 1), (1, 1), (1, 0), (1, -1)]
    for (dy, dx), ang in zip(offsets, ARAH_GLCM):
        P = np.zeros((levels, levels), dtype=np.float64)
        y0 = slice(0, H - dy)
        y1 = slice(dy, H)
        if dx >= 0:
            x0 = slice(0, W - dx)
            x1 = slice(dx, W)
        else:
            x0 = slice(-dx, W)
            x1 = slice(0, W + dx)
        a, b = (q[y0, x0], q[y1, x1])
        valid = m[y0, x0] & m[y1, x1]
        if valid.any():
            np.add.at(P, (a[valid], b[valid]), 1)
        P = P + P.T
        if P.sum() > 0:
            P /= P.sum()
        ii, jj = np.meshgrid(np.arange(levels), np.arange(levels), indexing='ij')
        contrast = np.sum(P * (ii - jj) ** 2)
        homogeneity = np.sum(P / (1.0 + (ii - jj) ** 2))
        result[f't_glcm_{ang}_contrast'] = float(contrast)
        result[f't_glcm_{ang}_homogeneity'] = float(homogeneity)
    return result

def extract_features(original_bgr, preprocessed_bgr, mask, edge):
    m = mask > 0
    if m.sum() < 5:
        return {k: np.nan for k in NAMA_CIRI}
    hsv = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2LAB)
    H = hsv[..., 0][m]
    S = hsv[..., 1][m].astype(np.float64)
    V = hsv[..., 2][m].astype(np.float64)
    L = lab[..., 0][m].astype(np.float64)
    A = lab[..., 1][m].astype(np.float64)
    B = lab[..., 2][m].astype(np.float64)
    hcos, hsin = weighted_hue_features(H, S)
    f = {'w_S_mean': float(S.mean()), 'w_S_std': float(S.std()), 'w_V_mean': float(V.mean()), 'w_V_std': float(V.std()), 'w_Hcos': hcos, 'w_Hsin': hsin, 'w_L_mean': float(L.mean()), 'w_L_std': float(L.std()), 'w_a_mean': float(A.mean()), 'w_a_std': float(A.std()), 'w_b_mean': float(B.mean()), 'w_b_std': float(B.std())}
    gray = cv2.cvtColor(preprocessed_bgr, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
    eroded = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1) > 0
    if eroded.sum() < 5:
        eroded = m
    hist = np.bincount(lbp[eroded].astype(int), minlength=10)[:10].astype(float)
    hist = hist / max(hist.sum(), 1.0)
    for i, value in enumerate(hist):
        f[f't_lbp_{i}'] = float(value)
    f.update(glcm_direction_features(gray, mask, levels=16))
    f.update(shape_features(mask))
    f['t_edge_density'] = float((edge[m] > 0).mean()) if m.any() else np.nan
    return {k: f.get(k, np.nan) for k in NAMA_CIRI}

def letterbox_to_training_shape(bgr, target_hw):
    target_h, target_w = map(int, target_hw)
    h, w = bgr.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    border = np.concatenate([bgr[0], bgr[-1], bgr[:, 0], bgr[:, -1]], axis=0)
    pad_color = np.median(border, axis=0).astype(np.uint8)
    canvas = np.full((target_h, target_w, 3), pad_color, dtype=np.uint8)
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    valid = np.zeros((target_h, target_w), dtype=np.uint8)
    valid[y0:y0 + new_h, x0:x0 + new_w] = 255
    return (canvas, valid, (x0, y0, new_w, new_h))

def predict_new_image(bgr, package):
    cfg = package['preprocess']
    seg = package['segmentation']
    canvas, valid, rect = letterbox_to_training_shape(bgr, package['image_size'])
    out = canvas.copy()
    impuls = estimasi_impuls(out)
    if impuls > cfg['impulse_threshold']:
        out = cv2.medianBlur(out, cfg['median_kernel'])
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=cfg['clahe_clip'], tileGridSize=tuple(cfg['clahe_grid']))
    lab[..., 0] = clahe.apply(lab[..., 0])
    pre = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    method = seg['method']
    if method == 'kmeans_lab':
        raw, _, _ = kmeans_lab_mask(pre, random_seed=seg.get('random_seed', 42))
    elif method == 'otsu_gray':
        raw = otsu_gray_mask(pre)
    elif method == 'otsu_saturation':
        raw = otsu_saturation_mask(pre)
    else:
        raise ValueError(f'Metode segmentasi paket tidak dikenal: {method}')
    mask = refine_mask(raw, kernel_size=seg['kernel_size'])
    mask[valid == 0] = 0
    gray = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY)
    edge = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 150)
    x0, y0, new_w, new_h = rect
    region = np.s_[y0:y0 + new_h, x0:x0 + new_w]
    original_crop = canvas[region]
    pre_crop = pre[region]
    mask_crop = mask[region]
    edge_crop = edge[region]
    feat = extract_features(original_crop, pre_crop, mask_crop, edge_crop)
    x = np.array([[feat[c] for c in package['feature_names']]], dtype=float)
    if not np.any(np.isfinite(x)):
        raise ValueError('Objek tidak terdeteksi. Coba potongan foto yang lebih jelas.')
    model = package['model']
    return (model.predict(x)[0], float(model.decision_function(x)[0]), pre_crop, mask_crop, edge_crop, feat)
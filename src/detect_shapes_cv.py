from __future__ import annotations
import os, argparse, cv2, numpy as np

def detect_circles(gray: np.ndarray):
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=20,
                               param1=100, param2=30, minRadius=5, maxRadius=0)
    res = []
    if circles is not None:
        circles = np.uint16(np.around(circles[0, :]))
        for (x, y, r) in circles:
            res.append(((int(x- r), int(y- r), int(x+ r), int(y+ r)), 'circle', float(r)))
    return res

def detect_polygons(gray: np.ndarray):
    contours, _ = cv2.findContours(cv2.Canny(gray, 50, 150), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 80:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        x, y, w, h = cv2.boundingRect(approx)
        if len(approx) == 3:
            boxes.append(((x, y, x+w, y+h), 'triangle', float(w*h)))
        elif len(approx) == 4:
            boxes.append(((x, y, x+w, y+h), 'rectangle', float(w*h)))
    return boxes

def main(args):
    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f'Cannot read image: {args.image}')
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5,5), 0)

    results = []
    results += detect_circles(gray)
    results += detect_polygons(gray)

    # draw
    vis = img.copy()
    for (x1, y1, x2, y2), label, _ in results:
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(vis, label, (x1, max(0, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1, cv2.LINE_AA)

    out = args.out or os.path.join(os.path.dirname(os.path.dirname(__file__)), 'outputs', 'detected.png')
    cv2.imwrite(out, vis)
    print(f'Saved detection to: {out}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True)
    parser.add_argument('--out', type=str, default=None)
    args = parser.parse_args()
    main(args)

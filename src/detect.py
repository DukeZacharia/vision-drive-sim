"""Find cars, trucks and buses with YOLOX, run by OpenCV."""
import cv2
import numpy as np

MODEL = "models/yolox_s.onnx"
SIZE = 640
KINDS = {2: "car", 5: "bus", 7: "truck"}    # numbers of these classes in the COCO list


def grid():
    """YOLOX looks at the image in three grids, fine to coarse. Its answers are relative to these cells."""
    cells, strides = [], []
    for stride in (8, 16, 32):
        n = SIZE // stride
        x, y = np.meshgrid(np.arange(n), np.arange(n))
        cells.append(np.stack([x, y], 2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), stride))
    return np.concatenate(cells), np.concatenate(strides)


class Detector:
    def __init__(self, sure=0.3, overlap=0.5):
        self.net = cv2.dnn.readNet(MODEL)
        self.sure, self.overlap = sure, overlap
        self.cells, self.strides = grid()

    def find(self, img):
        """List of (kind, how sure, x, y, width, height) in pixels of img."""
        scale = SIZE / max(img.shape[:2])
        small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        square = np.full((SIZE, SIZE, 3), 114, np.uint8)    # grey below the image, as in its training
        square[:small.shape[0], :small.shape[1]] = small
        self.net.setInput(cv2.dnn.blobFromImage(square))
        out = self.net.forward()[0]
        kinds = list(KINDS)
        score = out[:, 4:5] * out[:, 5:][:, kinds]
        best = score.argmax(1)
        score = score.max(1)
        keep = score > self.sure
        middle = (out[keep, :2] + self.cells[keep]) * self.strides[keep]
        size = np.exp(out[keep, 2:4]) * self.strides[keep]
        boxes = np.hstack([middle - size / 2, size]) / scale
        # the same car is often found several times, keep the best one
        pick = cv2.dnn.NMSBoxes(boxes.tolist(), score[keep].tolist(), self.sure, self.overlap)
        return [(KINDS[kinds[best[keep][i]]], float(score[keep][i]), *boxes[i].tolist()) for i in np.array(pick).ravel()]


def distances(boxes, depth, up):
    """Metres to each box, None if stereo can't tell. depth and up (height above the road) have one value per pixel."""
    out, free = [None] * len(boxes), (up > 0.3) & (depth < 80)
    # a box that ends lower in the picture is closer, so it gets its pixels first
    for i in sorted(range(len(boxes)), key=lambda i: -(boxes[i][3] + boxes[i][5])):
        x, y, w, h = [max(0, int(n)) for n in boxes[i][2:]]
        part = np.s_[y:y + h, x:x + w]
        z = depth[part][free[part]]
        if len(z) >= 20:
            out[i] = float(np.percentile(z, 20))
        free[part] = False
    return out

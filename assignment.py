#!/usr/bin/env python3
# Image Segmentation & Mask R-CNN - 30 Q&A
# Theoretical: comments (#). Practical: active code.

# ======================== THEORETICAL (1-22) ========================

#1. What is image segmentation, and why is it important?
# Solution: Image segmentation partitions an image into meaningful regions (pixel groups). It is important for medical imaging, autonomous driving, scene understanding, and object boundary localization.

#2. Explain the difference between image classification, object detection, and image segmentation.
# Solution: Classification assigns one label per image. Detection draws bounding boxes around objects. Segmentation assigns a label to every pixel (semantic) or per instance (instance), providing fine-grained spatial information.

#3. What is Mask R-CNN, and how is it different from traditional object detection models?
# Solution: Mask R-CNN extends Faster R-CNN by adding a parallel mask prediction branch. It predicts both bounding boxes and pixel‑wise segmentation masks, enabling instance segmentation.

#4. What role does the "RoIAlign" layer play in Mask R-CNN?
# Solution: RoIAlign removes quantization (loss of precision) from RoIPool by using bilinear interpolation. It preserves exact spatial locations, allowing pixel‑accurate masks, critical for segmentation.

#5. What are semantic, instance, and panoptic segmentation?
# Solution: Semantic: each pixel gets a class (e.g., road, car). Instance: each object instance gets a separate mask (car1, car2). Panoptic: combines both (stuff classes + thing instances).

#6. Describe the role of bounding boxes and masks in image segmentation models.
# Solution: Bounding boxes provide coarse object localization; masks provide precise pixel‑level boundaries. In Mask R‑CNN, boxes help the mask branch focus on the correct region.

#7. What is the purpose of data annotation in image segmentation?
# Solution: Annotated masks (polygons or pixels) provide ground truth for training. They teach the model to separate objects from background and distinguish overlapping instances.

#8. How does Detectron2 simplify model training for object detection and segmentation tasks?
# Solution: Detectron2 provides modular components (backbones, RPN, heads), configurable via YAML, built‑in dataset loaders (COCO, Cityscapes), and tools for visualization, evaluation, and model zoo pretrained models.

#9. Why is transfer learning valuable in training segmentation models?
# Solution: Segmentation requires large annotated datasets. Transfer learning from COCO‑pretrained Mask R‑CNN reduces data needs, training time, and improves accuracy on small custom datasets.

#10. How does Mask R-CNN improve upon the Faster R-CNN model architecture?
# Solution: Mask R‑CNN adds a mask prediction branch (FCN) parallel to bounding box and classification branches, replaces RoIPool with RoIAlign, and introduces a loss term for masks.

#11. What is meant by "from bounding box to polygon masks" in image segmentation?
# Solution: Many segmentation tools start with bounding box annotations, then convert them to polygon masks (by pixel grouping or using models like Polygon‑RNN). This speeds up annotation.

#12. How does data augmentation benefit image segmentation model training?
# Solution: Augmentation (flips, rotations, scaling, color jitter) increases training diversity, improves generalization, reduces overfitting, and helps the model handle varying object poses and lighting.

#13. Describe the architecture of Mask R-CNN, focusing on the backbone, RPN, and segmentation mask head.
# Solution: Backbone (ResNet+FPN) extracts multi‑scale features. RPN proposes object regions. RoIAlign extracts fixed‑size features for each proposal. Then three heads: classification, box regression, and mask head (small FCN predicting binary masks per class).

#14. Explain the process of registering a custom dataset in Detectron2 for model training.
# Solution: Register dataset via `register_coco_instances()` or `register_dataset()`. Provide annotation file (COCO JSON) and image root. Then define `DatasetCatalog` and `MetadataCatalog` with class names.

#15. What challenges arise in scene understanding for image segmentation, and how can Mask R-CNN address them?
# Solution: Challenges: occlusion, small objects, overlapping instances. Mask R‑CNN uses RoIAlign for precise masks, multi‑scale FPN for small objects, and instance‑wise predictions to handle overlaps.

#16. How is the "IoU (Intersection over Union)" metric used in evaluating segmentation models?
# Solution: For segmentation, IoU = (predicted mask ∩ ground truth) / (predicted mask ∪ ground truth). Mean IoU (mIoU) averages over classes. IoU ≥0.5 typically counts as a true positive.

#17. Discuss the use of transfer learning in Mask R-CNN for improving segmentation on custom datasets.
# Solution: Start from COCO‑pretrained Mask R‑CNN. Freeze early backbone layers (training time). Replace the classification and mask heads for new classes. Fine‑tune with lower learning rate. Works well even with few hundred annotated images.

#18. What is the purpose of evaluation curves, such as precision-recall curves, in segmentation model assessment?
# Solution: Precision‑recall curves show trade‑offs at different confidence thresholds. The area under the curve (AP) summarizes quality. They help choose optimal threshold and compare models.

#19. How do Mask R-CNN models handle occlusions or overlapping objects in segmentation?
# Solution: Mask R‑CNN outputs per‑instance masks. Overlapping objects get separate masks. Non‑maximum suppression (NMS) on box scores reduces duplicates. RoIAlign keeps spatial detail for accurate boundaries.

#20. Explain the impact of batch size and learning rate on Mask R-CNN model training.
# Solution: Larger batch size → more stable gradients but more GPU memory. Must adjust learning rate (linear scaling rule). Too high LR diverges; too low slows convergence. Detectron2 uses distributed training with large total batch size and warmup.

#21. Describe the challenges of training segmentation models on custom datasets, particularly in the context of Detectron2.
# Solution: Challenges: limited annotated data, class imbalance, varying image sizes, object scale variation. Solutions in Detectron2: use pretrained weights, data augmentation, adjust anchor sizes, increase input resolution, and tune hyperparameters.

#22. How does Mask R-CNN's segmentation head output differ from a traditional object detector’s output?
# Solution: Traditional detector outputs bounding boxes + class scores. Mask R‑CNN additionally outputs a binary mask (28×28 or larger) for each detected instance, upsampled to image resolution, giving pixel‑wise segmentation.

# ======================== PRACTICAL (23-30) ========================

#23. Perform basic color-based segmentation to separate the blue color in an image.
import os
import cv2
import numpy as np
from PIL import Image

def load_image(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not find '{path}'. Make sure the file exists in the current folder.")
    img = cv2.imread(path)
    if img is not None:
        return img
    try:
        pil_img = Image.open(path).convert("RGB")
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception as e:
        raise RuntimeError(f"Could not load '{path}'. OpenCV could not read the file and PIL failed: {e}") from e

img = load_image("cat.avif")
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
lower_blue = np.array([100, 50, 50])
upper_blue = np.array([130, 255, 255])
mask = cv2.inRange(hsv, lower_blue, upper_blue)
blue_segmented = cv2.bitwise_and(img, img, mask=mask)
cv2.imwrite('blue_segmented.jpg', blue_segmented)

#24. Use edge detection with Canny to highlight object edges in an image loaded.
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 50, 150)
cv2.imwrite('edges_canny.jpg', edges)

#25. Load a pretrained Mask R-CNN model from PyTorch and use it for object detection and segmentation on an image.
import torch
import torchvision
from PIL import Image
import requests
model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)
model.eval()
url = "http://images.cocodataset.org/val2017/000000439715.jpg"
coco_img = Image.open(requests.get(url, stream=True).raw).convert("RGB")
transform = torchvision.transforms.Compose([torchvision.transforms.ToTensor()])
img_tensor = transform(coco_img).unsqueeze(0)
with torch.no_grad():
    pred = model(img_tensor)
# pred contains boxes, masks, labels, scores
print("Detected objects:", len(pred[0]['boxes']))

#26. Generate bounding boxes for each object detected by Mask R-CNN in an image.
boxes = pred[0]['boxes'].cpu().numpy()
scores = pred[0]['scores'].cpu().numpy()
labels = pred[0]['labels'].cpu().numpy()
for i, (box, score) in enumerate(zip(boxes, scores)):
    if score > 0.5:
        print(f"Box {i}: {box}")

#27. Convert an image to grayscale and apply Otsu's thresholding method for segmentation.
gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, otsu_thresh = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
cv2.imwrite('otsu_threshold.jpg', otsu_thresh)

#28. Perform contour detection in an image to detect distinct objects or shapes.
contours, _ = cv2.findContours(otsu_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contour_img = img.copy()
cv2.drawContours(contour_img, contours, -1, (0,255,0), 2)
cv2.imwrite('contours.jpg', contour_img)

#29. Apply Mask R-CNN to detect objects and their segmentation masks in a custom image and display them.
import matplotlib.pyplot as plt
try:
    img_custom = load_image('cat.avif')
except FileNotFoundError as e:
    print(e)
    print("Skipping the custom image Mask R-CNN demo because 'custom.jpg' is not available.")
else:
    img_rgb = cv2.cvtColor(img_custom, cv2.COLOR_BGR2RGB)
    transform_custom = torchvision.transforms.Compose([torchvision.transforms.ToTensor()])
    input_tensor = transform_custom(Image.fromarray(img_rgb)).unsqueeze(0)
    with torch.no_grad():
        pred_custom = model(input_tensor)
    masks = pred_custom[0]['masks'].cpu().numpy()
    # Overlay masks
    for mask in masks:
        if mask[0].max() > 0.5:
            mask_bin = mask[0] > 0.5
            img_rgb[mask_bin] = (0, 255, 0)  # green overlay
    plt.imshow(img_rgb)
    plt.axis('off')
    plt.savefig('maskrcnn_result.jpg')
    plt.show()

#30. Apply k-means clustering for segmenting regions in an image.
from sklearn.cluster import KMeans
pixels = img.reshape(-1, 3)
kmeans = KMeans(n_clusters=3, random_state=0, n_init=10)
labels = kmeans.fit_predict(pixels)
segmented = labels.reshape(img.shape[:2])
# Map clusters to colors
segmented_img = np.zeros_like(img)
for cluster_id in range(3):
    segmented_img[labels.reshape(img.shape[:2]) == cluster_id] = kmeans.cluster_centers_[cluster_id].astype(np.uint8)
cv2.imwrite('kmeans_segmentation.jpg', segmented_img)
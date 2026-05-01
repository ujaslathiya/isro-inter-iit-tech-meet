"""
Segment Anything Model Service
Conda Environment: sam_env
Port: 8003
"""

#TODO, ask about 100x100 defaulting. also changed it to 100x100 0 angle
#TODO, ask about OBB list, setting it to 5 variable currently. Angle problem with bbox
#TODO, ask about segment by bbox, i need prompt, so i am taking it. 
#      confirm if it is given even for VRS classes

#TODO: HUGE TODO, confidence based sorting
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict
import numpy as np


# SAM Imports
import time
import torch
from PIL import Image
from transformers import Sam3Processor, Sam3Model
import os
import matplotlib.pyplot as plt
from skimage import measure


# Mensuration imports
import cv2
from skimage.morphology import skeletonize
import networkx as nx
from skimage.morphology import erosion, square
import math

LOCAL_MODEL_DIR = "../../suchit/models/sam3"
NORMALISED = False

device = "cuda" if torch.cuda.is_available() else "cpu"

def OBB5toOBB8(x, y, w, h, r):
    
    cos_r = np.cos(r)
    sin_r = np.sin(r)
    
    w_2 = w / 2
    h_2 = h / 2
    
    rel_coords = np.array([
        [-w_2, -h_2],
        [ w_2, -h_2],
        [ w_2,  h_2],
        [-w_2,  h_2],
    ])
    
    R = np.array([
        [cos_r, -sin_r],
        [sin_r,  cos_r]
    ])
    rotated_coords = np.dot(rel_coords, R.T)
    
    x1, y1 = x + rotated_coords[0, 0], y + rotated_coords[0, 1]
    x2, y2 = x + rotated_coords[1, 0], y + rotated_coords[1, 1]
    x3, y3 = x + rotated_coords[2, 0], y + rotated_coords[2, 1]
    x4, y4 = x + rotated_coords[3, 0], y + rotated_coords[3, 1]

    return (int(round(x1)), int(round(y1)), 
            int(round(x2)), int(round(y2)), 
            int(round(x3)), int(round(y3)), 
            int(round(x4)), int(round(y4)))

def OBB8toOBB5(x1, y1, x2, y2, x3, y3, x4, y4):
    x = (x1 + x2 + x3 + x4) / 4.0
    y = (y1 + y2 + y3 + y4) / 4.0

    dist_sq_12 = (x2 - x1)**2 + (y2 - y1)**2
    dist_sq_23 = (x3 - x2)**2 + (y3 - y2)**2
    
    w = np.sqrt(dist_sq_12)
    h = np.sqrt(dist_sq_23)
    
    r = np.arctan2(y2 - y1, x2 - x1)
    
    return int(round(x)), int(round(y)), w, h, r

def to_serializable(obj):
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_serializable(v) for v in obj]
    return obj

def smallest_obb(mask: np.ndarray):
    """
    Compute smallest-area oriented bounding box (OBB) around a mask.
    """
    mask = mask.astype(np.uint8)

    # Get coordinates of non-zero pixels
    ys, xs = np.nonzero(mask)

    if len(xs) == 0:
        return None  # empty mask

    points = np.column_stack([xs, ys]).astype(np.float32)

    # Compute rotated bounding box
    rect = cv2.minAreaRect(points)  # ((cx,cy), (w,h), angle)
    (cx, cy), (w, h), angle = rect

    # Extract corners
    box = cv2.boxPoints(rect)  # shape (4,2)
    box = np.int0(box)

    return OBB5toOBB8(int(cx), int(cy), int(w), int(h), float(angle))

def mask_centroid(mask: np.ndarray):
    """
    Compute centroid (cx, cy) of a binary mask.
    """
    mask = mask.astype(bool)
    ys, xs = np.nonzero(mask)

    if len(xs) == 0:
        return None  # empty mask

    cx = xs.mean()
    cy = ys.mean()

    return float(cx), float(cy)

def mask_perimeter(mask):
    """
    Computes the perimeter (boundary length) of a binary mask. Uses 8-connected erosion.
    """
    mask = (mask > 0).astype(np.uint8)
    eroded = erosion(mask, square(3))
    boundary = mask & (eroded != mask)
    return boundary.sum()

def skeleton_from_mask(mask):
    return skeletonize(mask).astype(np.uint8)

def skeleton_to_graph(skel):
    coords = np.column_stack(np.nonzero(skel))
    graph = nx.Graph()

    pixel_to_id = {tuple(p): i for i, p in enumerate(coords)}

    # ensure nodes exist
    for pid in pixel_to_id.values():
        graph.add_node(pid)

    # assign coordinate attribute
    for p in coords:
        pid = pixel_to_id[tuple(p)]
        graph.nodes[pid]["o"] = p.astype(float)

    # connect neighbors
    for p in coords:
        pid = pixel_to_id[tuple(p)]
        diffs = coords - p
        neighbors = coords[np.max(np.abs(diffs), axis=1) <= 1]

        for nb in neighbors:
            nid = pixel_to_id[tuple(nb)]
            if nid != pid:
                graph.add_edge(pid, nid)

    return graph

def get_edge_length(graph, s, e):
    p1, p2 = graph.nodes[s]['o'], graph.nodes[e]['o']
    return np.linalg.norm(p1 - p2)

def longest_geodesic_path_randomized(graph, tries=5):
    nodes = list(graph.nodes())

    weight_cache = {}
    for u, v in graph.edges():
        w = get_edge_length(graph, u, v)
        weight_cache[(u, v)] = w
        weight_cache[(v, u)] = w

    def weight_fn(u, v, data=None):
        return weight_cache[(u, v)]

    best_len = -1
    best_path = None

    for _ in range(tries):
        start = nodes[np.random.randint(0, len(nodes))]

        # Dijkstra from random point
        distA, pathA = nx.single_source_dijkstra(graph, start, weight=weight_fn)
        A = max(distA, key=lambda x: distA[x])

        # Run again from farthest
        distB, pathB = nx.single_source_dijkstra(graph, A, weight=weight_fn)
        B = max(distB, key=lambda x: distB[x])

        if distB[B] > best_len:
            best_len = distB[B]
            best_path = pathB[B]

    return best_len, best_path

def extend_to_boundary(mask, point, prev_points, max_steps=2000):
    directions = [point - prev_point for prev_point in prev_points]
    for ind in range(len(directions)):
        dir = directions[ind]
        mag = np.linalg.norm(dir)
        if mag == 0:
            directions[ind] = np.array((0,0))
        else:
            directions[ind] /= mag
    
    direction = directions[0]
    
    for ind in range(1, len(directions)):
        dir = directions[ind]
        direction[0] += dir[0]
        direction[1] += dir[1]

    direction[0] = direction[0]/len(directions)
    direction[1] = direction[1]/len(directions)

    norm = np.linalg.norm(direction)
    if norm == 0: 
        return point, 0.0
    direction[0] = direction[0] / norm
    direction[1] = direction[1] / norm
    

    cur = point.astype(float)
    length = 0.0

    for _ in range(max_steps):
        cur = cur + direction
        r, c = int(round(cur[0])), int(round(cur[1]))
        
        # Check bounds or exit mask
        if (r < 0 or r >= mask.shape[0] or c < 0 or c >= mask.shape[1] 
            or mask[r, c] == 0):
            # boundary reached: step back one
            cur_end = cur - direction
            return cur_end, length

        length += 1.0  # each step is 1 pixel (can use subpixel if needed)

    return cur, length  # fallback if no boundary found

def get_length(mask):
    skel = skeleton_from_mask(mask)
    graph = skeleton_to_graph(skel)
    base_len, path = longest_geodesic_path_randomized(graph)

    coords = np.array([graph.nodes[n]['o'] for n in path])

    n_seg = len(coords)//4

    # Extend first end
    p0, prev = coords[0], coords[1:n_seg]
    ext_start_pt, ext_start_len = extend_to_boundary(mask, p0, prev)

    # Extend last end
    p_end, p_prev = coords[-1], coords[-2:-n_seg-2:-1]
    ext_end_pt, ext_end_len = extend_to_boundary(mask, p_end, p_prev)

    total_length = base_len + ext_start_len + ext_end_len
    return total_length, ext_start_pt, ext_end_pt

def crop_obb(image: Image.Image, x, y, w, h, theta):
    """
    Crop an oriented bounding box from an image.

    Inputs:
        image: PIL Image
        x, y: center of the OBB
        w, h: width/height of the box
        theta: angle in degrees (YOLO OBB format)
    Returns:
        cropped PIL Image
    """
    # Convert to radians
    angle = -theta  # PIL rotates counter-clockwise; YOLO angle is clockwise usually

    # Step 1 — rotate entire image about its center
    rotated = image.rotate(angle, expand=True)

    # Step 2 — transform original bbox center to coordinates in rotated image
    W, H = image.size
    rotW, rotH = rotated.size

    # original center relative to image center
    dx = x - W / 2
    dy = y - H / 2

    # rotate the center offset
    theta_rad = math.radians(angle)
    new_dx = dx * math.cos(theta_rad) - dy * math.sin(theta_rad)
    new_dy = dx * math.sin(theta_rad) + dy * math.cos(theta_rad)

    # final center in rotated image
    new_cx = rotW / 2 + new_dx
    new_cy = rotH / 2 + new_dy

    # Step 3 — crop axis-aligned box in rotated coords
    x1 = int(new_cx - w / 2)
    y1 = int(new_cy - h / 2)
    x2 = int(new_cx + w / 2)
    y2 = int(new_cy + h / 2)

    crop = rotated.crop((x1, y1, x2, y2))
    return crop



app = FastAPI(title="SAM Service")

# from segment_anything import sam_model_registry, SamPredictor
# sam = sam_model_registry["vit_h"](checkpoint="sam_vit_h.pth")
# predictor = SamPredictor(sam)

class MockSAM3:
    
    def __init__(self):

        self.model = Sam3Model.from_pretrained(
            LOCAL_MODEL_DIR,
            local_files_only=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        ).to(device)

        self.processor = Sam3Processor.from_pretrained(
            LOCAL_MODEL_DIR,
            local_files_only=True
            )

    
    def segment(self, image: Image.Image, text: str, threshold: float, mask_threshold: float, boxes_coords=None, boxes_labels=None):
        """
        Perform promptable concept segmentation using SAM3.
        Returns format compatible with gr.AnnotatedImage: (image, [(mask, label), ...])
        """
        if image is None:
            return None
        
        if not text.strip():
            return (image, [])
        
        try:
            image_start = time.time()
            if boxes_coords is not None and boxes_labels is not None:
                inputs = self.processor(images=image, 
                                        text=text.strip(), 
                                        input_boxes=[boxes_coords],
                                        input_boxes_labels=[boxes_labels],
                                        return_tensors="pt").to(device)
                print("Segmentint with box")
            else:    
                inputs = self.processor(images=image, text=text.strip(), return_tensors="pt").to(device)
            
            for key in inputs:
                if inputs[key].dtype == torch.float32:
                    inputs[key] = inputs[key].to(self.model.dtype)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            results = self.processor.post_process_instance_segmentation(
                outputs,
                threshold=threshold,
                mask_threshold=mask_threshold,
                target_sizes=inputs.get("original_sizes").tolist()
            )[0]
            
            #annotation_time = time.time()
            n_masks = len(results['masks'])
            if n_masks == 0:
                return (image, [])
            
            # Format for AnnotatedImage: list of (mask, label) tuples
            # mask should be numpy array with values 0-1 (float) matching image dimensions
            annotations = []
            for i, (mask, score) in enumerate(zip(results['masks'], results['scores'])):
                # Convert binary mask to float numpy array (0-1 range)
                mask_np = mask.cpu().numpy().astype(np.float32)
                label = float(score)
                annotations.append((mask_np, label))
            
            scores_text = ", ".join([f"{s:.2f}" for s in results['scores'].cpu().numpy()[:5]])
            
            return image, annotations
            
        except Exception as e:
            return (image, [])

        
    def segment_by_prompt(self, image_path, text_prompt):
        """
        Segment objects based on text prompt
        Returns list of masks with properties
        """
        # Mock implementation - replace with actual SAM3
        # Load the image
        image = Image.open(image_path).convert("RGB")
        img_w, img_h = image.size if NORMALISED else (1,1)

        # Run segmentation
        _, annotations = self.segment(
            image=image,
            text=text_prompt,
            threshold=0.3,
            mask_threshold=0.5
        )
        annotations.sort(key=lambda x: x[1], reverse=True)

        num_segments = len(annotations)

        masks = []
        for i in range(num_segments):

            iter_mask = annotations[i][0]
            area = np.sum(iter_mask)
            perimeter = mask_perimeter(iter_mask)
            length = get_length(iter_mask)[0]
            obb = smallest_obb(iter_mask)
            obb = list(obb)
            for j in range(8):
                obb[j] = int(obb[j] * (img_w if j%2 == 0 else img_h))
            
            print(f"mask {i}: area: {area}, length: {length}, perimeter: {perimeter}")
            masks.append({
                'mask_id': f'prompt_{image_path}_{text_prompt}_{i}',
                'area_pixels': int(area),
                'bbox': obb,
                'centroid': mask_centroid(iter_mask),
                'confidence': float(annotations[i][1]),
                'perimeter_pixels': int(perimeter),
                'length_pixels': int(length)
            })
        
        print("Segment by prompt was succesful on classes' end")
        return masks
    
    def segment_by_bbox(self, image_path: str, text_prompt: str, bbox, to_plot=False):
        """Segment specific object by bounding box (with fallback global mask search if no bbox match)."""

        # Load the image
        full_image = Image.open(image_path).convert("RGB")
        x1, y1, x2, y2, x3, y3, x4, y4 = bbox

        img_w, img_h = (full_image.size[0], full_image[1]) if NORMALISED else (1,1)

        # Convert normalized OBB coords to pixel space
        x1, x2, x3, x4 = np.array((x1, x2, x3, x4)) * img_w
        y1, y2, y3, y4 = np.array((y1, y2, y3, y4)) * img_h
        # Get canonical OBB5 form and crop
        x, y, w, h, r = OBB8toOBB5(x1, y1, x2, y2, x3, y3, x4, y4)
        image_crop = crop_obb(full_image, x, y, w, h, r)

        # Run segmentation inside bounding box
        _, annotations = self.segment(
            image=image_crop,
            text=text_prompt,
            threshold=0.3,
            mask_threshold=0.5
        )

        # ---------- CASE 1: BBOX segmentation works ----------
        if len(annotations) > 0:
            print("BBOX annotations found!")
            confidences = [annot[1] for annot in annotations]
            best_ind = np.argmax(confidences)
            best_mask = annotations[best_ind][0]

            print(f"for prompt {text_prompt}, Out of {len(annotations)} Best mask index is {best_ind}\narea: {np.sum(best_mask)}, perimeter:{mask_perimeter(best_mask)}, length: {get_length(best_mask)[0]}")
            best_mask_img = Image.fromarray((best_mask * 255).astype('uint8'))
            best_mask_img.save(f"sam_mask_{image_path.replace("/", "_").replace("\\", "_")}_{text_prompt.replace(" ", "_")}.png")
            #if to_plot:
            #    return {
            #        'mask_id': f'mask_bbox',
            #        'area_pixels': np.sum(best_mask),
            #        'perimeter_pixels': mask_perimeter(best_mask),
            #        'length_pixels': get_length(best_mask)[0],
            #        'bbox': bbox
            #    }, image_crop, annotations

            return {
                'mask_id': f'bbox_{image_path}_{text_prompt}_{str(bbox)}',
                'area_pixels': np.sum(best_mask),
                'perimeter_pixels': mask_perimeter(best_mask),
                'length_pixels': get_length(best_mask)[0],
                'bbox': bbox
            }

        # ---------- CASE 2: FALLBACK — Run segmentation on full image ----------
        print("No mask found inside crop — attempting full-image mask filtering...")

        _, full_annotations = self.segment(
            image=full_image,
            text=text_prompt,
            threshold=0.3,
            mask_threshold=0.5
        )

        if len(full_annotations) == 0:
            print("No global masks detected — defaulting to geometric measurement.")
            return {
                'mask_id': f'bboxGeo_{image_path}_{text_prompt}_{str(bbox)}',
                'area_pixels': w * h,
                'perimeter_pixels': 2 * (w + h),
                'length_pixels': np.sqrt(w * w + h * h),
                'bbox': bbox
            }

        # Convert bbox region to a binary mask in full image dimensions
        bbox_mask = np.zeros(full_image.size[::-1], dtype=np.uint8)  # (H,W)
        pts = np.array([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], np.int32)
        cv2.fillPoly(bbox_mask, [pts], 1)

        # Evaluate global masks against bbox
        scored_masks = []
        for mask, conf in full_annotations:
            mask_before = np.sum(mask)

            # apply AND
            refined_mask = mask * bbox_mask
            mask_after = np.sum(refined_mask)

            if mask_after == 0:
                continue  # skip empty intersections

            # scoring metric: conf * (Δarea)/original_area
            score = conf * ((mask_before - mask_after) / mask_before)
            scored_masks.append((refined_mask, score))

        # ---------- CASE 3: If all refined masks empty → geometric fallback ----------
        if len(scored_masks) == 0:
            print("All masks empty after bbox filtering — using geometric fallback.")

            return {
                'mask_id': f'bboxGeo_{image_path}_{text_prompt}_{str(bbox)}',
                'area_pixels': w * h,
                'perimeter_pixels': 2 * (w + h),
                'length_pixels': np.sqrt(w * w + h * h),
                'bbox': bbox
            }

        # Choose highest-scoring refined mask
        scored_masks.sort(key=lambda x: x[1], reverse=True)
        selected_mask = scored_masks[0][0]
        print("Found a best mask from big image")
        print(f"for prompt {text_prompt}, Out of {len(full_annotations)} Best has \narea: {np.sum(selected_mask)}, perimeter:{mask_perimeter(selected_mask)}, length: {get_length(selected_mask)[0]}")
        selected_mask_img = Image.fromarray((selected_mask * 255).astype('uint8'))
        selected_mask_img.save(f"sam_mask_filter_{image_path.replace("/", "_").replace("\\", "_")}_{text_prompt.replace(" ", "_")}.png")
            


        return {
            'mask_id': f'bbox_{image_path}_{text_prompt}_{str(bbox)}',
            'area_pixels': np.sum(selected_mask),
            'perimeter_pixels': mask_perimeter(selected_mask),
            'length_pixels': get_length(selected_mask)[0],
            'bbox': bbox
        }

    def segment_by_bbox_exp(self, image_path:str, text_prompt:str, bbox, to_plot=False):
        """Segment specific object by bounding box Experimental"""
    
        # Load the image
        full_image = Image.open(image_path).convert("RGB")
        img_w = full_image.size[0] if NORMALISED else 1
        img_h = full_image.size[1] if NORMALISED else 1
        x1,y1,x2,y2,x3,y3,x4,y4 = bbox
        proc_box = np.array(
                    (min(x1, x2, x3, x4)*img_w, 
                    min(y1, y2, y3, y4) *img_h, 
                    max(x1, x2, x3, x4) *img_w, 
                    max(y1, y2, y3, y4) *img_h)
                    )
        print("processed box is ", proc_box)

        # Run segmentation
        base_img, annotations = self.segment(
            image=full_image,
            text=text_prompt,
            threshold=0.3,
            mask_threshold=0.5,
            boxes_coords=[proc_box],
            boxes_labels=[1]
        )

        num_segments = len(annotations)

        if num_segments:
            confidences = [annot[1] for annot in annotations]
            best_ind = np.argmax(confidences)
            best_mask = annotations[best_ind][0]
            area = np.sum(best_mask)
            perimeter = mask_perimeter(best_mask)
            length = get_length(best_mask)[0]
        else:
            print("Warning, no mask found, defaulting to geometric implications from bbox")    
            _,_,w,h,_ = OBB8toOBB5(x1,y1,x2,y2,x3,y3,x4,y4)
            area = w * h
            perimeter = 2 * (w + h)
            length = np.sqrt(w*w + h*h)

        #if to_plot:
        #    return {
        #        'mask_id': f'mask_bbox',
        #        'area_pixels': area,
        #        'perimeter_pixels': perimeter,
        #        'length_pixels': length,
        #        'bbox': bbox
        #    }, base_img, annotations

        return {
            'mask_id': f'bbox_{image_path}_{text_prompt}_{str(bbox)}',
            'area_pixels': area,
            'perimeter_pixels': perimeter,
            'length_pixels': length,
            'bbox': bbox
        }

    def count_segments(self, image_path, text_prompt):
        """Count disjoint segments"""
        image = Image.open(image_path).convert("RGB")

        # Run segmentation
        _, annotations = self.segment(
            image=image,
            text=text_prompt,
            threshold=0.3,
            mask_threshold=0.5
        )

        num_segments = len(annotations)

        return num_segments

print("Loading SAM Model...")
sam_model = MockSAM3()
print("SAM Model Loaded.")

# Store session data
sessions = {}

class CountRequest(BaseModel):
    session_id: str
    image_path: str
    prompt: str

class MensurationRequest(BaseModel):
    session_id: str
    image_path: str
    object_prompt: str  # Text description: "tree", "car", "building"
    known_bboxes: List[Dict] = []  # Optional: VRS-Bench objects from storage
    spatial_resolution: float = 1.0
    is_vrs_object: bool = False  # Whether object is from VRS-Bench
    selected_mask_id: Optional[str] = None  # VLM-selected mask for non-VRS
    selection_metric: Optional[str] = None
    selection_order: Optional[str] = None

class SegmentByPromptRequest(BaseModel):
    session_id: str
    image_path: str
    prompt: str  # e.g., "tree in top-left", "largest car"

@app.post("/count")
async def count_segments(req: CountRequest):
    """Count distinct segments based on text prompt"""
    try:
        print("For count, SAM received", req)
        count = sam_model.count_segments(req.image_path, req.prompt)
        
        # Cache result
        if req.session_id not in sessions:
            sessions[req.session_id] = {}
        sessions[req.session_id]["last_count"] = {
            "prompt": req.prompt,
            "count": count
        }
        
        return {
            "session_id": req.session_id,
            "count": count,
            "prompt": req.prompt
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/segment_by_prompt")
async def segment_by_prompt(req: SegmentByPromptRequest):
    """
    Segment objects using text prompt
    Returns ALL candidate masks for VLM reasoning
    """
    print("for seg by prompt, SAM receieved", req)
    try:
        masks = sam_model.segment_by_prompt(req.image_path, req.prompt)

        # Cache segmentation results for VLM to reference
        if req.session_id not in sessions:
            sessions[req.session_id] = {}
        sessions[req.session_id]["candidate_masks"] = {
            "prompt": req.prompt,
            "masks": masks,
            "image_path": req.image_path
        }
        
        return {
            "session_id": req.session_id,
            "prompt": req.prompt,
            "masks": masks,
            "count": len(masks)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/mensuration")
async def measure_objects(req: MensurationRequest):
    """
    Calculate measurements for objects
    - VRS-Bench objects: Use known_bboxes, update lattice
    - Non-VRS objects: Use selected_mask_id from VLM reasoning
    """
    print("For mensuration, Sam received",req)
    try:
        measurements = []
        update_lattice = req.is_vrs_object
        print("measurements initialised")
        
        if req.known_bboxes and req.is_vrs_object:
            # VRS-Bench objects with known bboxes
            print("known bboxes and vrs objects subpart started")
            for bbox_obj in req.known_bboxes:
                mask_data = sam_model.segment_by_bbox(
                    req.image_path, 
                    req.object_prompt,
                    list(np.array(bbox_obj.get('box', [0, 0, 0, 100, 100, 100, 100, 0])).flatten())
                )
                
                # Calculate real-world measurements
                area_real = mask_data['area_pixels'] * (req.spatial_resolution ** 2)
                perimeter_real = mask_data['perimeter_pixels'] * req.spatial_resolution
                length_real = mask_data['length_pixels'] * req.spatial_resolution

                print(f"for {bbox_obj.get('id')} of {bbox_obj.get('class','unknown')}, area: {area_real}, peri: {perimeter_real}, len: {length_real}, area_px={mask_data['area_pixels']}")
                measurements.append({
                    "id": bbox_obj.get('id'),
                    "class": bbox_obj.get('class', 'unknown'),
                    "area": float(area_real),
                    "perimeter": float(perimeter_real),
                    "length": float(length_real),
                    "area_pixels":int(mask_data['area_pixels']),
                    "is_vrs_object": True
                })
        
        else:
            # Non-VRS objects: Use VLM-selected mask
            print("Non vrs started")
            if req.selected_mask_id and req.session_id in sessions:
                print("selected id and session added")
                # Get cached masks from previous segment_by_prompt call
                cached = sessions[req.session_id].get("candidate_masks", {})
                masks = cached.get("masks", [])
                
                # Find the selected mask
                selected_mask = None
                for mask in masks:
                    if mask['mask_id'] == req.selected_mask_id:
                        selected_mask = mask
                        break
                
                if selected_mask:
                    area_real = selected_mask['area_pixels'] * (req.spatial_resolution ** 2)
                    perimeter_real = selected_mask.get('perimeter_pixels', 0) * req.spatial_resolution
                    length_real = selected_mask.get('length_pixels', 0) * req.spatial_resolution
                    
                    measurements.append({
                        "id": req.selected_mask_id,
                        "class": req.object_prompt,
                        "area": float(area_real),
                        "perimeter": float(perimeter_real),
                        "length": float(length_real),
                        "area_pixels": int(selected_mask['area_pixels']),
                        "bbox": selected_mask['bbox'],
                        "is_vrs_object": False
                    })
                else:
                    raise HTTPException(status_code=404, detail=f"Mask {req.selected_mask_id} not found")
            else:
                # Fallback: segment and use first mask
                print("Getting to fallback")
                masks = sam_model.segment_by_prompt(req.image_path, req.object_prompt)
                print("Segment by prompt done in mensuration")
                
                if masks:
                    print("Masks found, selecting mask for mensuration")
                    metric_key_map = {
                        "area": "area_pixels",
                        "perimeter": "perimeter_pixels",
                        "length": "length_pixels",
                    }
                    selection_metric = (req.selection_metric or "").lower()
                    selection_order = (req.selection_order or "max").lower()
                    metric_key = metric_key_map.get(selection_metric)

                    chosen_mask = None
                    if metric_key:
                        valid_masks = [m for m in masks if m.get(metric_key) is not None]
                        if valid_masks:
                            reverse = selection_order != "min"
                            chosen_mask = sorted(
                                valid_masks,
                                key=lambda m: m.get(metric_key, 0),
                                reverse=reverse
                            )[0]
                    if chosen_mask is None:
                        chosen_mask = max(masks, key=lambda m: m.get('confidence', 0.0))

                    mask = chosen_mask
                    area_real = mask['area_pixels'] * (req.spatial_resolution ** 2)
                    perimeter_real = mask.get('perimeter_pixels', 0) * req.spatial_resolution
                    length_real = mask.get('length_pixels', 0) * req.spatial_resolution
                    
                    print("Using mask id for measurements here")
                    measurements.append({
                        "id": mask['mask_id'],
                        "class": req.object_prompt,
                        "area": area_real,
                        "perimeter": perimeter_real,
                        "length": length_real,
                        "area_pixels": mask['area_pixels'],
                        "bbox": mask['bbox'],
                        "is_vrs_object": False
                    })
        
        print("starting caches")
        # Cache measurements
        if req.session_id not in sessions:
            sessions[req.session_id] = {}
        sessions[req.session_id]["measurements"] = measurements
        
        print("returning final")

        return {
            "session_id": req.session_id,
            "measurements": measurements,
            "update_lattice": update_lattice,  # Only update if VRS-Bench
            "object_type": "vrs_bench" if req.is_vrs_object else "non_vrs"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/session/{session_id}")
async def get_session(session_id: str):
    """Get cached session data"""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    return sessions[session_id]

@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    """Clear session data"""
    if session_id in sessions:
        del sessions[session_id]
    return {"status": "cleared"}

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "sam", "sessions": len(sessions)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8036)

@app.get("/session/{session_id}")
async def get_session(session_id: str):
    """Get cached session data"""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    return sessions[session_id]

@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    """Clear session data"""
    if session_id in sessions:
        del sessions[session_id]
    return {"status": "cleared"}

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "sam", "sessions": len(sessions)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8036)

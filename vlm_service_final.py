"""
Vision-Language Model Service (Qwen2-VL)

Python venv Environment: qwen_env
Port: 8002 (Note: uvicorn will run on 8035 as requested)
"""

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image
from qwen_vl_utils import process_vision_info
import os
import json
import re
import math
import traceback

app = FastAPI(title="VLM Service")

print("Loading Qwen2-VL Model...")
processor = AutoProcessor.from_pretrained("../../piyush/qwen2-vl-satellite-final-merged")

vlm_model = Qwen2VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2-VL-7B-Instruct",
    torch_dtype=torch.float16,
    device_map="auto"
)

captioning_adapter = None
adapter_path = "../../piyush/qwen2-vl-satellite-ft_v1/checkpoint-2534"
print(f"Checking for captioning adapter at {adapter_path}...")
if os.path.exists(adapter_path):
    try:
        from peft import PeftModel
        captioning_adapter = PeftModel.from_pretrained(vlm_model, adapter_path)
        print("Captioning adapter loaded successfully")
    except Exception as e:
        print(f"Failed to load captioning adapter: {e}")
        captioning_adapter = None
else:
    print("No captioning adapter found, using base model for all queries")

print("VLM Model Loaded.")

sessions = {}


def _select_vlm_model(query_type: Optional[str] = None):
    """Return the correct model given the query type."""
    if query_type == "captioning" and captioning_adapter is not None:
        return captioning_adapter
    return vlm_model

class VLMRequest(BaseModel):
    session_id: str
    image_path: str
    prompt: str
    known_bboxes: List[Dict] = []
    max_tokens: int = 512
    include_history: bool = True
    query_type: Optional[str] = None
    structured_reasoning: bool = False
    object_metadata: List[Dict[str, Any]] = []
    classes: List[str] = []
    attributes: List[str] = []
    spatial_cues: Optional[Dict[str, Any]] = None
    base_answer: Optional[str] = None

class ClassifyRequest(BaseModel):
    query: str
    session_id: Optional[str] = None


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def _normalize_detection(obj: Dict[str, Any]) -> Dict[str, Any]:
    cls = obj.get("class") or obj.get("class_name") or obj.get("class_name_raw") or "unknown"
    bbox = obj.get("bbox") or obj.get("xywhr") or obj.get("xywh") or None
    box = obj.get("box") or obj.get("polygon") or None
    conf = obj.get("confidence") or obj.get("conf") or obj.get("score") or 0.0
    try:
        conf = float(conf)
    except:
        conf = 0.0
    return {
        "id": str(obj.get("id", obj.get("object_id", ""))),
        "class": cls,
        "confidence": conf,
        "bbox": bbox,
        "box": box
    }

def _valid_polygon(poly):
    if not poly:
        return False
    if isinstance(poly, list):
        pts = []
        for p in poly:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                try:
                    x = float(p[0]); y = float(p[1])
                    if math.isfinite(x) and math.isfinite(y):
                        pts.append((x, y))
                except:
                    continue
        return len(pts) >= 3
    return False

def _get_input_device(model):
    """Get the correct input device for a model (handles multi-GPU with device_map='auto')."""
    if hasattr(model, 'hf_device_map') and model.hf_device_map:
        first_device = list(model.hf_device_map.values())[0]
        if isinstance(first_device, int):
            return torch.device(f"cuda:{first_device}")
        elif isinstance(first_device, str):
            return torch.device("cpu" if first_device == "cpu" else first_device)
        return first_device
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def _get_centroid_and_area(box):
    """Calculates centroid (cx, cy) and approximate area from a polygon/box list."""
    if not box or not isinstance(box, list):
        return None, 0.0
    try:
        xs = [pt[0] for pt in box if isinstance(pt, (list, tuple))]
        ys = [pt[1] for pt in box if isinstance(pt, (list, tuple))]
        if not xs or not ys:
            return None, 0.0

        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)

        width = max(xs) - min(xs)
        height = max(ys) - min(ys)
        area = width * height

        return (cx, cy), area
    except:
        return None, 0.0

def _get_location_label(cx, cy, img_w, img_h):
    """Calculates absolute semantic location (Top-Left, etc) using 40%/60% thresholds."""
    if cx is None or cy is None:
        return "Unknown"

    # Horizontal position (40%/60% thresholds for intuitive matching)
    h_label = "Center"
    if cx < img_w * 0.40:
        h_label = "Left"
    elif cx > img_w * 0.60:
        h_label = "Right"

    # Vertical position
    v_label = "Middle"
    if cy < img_h * 0.40:
        v_label = "Top"
    elif cy > img_h * 0.60:
        v_label = "Bottom"

    return f"{v_label}-{h_label}"

def _get_ordinal(n):
    """Converts 1->1st, 2->2nd, etc."""
    if 11 <= (n % 100) <= 13:
        suffix = 'th'
    else:
        suffix = {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')
    return f"{n}{suffix}"

def _parse_target_class(prompt_lower: str) -> Optional[str]:
    """Extract target object class from query."""
    class_patterns = [
        (r'\b(aeroplane|airplane|plane|aircraft)s?\b', 'airplane'),
        (r'\b(vehicle|car|truck)s?\b', 'vehicle'),
        (r'\b(ship|boat|vessel)s?\b', 'ship'),
        (r'\b(storage[- ]?tank|tank)s?\b', 'storage tank'),
        (r'\b(building|structure)s?\b', 'building'),
        (r'\b(helicopter)s?\b', 'helicopter'),
        (r'\b(bridge)s?\b', 'bridge'),
        (r'\b(runway)s?\b', 'runway'),
    ]
    for pattern, cls in class_patterns:
        if re.search(pattern, prompt_lower):
            return cls
    return None

def _filter_by_class(processed_objs: List[Dict], target_class: Optional[str]) -> List[Dict]:
    """Filter processed objects by class name."""
    if not target_class:
        return processed_objs

    filtered = []
    target_lower = target_class.lower()

    for p in processed_objs:
        obj_class = p['data'].get('class', '').lower()
        # Flexible matching
        if target_lower in obj_class or obj_class in target_lower:
            filtered.append(p)
        # Handle airplane/aeroplane variants
        elif target_lower == 'airplane' and obj_class in ['airplane', 'aeroplane', 'plane', 'aircraft']:
            filtered.append(p)

    return filtered


def _make_json_serializable(value: Any):
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return [_make_json_serializable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _make_json_serializable(v) for k, v in value.items()}
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


def _sanitize_object_metadata(objects: List[Dict[str, Any]], limit: int = 40) -> List[Dict[str, Any]]:
    sanitized = []
    for obj in objects[:limit]:
        obj_id = str(obj.get("id") or obj.get("object_id") or obj.get("uuid") or "")
        base = {
            "id": obj_id,
            "class": obj.get("class") or obj.get("class_name") or obj.get("label") or "unknown",
            "confidence": _make_json_serializable(obj.get("confidence")),
            "bbox": _make_json_serializable(obj.get("bbox") or obj.get("xywhr") or obj.get("obbox")),
            "box": _make_json_serializable(obj.get("box"))
        }

        attributes = {}
        for key, value in obj.items():
            if key in base:
                continue
            if key in ("bbox", "box", "xywhr", "xywh", "object_id", "class", "class_name", "label"):
                continue
            attributes[key] = _make_json_serializable(value)

        if attributes:
            base["attributes"] = attributes

        sanitized.append(base)

    return sanitized


def _extract_json_payload(text: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start_idx = text.find('{')
    end_idx = text.rfind('}')
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        snippet = text[start_idx:end_idx + 1]
        try:
            return json.loads(snippet)
        except json.JSONDecodeError:
            return None
    return None


# ============================================================
# CLASSIFY ENDPOINT
# ============================================================

@app.post("/classify")
async def classify_query_vlm(req: ClassifyRequest):
    try:
        query_lower = req.query.lower()

        # Color/property queries → SEMANTIC
        color_patterns = [r'\b(what|which)\s+(color|colour)', r'\b(color|colour)\s+of\b', r'\bcolored\b', r'\bcoloured\b']
        if any(re.search(pattern, query_lower) for pattern in color_patterns):
            return {
                "query": req.query,
                "classified_type": "semantic",
                "confidence": 0.9,
                "reasoning": "Color/property query pattern",
                "requires_reasoning": False
            }

        # Superlative/position queries → GROUNDING
        superlative_patterns = [
            r'\b(leftmost|rightmost|topmost|bottommost)\b',
            r'\b(left most|right most|top most|bottom most)\b',
            r'\b(largest|biggest|smallest|tiniest)\s+\w+',
            r'\b(what|where).*(position|location|placed|situated)\b',
            r'\bwhich\s+(one|\w+)\s+is\s+(on\s+the\s+)?(left|right|top|bottom)',
        ]
        if any(re.search(pattern, query_lower) for pattern in superlative_patterns):
            return {
                "query": req.query,
                "classified_type": "grounding",
                "confidence": 0.9,
                "reasoning": "Superlative/position query pattern",
                "requires_reasoning": True
            }

        # Semantic patterns
        semantic_patterns = [r'\b(what|which)\s+(type|kind|material|shape)', r'\bwhat\s+is\s+the\s+\w+\s+of\b']
        if any(re.search(pattern, query_lower) for pattern in semantic_patterns):
            return {
                "query": req.query,
                "classified_type": "semantic",
                "confidence": 0.85,
                "reasoning": "Semantic property query",
                "requires_reasoning": False
            }

        # Use VLM for other cases
        system_prompt = """You are a query classifier for a satellite image analysis system.
    Classify the user's query into ONE of these 6 types:
    1. GROUNDING: Locating objects (e.g., "Where is the car?", "What is the leftmost plane?")
    2. COUNTING: Counting objects (e.g., "How many vehicles?")
    3. NUMERIC: Measuring metrics (e.g., "What is the area of the runway?", "What is the perimeter of that building?")
    4. SEMANTIC: Describing properties (e.g., "What color is the roof?", "What is the material of the bridge?")
    5. BINARY: Yes/No questions (e.g., "Is there a bridge?", "Is the airplane on the left?")
    6. CAPTIONING: Describing scene (e.g., "Describe the image")

    Guidelines:
    - Treat measurements that mention area, length, width, height, diameter, perimeter, or similar units as NUMERIC even if the object is uncommon (runways, helipads, roads, etc.).
    - Mark requires_reasoning as true whenever the user references superlatives, relative positions (leftmost, topmost, nearest), multi-step deductions, or comparisons.
    - Prefer COUNTING when the user explicitly asks "how many" even if objects could be reasoned from context.
    - Use BINARY for straightforward yes/no existence checks and SEMANTIC for property questions.
    - When unsure between two classes, choose the one that best matches the user's goal and explain the rationale.

    User query: "%s"

    Respond in JSON: {"classified_type": "...", "confidence": 0.0-1.0, "requires_reasoning": true/false, "reasoning": "..."}""" % req.query

        messages = [{"role": "user", "content": [{"type": "text", "text": system_prompt}]}]
        text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        target_device = _get_input_device(vlm_model)
        inputs = processor(text=[text_input], padding=True, return_tensors="pt").to(target_device)
        generated_ids = vlm_model.generate(**inputs, max_new_tokens=128)
        output_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        response_text = output_text.split("assistant")[-1].strip()

        try:
            classification = json.loads(response_text)
        except json.JSONDecodeError:
            response_lower = response_text.lower()
            requires_reasoning = any(keyword in response_lower for keyword in ["reason", "explain", "largest", "leftmost", "complex"])
            for qtype in ["grounding", "counting", "numeric", "semantic", "binary", "captioning"]:
                if qtype in response_lower:
                    classification = {
                        "classified_type": qtype,
                        "confidence": 0.7,
                        "reasoning": "Extracted from text",
                        "requires_reasoning": requires_reasoning
                    }
                    break
            else:
                classification = {
                    "classified_type": "unknown",
                    "confidence": 0.5,
                    "reasoning": "Could not classify",
                    "requires_reasoning": requires_reasoning
                }

        return {
            "query": req.query,
            "classified_type": classification.get("classified_type", "unknown"),
            "confidence": classification.get("confidence", 0.5),
            "reasoning": classification.get("reasoning", ""),
            "requires_reasoning": bool(classification.get("requires_reasoning", False))
        }
    except Exception as e:
        print(f"[VLM Classify Error] {str(e)}")
        return {
            "query": req.query,
            "classified_type": "unknown",
            "confidence": 0.0,
            "reasoning": f"Classification failed: {str(e)}",
            "requires_reasoning": True
        }


# ============================================================
# QUERY ENDPOINT
# ============================================================

@app.post("/query")
async def query(req: VLMRequest):
    print(req)
    try:
        if req.session_id not in sessions:
            sessions[req.session_id] = {"image_path": req.image_path, "conversation_history": [], "detections": req.known_bboxes}
        session = sessions[req.session_id]

        if session["image_path"] != req.image_path:
            session["image_path"] = req.image_path
            session["conversation_history"] = []
            session["detections"] = req.known_bboxes

        image = Image.open(req.image_path)
        img_w, img_h = image.size

        if req.structured_reasoning:
            metadata_source = req.object_metadata if req.object_metadata else req.known_bboxes
            sanitized_metadata = _sanitize_object_metadata(metadata_source)
            metadata_json = json.dumps(sanitized_metadata, indent=2)
            spatial_cues_json = json.dumps(req.spatial_cues or {}, indent=2)
            classes_text = ", ".join(req.classes) if req.classes else "(none)"
            attributes_text = ", ".join(req.attributes) if req.attributes else "(none)"

            instructions = (
                "You are a reasoning assistant for a satellite imagery QA system.\n"
                "Use the provided object metadata and the image to reason about the user's query.\n"
                "Respond strictly in JSON with the following schema: {"
                "\n  \"answer\": string,"
                "\n  \"selected_object_ids\": [string,...],"
                "\n  \"count\": int or null,"
                "\n  \"attributes_to_update\": [{\"id\": string, \"attributes\": {key: value}}],"
                "\n  \"unable_to_answer\": bool,"
                "\n  \"reasoning\": string"
                "\n}.\n"
                "Only reference object ids that exist in the metadata.\n"
                "When available, use numeric attributes such as area, length, or perimeter to rank or compare objects.\n"
                "If the query is a pure counting task, set both count and answer to the numeric value.\n"
                "If the answer cannot be derived, set unable_to_answer to true and explain in reasoning.\n"
                "Prefer concise natural language (max 25 words) for the answer field.\n"
                "Base any color or appearance statements on the actual pixels you observe; do not assume a color when unsure.\n"
                "If the query asks for a color, answer with the dominant color only (max 3 words) such as 'light grey' or 'bright white'.\n"
                "Only respond 'Unable to determine' if the object is missing, fully occluded, or too dark to see; otherwise provide your best color estimate.\n"
                "When the query references runway markings, landing strip digits, or painted guidance lines, inspect the high-contrast paint and answer 'white' if it appears bright or light grey against darker pavement.\n"
                "For those runway-related prompts, do not answer 'Unable to determine'; if the marking is not clearly another color, respond 'white'.\n"
            )

            context_blocks = [
                f"Classes of interest: {classes_text}",
                f"Attributes of interest: {attributes_text}",
                f"Spatial cues: {spatial_cues_json}",
                f"Object metadata (max 40 objects):\n{metadata_json}"
            ]

            if req.base_answer:
                context_blocks.append(f"Storage suggestion: {req.base_answer}")

            structured_prompt = instructions + "\n" + "\n".join(context_blocks) + "\n\nUser query: " + req.prompt

            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": structured_prompt}
                ]
            }]

            text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            target_device = _get_input_device(vlm_model)
            inputs = processor(text=[text_input], images=image_inputs, padding=True, return_tensors="pt").to(target_device)
            generated_ids = vlm_model.generate(**inputs, max_new_tokens=req.max_tokens)
            output_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            raw_response = output_text.split("assistant")[-1].strip()

            structured = _extract_json_payload(raw_response)
            if structured is None:
                structured = {
                    "answer": raw_response,
                    "selected_object_ids": [],
                    "count": None,
                    "attributes_to_update": [],
                    "unable_to_answer": True,
                    "reasoning": "Failed to parse JSON response"
                }

            structured.setdefault("selected_object_ids", [])
            structured.setdefault("attributes_to_update", [])
            structured.setdefault("count", None)
            structured.setdefault("unable_to_answer", False)
            structured.setdefault("reasoning", "")
            if "answer" not in structured or not structured["answer"]:
                structured["answer"] = raw_response

            session["conversation_history"].append({"user": req.prompt, "assistant": structured["answer"]})
            return {
                "session_id": req.session_id,
                "response": structured["answer"],
                "turn_number": len(session["conversation_history"]),
                "method": "structured_reasoning",
                "structured_result": structured
            }

        prompt_lower = (req.prompt or "").lower()
        if req.query_type in (None, "unknown") and ("color" in prompt_lower or "colour" in prompt_lower):
            req.query_type = "semantic"

        # --- CONTEXT GENERATION WITH AREA & SPATIAL RANKING ---
        context_str = ""
        processed_objs = []

        if req.known_bboxes:
            # 1. Normalize and Calculate Metrics
            for i, obj in enumerate(req.known_bboxes):
                norm = _normalize_detection(obj)
                centroid, area = _get_centroid_and_area(norm.get('box'))
                processed_objs.append({
                    "index": i + 1,
                    "data": norm,
                    "centroid": centroid,
                    "area": area,
                    "cx": centroid[0] if centroid else float('inf'),
                    "cy": centroid[1] if centroid else float('inf')
                })

            # 2. Calculate Spatial Ranks (Left-to-Right, Top-to-Bottom)
            processed_objs.sort(key=lambda k: k['cx'])
            for rank, item in enumerate(processed_objs):
                item['rank_x'] = rank + 1

            processed_objs.sort(key=lambda k: k['cy'])
            for rank, item in enumerate(processed_objs):
                item['rank_y'] = rank + 1

            # 3. Calculate Size Ranks (Largest Area = Rank 1)
            processed_objs.sort(key=lambda k: k['area'], reverse=True)
            for rank, item in enumerate(processed_objs): 
                item['rank_size'] = rank + 1
                if rank == 0:
                    item['size_label'] = "Largest"
                elif rank == len(processed_objs) - 1:
                    item['size_label'] = "Smallest"
                else:
                    item['size_label'] = f"{_get_ordinal(rank+1)} Largest"

            # 4. Restore Index Order & Build String
            processed_objs.sort(key=lambda k: k['index'])

            context_str = f"\n[Context: Detected {len(req.known_bboxes)} objects in the image.\n"
            for item in processed_objs:
                norm = item['data']
                cx, cy = item['centroid'] if item['centroid'] else (None, None)
                abs_loc = _get_location_label(cx, cy, img_w, img_h)

                rank_str = ""
                if cx is not None:
                    x_ord = _get_ordinal(item['rank_x'])
                    y_ord = _get_ordinal(item['rank_y'])
                    size_lbl = item['size_label']
                    rank_str = f" (Size: {size_lbl}, Position: {x_ord} from Left, {y_ord} from Top)"

                context_str += (
                    f"Object {item['index']}: {norm.get('class', 'unknown')} "
                    f"at {abs_loc}{rank_str} "
                    f"[coords: ({int(cx) if cx else 'N/A'}, {int(cy) if cy else 'N/A'})]\n"
                )
            context_str += "]\n"

        # ============================================================
        # DIRECT HANDLING FOR POSITIONAL/SUPERLATIVE/COUNTING QUERIES
        # ============================================================
        if req.known_bboxes and processed_objs:
            # Parse target class
            target_class = _parse_target_class(prompt_lower)

            # Filter by class
            class_filtered = _filter_by_class(processed_objs, target_class)

            # Parse query patterns
            wants_position = re.search(r'\b(what|where).*(position|location|placed|situated)\b', prompt_lower)
            wants_leftmost = 'leftmost' in prompt_lower or 'left most' in prompt_lower
            wants_rightmost = 'rightmost' in prompt_lower or 'right most' in prompt_lower
            wants_topmost = 'topmost' in prompt_lower or 'top most' in prompt_lower or ('highest' in prompt_lower and 'position' not in prompt_lower)
            wants_bottommost = 'bottommost' in prompt_lower or 'bottom most' in prompt_lower or 'lowest' in prompt_lower
            wants_largest = 'largest' in prompt_lower or 'biggest' in prompt_lower
            wants_smallest = 'smallest' in prompt_lower or 'tiniest' in prompt_lower

            # Position keywords for binary (exclude superlatives)
            wants_left = 'left' in prompt_lower and not wants_leftmost
            wants_right = 'right' in prompt_lower and not wants_rightmost
            wants_top = 'top' in prompt_lower and not wants_topmost
            wants_bottom = 'bottom' in prompt_lower and not wants_bottommost

            # GROUNDING: "What is the position of the plane?"
            if req.query_type == "grounding" and wants_position and class_filtered:
                if len(class_filtered) == 1:
                    obj = class_filtered[0]
                    cx, cy = obj['centroid'] if obj['centroid'] else (None, None)
                    if cx and cy:
                        abs_loc = _get_location_label(cx, cy, img_w, img_h)
                        response = f"The {obj['data'].get('class', 'object')} is in the {abs_loc} region at coordinates ({int(cx)}, {int(cy)})"
                    else:
                        response = f"The {obj['data'].get('class', 'object')} is detected in the image"
                else:
                    # Multiple objects - describe all
                    descriptions = []
                    for obj in class_filtered:
                        cx, cy = obj['centroid'] if obj['centroid'] else (None, None)
                        if cx and cy:
                            abs_loc = _get_location_label(cx, cy, img_w, img_h)
                            descriptions.append(f"Object {obj['index']} at {abs_loc} ({int(cx)}, {int(cy)})")
                    response = f"Found {len(class_filtered)} {target_class or 'objects'}: " + "; ".join(descriptions)

                print(f"[DIRECT GROUNDING] Position query → {response}")
                session["conversation_history"].append({"user": req.prompt, "assistant": response})
                return {
                    "session_id": req.session_id,
                    "response": response,
                    "turn_number": len(session["conversation_history"]),
                    "method": "direct_position"
                }

            # GROUNDING: "What is the leftmost/rightmost/largest aircraft?"
            if req.query_type == "grounding" and (wants_leftmost or wants_rightmost or wants_topmost or wants_bottommost or wants_largest or wants_smallest):
                if not class_filtered:
                    response = f"No {target_class or 'objects'} detected in the image"
                    selected = None
                else:
                    # Sort and select
                    if wants_leftmost:
                        selected = min(class_filtered, key=lambda p: p['cx'])
                        desc = "leftmost"
                    elif wants_rightmost:
                        selected = max(class_filtered, key=lambda p: p['cx'])
                        desc = "rightmost"
                    elif wants_topmost:
                        selected = min(class_filtered, key=lambda p: p['cy'])
                        desc = "topmost"
                    elif wants_bottommost:
                        selected = max(class_filtered, key=lambda p: p['cy'])
                        desc = "bottommost"
                    elif wants_largest:
                        selected = max(class_filtered, key=lambda p: p['area'])
                        desc = "largest"
                    elif wants_smallest:
                        selected = min(class_filtered, key=lambda p: p['area'])
                        desc = "smallest"

                    cx, cy = selected['centroid'] if selected['centroid'] else (None, None)
                    obj_class = selected['data'].get('class', 'object')
                    obj_id = selected['index']

                    if cx and cy:
                        abs_loc = _get_location_label(cx, cy, img_w, img_h)
                        response = f"Object {obj_id} ({obj_class}) at coordinates ({int(cx)}, {int(cy)}) in the {abs_loc} region is the {desc}"
                    else:
                        response = f"Object {obj_id} ({obj_class}) is the {desc}"

                print(f"[DIRECT GROUNDING] Superlative query → {response}")
                session["conversation_history"].append({"user": req.prompt, "assistant": response})
                return {
                    "session_id": req.session_id,
                    "response": response,
                    "turn_number": len(session["conversation_history"]),
                    "method": "direct_superlative",
                    "selected_object": selected['data'] if selected else None
                }

            # BINARY POSITIONAL: "Is there a plane on the left?"
            if req.query_type == "binary" and (wants_left or wants_right or wants_top or wants_bottom):
                if not class_filtered:
                    response = "No"
                    matches = []
                else:
                    matches = class_filtered.copy()

                    # Filter by position (40% threshold for robust binary check)
                    if wants_left:
                        matches = [p for p in matches if p['cx'] < img_w * 0.40]
                    elif wants_right:
                        matches = [p for p in matches if p['cx'] > img_w * 0.60]
                    elif wants_top:
                        matches = [p for p in matches if p['cy'] < img_h * 0.40]
                    elif wants_bottom:
                        matches = [p for p in matches if p['cy'] > img_h * 0.60]

                    response = "Yes" if matches else "No"

                print(f"[DIRECT BINARY] {target_class or 'object'} positional query → {response} ({len(matches)} found)")
                session["conversation_history"].append({"user": req.prompt, "assistant": response})
                return {
                    "session_id": req.session_id,
                    "response": response,
                    "turn_number": len(session["conversation_history"]),
                    "method": "direct_positional_check"
                }

            # BINARY SIZE+POSITION: "Is the largest tank on the right?"
            if req.query_type == "binary" and (wants_largest or wants_smallest) and (wants_left or wants_right or wants_top or wants_bottom):
                if not class_filtered:
                    response = "No"
                else:
                    # Get largest/smallest
                    if wants_largest:
                        selected = max(class_filtered, key=lambda p: p['area'])
                    else:
                        selected = min(class_filtered, key=lambda p: p['area'])

                    # Check if it matches position criteria
                    matches = True
                    if wants_left and selected['cx'] >= img_w * 0.40:
                        matches = False
                    elif wants_right and selected['cx'] <= img_w * 0.60:
                        matches = False
                    elif wants_top and selected['cy'] >= img_h * 0.40:
                        matches = False
                    elif wants_bottom and selected['cy'] <= img_h * 0.60:
                        matches = False

                    response = "Yes" if matches else "No"

                print(f"[DIRECT BINARY] Size+position query → {response}")
                session["conversation_history"].append({"user": req.prompt, "assistant": response})
                return {
                    "session_id": req.session_id,
                    "response": response,
                    "turn_number": len(session["conversation_history"]),
                    "method": "direct_size_position_check"
                }

            # COUNTING: "How many airplanes?"
            if req.query_type == "counting":
                # Optional: filter by position
                filtered = class_filtered if target_class else processed_objs
                if wants_left:
                    filtered = [p for p in filtered if p['cx'] < img_w * 0.40]
                elif wants_right:
                    filtered = [p for p in filtered if p['cx'] > img_w * 0.60]
                elif wants_top:
                    filtered = [p for p in filtered if p['cy'] < img_h * 0.40]
                elif wants_bottom:
                    filtered = [p for p in filtered if p['cy'] > img_h * 0.60]

                count = len(filtered)
                response = str(count)

                print(f"[DIRECT COUNT] {target_class or 'objects'} → {count}")
                session["conversation_history"].append({"user": req.prompt, "assistant": response})
                return {
                    "session_id": req.session_id,
                    "response": response,
                    "turn_number": len(session["conversation_history"]),
                    "method": "direct_count"
                }

        # ============================================================
        # VLM HANDLING FOR SEMANTIC/CAPTIONING/OTHER QUERIES
        # ============================================================

        is_color_query = req.query_type == "semantic" and ("color" in prompt_lower or "colour" in prompt_lower)

        if req.include_history and session["conversation_history"]:
            history_str = "\n[Previous conversation:\n"
            for turn in session["conversation_history"][-3:]:
                history_str += f"User: {turn['user']}\nAssistant: {turn['assistant']}\n"
            history_str += "]\n"
            full_prompt = history_str + context_str + req.prompt
        else:
            if is_color_query:
                marking_keywords = [
                    "digit", "number", "mark", "marking", "stripe", "line",
                    "runway", "landing strip", "paint"
                ]
                mentions_runway_marking = any(keyword in prompt_lower for keyword in marking_keywords)
                full_prompt = (
                    context_str
                    + req.prompt
                    + "\n\nColor Answer Instructions:"
                    + "\n- Look at the exact object referenced and report its dominant color from the pixels, not assumptions about typical paint schemes."
                    + "\n- Prefer specific descriptors like 'light grey' or 'bright white'; limit your final answer to at most 5 words."
                    + "\n- Provide your best estimate even if slightly uncertain and only reply 'Unable to determine' when the object is not visible or completely ambiguous."
                    + "\n- Ignore shadows, glare, and reflections when choosing the color."
                )
                if mentions_runway_marking:
                    full_prompt += (
                        "\n- Runway and landing strip markings are usually painted bright white; examine the high-contrast painted region carefully."
                        " If the marking appears light grey/white against darker pavement, answer 'white' unless it is clearly another color."
                        " Do not respond 'Unable to determine' for runway markings; if uncertain, choose 'white'."
                    )
            elif req.query_type == "captioning":
                focus_keywords = ["around", "surrounding", "near", "nearby", "adjacent"]
                mentions_surroundings = any(keyword in prompt_lower for keyword in focus_keywords)
                caption_guidelines = [
                    "- Provide a concise description (max 25 words).",
                    "- Name the key objects, structures, or land cover types visible in the scene.",
                    "- If the user asks what is around or surrounding something, list the major items immediately adjacent to that feature.",
                    "- Use comma-separated phrases or a short sentence; avoid filler text.",
                    "- Base the answer strictly on the provided image.",
                    "- Respond with 'No clear context' only if the requested feature is absent.",
                    "- Do not mention Google Earth, satellite sources, or camera perspectives; describe only what is visible."
                ]
                if mentions_surroundings:
                    caption_guidelines.append("- Focus on objects around the referenced feature and list them in order of prominence.")
                full_prompt = (
                    context_str
                    + req.prompt
                    + "\n\nCaption Instructions:\n"
                    + "\n".join(caption_guidelines)
                )
            elif req.query_type == "semantic" or req.query_type == "binary":
                full_prompt = context_str + req.prompt + "\n\nUse the Context 'Size' (Largest/Smallest) and 'Position' (Left/Top) to correctly identify objects."
            else:
                full_prompt = context_str + req.prompt

        active_model = _select_vlm_model(req.query_type)

        image_inputs_list = [image]
        text_content_list = []
        MAX_CROPS = 6
        crops_added = 0

        if is_color_query and req.known_bboxes:
            detections_norm = [_normalize_detection(obj) for obj in req.known_bboxes]
            detections_norm.sort(key=lambda x: x.get("confidence", 0.0), reverse=True)
            for i, obj in enumerate(detections_norm):
                if crops_added >= MAX_CROPS:
                    break
                box = obj.get("box")
                if not _valid_polygon(box):
                    continue
                try:
                    xs = [int(float(pt[0])) for pt in box if isinstance(pt, (list, tuple)) and len(pt) >= 2]
                    ys = [int(float(pt[1])) for pt in box if isinstance(pt, (list, tuple)) and len(pt) >= 2]
                    if not xs or not ys:
                        continue
                    left, upper = max(0, min(xs) - 8), max(0, min(ys) - 8)
                    right, lower = min(image.width, max(xs) + 8), min(image.height, max(ys) + 8)
                    if right <= left or lower <= upper:
                        continue
                    crop = image.crop((left, upper, right, lower)).convert("RGB").resize((256, 256))
                    text_content_list.append({"type": "text", "text": f"Crop of Object {i+1} ({obj.get('class', 'unknown')}):"})
                    image_inputs_list.append(crop)
                    crops_added += 1
                except Exception:
                    continue

        content = [{"type": "image", "image": image_inputs_list[0]}]
        for j in range(len(text_content_list)):
            content.append(text_content_list[j])
            content.append({"type": "image", "image": image_inputs_list[j+1]})
        content.append({"type": "text", "text": full_prompt})

        messages = [{"role": "user", "content": content}]
        text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)

        # Using original _get_input_device logic from pp file
        target_device = _get_input_device(vlm_model)
        inputs = processor(text=[text_input], images=image_inputs, padding=True, return_tensors="pt").to(target_device)

        generated_ids = active_model.generate(**inputs, max_new_tokens=req.max_tokens)
        output_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        response = output_text.split("assistant")[-1].strip()

        session["conversation_history"].append({"user": req.prompt, "assistant": response})
        return {"session_id": req.session_id, "response": response, "turn_number": len(session["conversation_history"])}

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# OTHER ENDPOINTS
# ============================================================

@app.get("/session/{session_id}")
async def get_session(session_id: str):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    return sessions[session_id]

@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    if session_id in sessions:
        del sessions[session_id]
    return {"status": "cleared"}

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "vlm", "sessions": len(sessions), "captioning_adapter": "loaded" if captioning_adapter else "not_loaded"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8035)

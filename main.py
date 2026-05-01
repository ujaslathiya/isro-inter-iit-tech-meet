"""
FastAPI REST Server for Frontend Integration
Port: 9000
"""
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pathlib import Path
import uuid
import asyncio
import httpx
from typing import Any, Dict, List, Optional, Tuple
from query_classifier import classify_query, QueryType
import json
import re
import math

app = FastAPI(title="GeoNLI API Server")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Service URLs
YOLO_URL = "http://localhost:8034"
VLM_URL = "http://localhost:8035"
SAM_URL = "http://localhost:8036"
STORAGE_URL = "http://localhost:8037"

# Temporary storage for uploaded images
UPLOAD_DIR = Path("/tmp/geonli_uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

class QueryProcessor:
    def __init__(self, session_id: str, image_path: str):
        self.session_id = session_id
        self.image_path = image_path
        self.spatial_resolution = None  # Spatial resolution must be provided by user when needed
        self.awaiting_resolution = False
        self.pending_resolution_query: Optional[str] = None
        self.client = httpx.AsyncClient(timeout=120.0)
    
    async def close(self):
        await self.client.aclose()
    
    async def initialize_session(self) -> Dict:
        """Run YOLO detection and populate storage - called once per image"""
        try:
            # Step 1: YOLO Detection
            resp = await self.client.post(
                f"{YOLO_URL}/detect",
                json={
                    "session_id": self.session_id,
                    "image_path": self.image_path
                }
            )
            resp.raise_for_status()
            yolo_result = resp.json()
            
            print("YOLO Detection completed, populating storage...")
            print("Detected objects:", yolo_result.get("detections", []))
            # Step 2: Populate Storage
            storage_resp = await self.client.post(
                f"{STORAGE_URL}/populate",
                json={
                    "session_id": self.session_id,
                    "detections": yolo_result["detections"]
                }
            )
            storage_resp.raise_for_status()
            
            return {"success": True, "detections": yolo_result["detections"]}
        except Exception as e:
            return {"success": False, "error": str(e)}

    async def _fetch_storage_objects(self) -> List[Dict]:
        try:
            storage_resp = await self.client.get(
                f"{STORAGE_URL}/session/{self.session_id}/all"
            )
            storage_resp.raise_for_status()
            return storage_resp.json().get('objects', [])
        except Exception:
            return []

    def _extract_spatial_resolution(self, text: str) -> Optional[float]:
        if not text:
            return None
        patterns = [
            r"(\d+(?:\.\d+)?)\s*(?:meters?|metres?|m)\s*(?:per|\/)?\s*(?:pixel|px|pix)",
            r"(\d+(?:\.\d+)?)\s*(?:mpp)"
        ]
        lowered = text.lower()
        for pattern in patterns:
            match = re.search(pattern, lowered)
            if match:
                try:
                    return float(match.group(1))
                except ValueError:
                    continue
        if any(keyword in lowered for keyword in ["resolution", "gsd", "ground sampling"]):
            match = re.search(r"(\d+(?:\.\d+)?)", lowered)
            if match:
                try:
                    return float(match.group(1))
                except ValueError:
                    pass
        if self.awaiting_resolution:
            stripped = text.strip()
            if re.fullmatch(r"\d+(?:\.\d+)?", stripped):
                try:
                    return float(stripped)
                except ValueError:
                    return None
        return None

    def _is_resolution_statement(self, text: str) -> bool:
        if not text:
            return False
        lowered = text.lower()
        if '?' in lowered:
            return False
        question_tokens = ["what", "where", "how", "count", "find", "locate", "show", "mark", "describe", "is there", "are there"]
        if any(token in lowered for token in question_tokens):
            return False
        return any(keyword in lowered for keyword in ["resolution", "mpp", "per pixel", "ground sampling"])

    def _resolution_ack_response(self, value: float) -> Dict:
        rounded = round(value, 4)
        return {
            "answer": f"Spatial resolution updated to {rounded} meters per pixel.",
            "query_type": QueryType.UNKNOWN.value,
            "pipeline_used": "metadata",
            "bounding_boxes": [],
            "measurements": [],
            "metadata": {
                "classes": [],
                "attributes": [],
                "is_vrs_query": False,
                "requires_reasoning": False,
                "classified_by": "metadata",
                "spatial_resolution": rounded,
                "needs_spatial_resolution": False
            }
        }

    def _maybe_handle_resolution_command(self, query: str) -> Optional[Dict]:
        value = self._extract_spatial_resolution(query)
        if value is None:
            return None
        awaiting_before = self.awaiting_resolution
        self.spatial_resolution = value
        self.awaiting_resolution = False
        if awaiting_before or self._is_resolution_statement(query):
            return self._resolution_ack_response(value)
        return None

    def _resolution_request_response(self) -> Dict:
        self.awaiting_resolution = True
        return {
            "answer": "Spatial resolution required. Please provide meters per pixel (e.g., 0.5 or 0.5 m per pixel).",
            "query_type": QueryType.UNKNOWN.value,
            "pipeline_used": "spatial_resolution_request",
            "bounding_boxes": [],
            "measurements": [],
            "metadata": {
                "classes": [],
                "attributes": [],
                "is_vrs_query": False,
                "requires_reasoning": False,
                "classified_by": "metadata",
                "needs_spatial_resolution": True
            }
        }

    def _attach_common_metadata(self, response: Dict) -> Dict:
        metadata = response.setdefault("metadata", {})
        metadata["spatial_resolution"] = self.spatial_resolution
        return response

    def _infer_classes_from_query(self, query: str, objects: List[Dict]) -> List[str]:
        if not query or not objects:
            return []
        tokens = re.findall(r"[a-z0-9\-]+", query.lower())
        if not tokens:
            return []
        matches = []
        seen = set()
        for obj in objects:
            obj_class = (obj.get('class') or '').lower()
            if not obj_class or obj_class in seen:
                continue
            for token in tokens:
                if token and (token in obj_class or obj_class in token):
                    matches.append(obj_class)
                    seen.add(obj_class)
                    break
        return matches

    def _resolve_spatial_superlative(self, query: str, query_info: Dict, objects: List[Dict]) -> Optional[Dict]:
        cues = query_info.get('spatial_reasoning', {}) or {}
        extreme = cues.get('extreme')
        comparative = cues.get('comparative')

        valid_comparatives = {'largest', 'smallest', 'longest', 'shortest'}
        valid_extremes = {'leftmost', 'rightmost', 'topmost', 'bottommost'}

        if not extreme and (comparative not in valid_comparatives):
            return None

        candidates = self._filter_objects_by_classes(objects, query_info.get('classes', []))
        if not candidates:
            if not query_info.get('classes'):
                return None
            candidates = objects

        metrics = []
        for obj in candidates:
            bbox = obj.get('bbox')
            if not bbox or len(bbox) < 4:
                continue
            try:
                center_x, center_y, width, height = map(float, bbox[:4])
            except (TypeError, ValueError):
                continue
            metrics.append({
                "object": obj,
                "left": center_x - width / 2.0,
                "right": center_x + width / 2.0,
                "top": center_y - height / 2.0,
                "bottom": center_y + height / 2.0,
                "center_x": center_x,
                "center_y": center_y,
                "area": width * height,
                "width": width,
                "height": height
            })

        if not metrics:
            return None

        selected_metric = None
        description = None

        if extreme in valid_extremes:
            if extreme == 'leftmost':
                selected_metric = min(metrics, key=lambda m: (m['left'], m['center_y']))
            elif extreme == 'rightmost':
                selected_metric = max(metrics, key=lambda m: (m['right'], -m['center_y']))
            elif extreme == 'topmost':
                selected_metric = min(metrics, key=lambda m: (m['top'], m['center_x']))
            elif extreme == 'bottommost':
                selected_metric = max(metrics, key=lambda m: (m['bottom'], -m['center_x']))
            description = extreme

        elif comparative in valid_comparatives:
            if comparative == 'largest':
                selected_metric = max(metrics, key=lambda m: m['area'])
            elif comparative == 'smallest':
                selected_metric = min(metrics, key=lambda m: m['area'])
            elif comparative == 'longest':
                selected_metric = max(metrics, key=lambda m: max(m['width'], m['height']))
            elif comparative == 'shortest':
                selected_metric = min(metrics, key=lambda m: max(m['width'], m['height']))
            description = comparative

        if not selected_metric:
            return None

        selected_obj = selected_metric['object']
        target_class = query_info.get('classes', [selected_obj.get('class', 'object')])
        class_name = target_class[0] if target_class else selected_obj.get('class', 'object')
        obj_id = str(selected_obj.get('id', selected_obj.get('object_id', '')))
        descriptor = description.replace('_', ' ') if description else ''

        measurement_attrs = {'area', 'length', 'perimeter', 'width', 'height', 'diameter'}
        needs_measurement = (
            query_info.get('type') == QueryType.NUMERIC or
            any(attr in measurement_attrs for attr in query_info.get('attributes', []))
        )

        if descriptor and class_name:
            answer = f"Object {obj_id} ({class_name}) is the {descriptor} {class_name} in the image."
        elif descriptor:
            answer = f"Object {obj_id} is the {descriptor} object in the image."
        else:
            answer = f"Object {obj_id} is selected."

        return {
            "objects": [selected_obj],
            "answer": answer,
            "pipeline": "spatial_resolver",
            "requires_measurement": needs_measurement,
            "descriptor": descriptor
        }

    def _extract_measurement_from_objects(self, objects: List[Dict], attributes: List[str]) -> Tuple[Optional[str], Optional[Any], Optional[Dict]]:
        if not objects:
            return None, None, None

        preferred_attrs = attributes[:] if attributes else []
        if not preferred_attrs:
            preferred_attrs = ['area']

        fallback_order = ['area', 'length', 'perimeter', 'width', 'height', 'diameter']
        candidate_attrs = preferred_attrs + [attr for attr in fallback_order if attr not in preferred_attrs]

        for attr in candidate_attrs:
            for obj in objects:
                value = obj.get(attr)
                if value is None:
                    attributes_block = obj.get('attributes')
                    if isinstance(attributes_block, dict):
                        value = attributes_block.get(attr)
                normalized_value = self._normalize_measurement_value(value)
                if normalized_value is not None:
                    return attr, normalized_value, obj

        return None, None, None

    def _normalize_measurement_value(self, value: Any) -> Optional[Any]:
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return value
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return None
            try:
                return float(stripped)
            except ValueError:
                return stripped
        return None

    def _truncate_metric(self, value: Any) -> Optional[float]:
        numeric_value = self._normalize_measurement_value(value)
        if numeric_value is None or isinstance(numeric_value, str):
            return None
        sign = -1 if numeric_value < 0 else 1
        truncated = math.floor(abs(numeric_value) * 100.0) / 100.0
        return sign * truncated

    def _metric_to_string(self, value: Any) -> Optional[str]:
        truncated = self._truncate_metric(value)
        if truncated is None:
            return None
        return f"{truncated:.2f}"

    def _truncate_measurements(self, measurements: List[Dict]) -> List[Dict]:
        if not measurements:
            return []
        truncated_measurements: List[Dict] = []
        for measurement in measurements:
            updated = measurement.copy()
            for key in ('area', 'length', 'perimeter'):
                if key in updated:
                    truncated_value = self._truncate_metric(updated[key])
                    if truncated_value is not None:
                        updated[key] = truncated_value
            truncated_measurements.append(updated)
        return truncated_measurements
    
    async def process_query(self, query: str) -> Dict:
        """Process user query and return structured response"""
        
        resolution_ack = self._maybe_handle_resolution_command(query)
        if resolution_ack:
            if self.pending_resolution_query:
                pending_query = self.pending_resolution_query
                self.pending_resolution_query = None
                return await self.process_query(pending_query)
            return self._attach_common_metadata(resolution_ack)

        # Classify query
        query_info = classify_query(query)
        qtype = query_info['type']
        
        response = {
            "answer": "",
            "query_type": qtype.value,
            "pipeline_used": "",
            "bounding_boxes": [],
            "measurements": [],
            "metadata": {
                "classes": query_info.get('classes', []),
                "attributes": query_info.get('attributes', []),
                "is_vrs_query": query_info.get('is_vrs_query', False),
                "requires_reasoning": query_info.get('requires_reasoning', False),
                "classified_by": query_info.get('classified_by', 'regex')
            }
        }
        requires_reasoning = query_info.get('requires_reasoning', False)
        
        # Get storage objects
        objects = await self._fetch_storage_objects()

        if not query_info.get('classes'):
            inferred_classes = self._infer_classes_from_query(query, objects)
            if inferred_classes:
                query_info['classes'] = inferred_classes
                response["metadata"]["classes"] = inferred_classes

        spatial_resolution_result = self._resolve_spatial_superlative(query, query_info, objects)
        if spatial_resolution_result:
            selected_objects = spatial_resolution_result.get("objects", [])
            if selected_objects:
                response["bounding_boxes"] = self._format_bounding_boxes(selected_objects)
            response["pipeline_used"] = spatial_resolution_result.get("pipeline", "spatial_resolver")
            response["metadata"]["requires_reasoning"] = False

            if spatial_resolution_result.get("requires_measurement"):
                attr_name, attr_value, source_obj = self._extract_measurement_from_objects(
                    selected_objects,
                    query_info.get('attributes', [])
                )

                if attr_name and attr_value is not None:
                    response["answer"] = str(attr_value)
                    measurement_entries = []
                    for obj in selected_objects:
                        entry = {
                            "id": obj.get('id'),
                            "class": obj.get('class')
                        }
                        obj_value = obj.get(attr_name)
                        if obj_value is None:
                            obj_attrs = obj.get('attributes')
                            if isinstance(obj_attrs, dict):
                                obj_value = obj_attrs.get(attr_name)
                        normalized_obj_value = self._normalize_measurement_value(obj_value)
                        if normalized_obj_value is None and source_obj and obj is source_obj:
                            normalized_obj_value = attr_value
                        truncated_obj_value = self._truncate_metric(normalized_obj_value)
                        if truncated_obj_value is not None:
                            entry[attr_name] = truncated_obj_value
                        measurement_entries.append(entry)
                    response["measurements"] = measurement_entries
                    response["metadata"]["needs_spatial_resolution"] = False
                    formatted_answer = self._metric_to_string(attr_value)
                    if formatted_answer is not None:
                        response["answer"] = formatted_answer
                    return self._attach_common_metadata(response)

                mensuration_result = await self._pipeline_mensuration(
                    query,
                    query_info,
                    objects,
                    target_objects=selected_objects
                )

                if 'query_type' in mensuration_result and mensuration_result.get('pipeline_used') == 'spatial_resolution_request':
                    result_metadata = mensuration_result.setdefault('metadata', {})
                    if response["metadata"].get('classes') and not result_metadata.get('classes'):
                        result_metadata['classes'] = response["metadata"]["classes"]
                    return self._attach_common_metadata(mensuration_result)

                measurements = self._truncate_measurements(mensuration_result.get('measurements', []))
                if measurements:
                    response["measurements"] = measurements
                    attrs = query_info.get('attributes') or ['area']
                    primary_attr = attrs[0]
                    value = measurements[0].get(primary_attr)
                    if value is not None:
                        response["answer"] = str(value)
                    else:
                        response["answer"] = mensuration_result.get('answer', spatial_resolution_result.get('answer', ''))
                else:
                    response["answer"] = mensuration_result.get('answer', spatial_resolution_result.get('answer', ''))

                response["pipeline_used"] = mensuration_result.get('pipeline', response["pipeline_used"])
                if mensuration_result.get('bounding_boxes'):
                    response["bounding_boxes"] = mensuration_result['bounding_boxes']
                if mensuration_result.get('metadata'):
                    response["metadata"].update(mensuration_result['metadata'])

                return self._attach_common_metadata(response)

            response["answer"] = spatial_resolution_result.get("answer", "")
            return self._attach_common_metadata(response)

        # Search storage first
        storage_result = await self._query_storage(query_info, objects)
        if storage_result and storage_result.get('partial'):
            requires_reasoning = True
        
        if storage_result and storage_result.get('found') and not requires_reasoning:
            # Format response based on query type
            if qtype == QueryType.GROUNDING:
                # GROUNDING: Return OBBs only
                found_objects = storage_result.get('objects', [])
                response["bounding_boxes"] = self._format_bounding_boxes(found_objects)
                response["answer"] = self._format_obbs_output(found_objects)
                response["pipeline_used"] = "storage"
                
            elif qtype == QueryType.COUNTING:
                # COUNTING: Return number only
                count = storage_result.get('count', 0)
                response["answer"] = str(count)
                response["pipeline_used"] = "storage"
                
            elif qtype == QueryType.BINARY:
                # BINARY: Return Yes/No only
                response["answer"] = storage_result.get('answer', 'No')
                response["pipeline_used"] = "storage"
                
            elif qtype == QueryType.NUMERIC:
                # NUMERIC: Return number only
                relevant_objects = storage_result.get('objects', [])
                attr_name = storage_result.get('attribute') or (query_info.get('attributes') or ['area'])[0]
                if relevant_objects and attr_name:
                    attr_name = attr_name or query_info.get('attributes', ['area'])[0]
                    attr_name = attr_name or 'area'
                    attr, value, source_obj = self._extract_measurement_from_objects(relevant_objects, [attr_name])
                    if value is not None:
                        response_value = self._metric_to_string(value) or str(value)
                        response["answer"] = response_value
                        truncated_value = self._truncate_metric(value)
                        if truncated_value is not None and source_obj:
                            response["measurements"] = [{
                                "id": source_obj.get('id'),
                                "class": source_obj.get('class'),
                                attr or attr_name: truncated_value
                            }]
                        response["metadata"]["needs_spatial_resolution"] = False
                    else:
                        response["answer"] = "0"
                else:
                    response["answer"] = "0"
                response["pipeline_used"] = "storage"
                
            else:
                response["answer"] = storage_result.get('answer', '')
                response["pipeline_used"] = "storage"
            
            # If partial (semantic), refine with VLM
            if storage_result.get('partial'):
                vlm_result = await self._pipeline_vlm(query, query_info, objects)
                if vlm_result.get('answer'):
                    # SEMANTIC: Max 5 words
                    response["answer"] = vlm_result['answer']
                    response["pipeline_used"] = "storage + vlm"
                if vlm_result.get('metadata'):
                    response["metadata"].update(vlm_result['metadata'])
                if vlm_result.get('needs_spatial_resolution'):
                    response["metadata"]["needs_spatial_resolution"] = True
            
            return self._attach_common_metadata(response)

        if storage_result and storage_result.get('found') and requires_reasoning:
            reasoning_result = await self._pipeline_reasoning(
                query,
                query_info,
                objects,
                base_answer=storage_result.get('answer'),
                storage_snapshot=storage_result
            )
            self._merge_reasoning_into_response(response, reasoning_result)
            if qtype == QueryType.COUNTING and reasoning_result.get('count') is not None:
                response["answer"] = str(reasoning_result['count'])
            if reasoning_result.get('raw', {}).get('unable_to_answer'):
                fallback_objects = reasoning_result.get('context_objects', objects)
                fallback = await self._pipeline_vlm(query, query_info, fallback_objects)
                if fallback.get('answer'):
                    response["answer"] = fallback['answer']
                    base_pipeline = response.get("pipeline_used") or "vlm_reasoning"
                    response["pipeline_used"] = f"{base_pipeline} + vlm_backup"
            return self._attach_common_metadata(response)
        
        # If reasoning still required (storage missing or insufficient), delegate to reasoning pipeline
        if requires_reasoning:
            reasoning_result = await self._pipeline_reasoning(
                query,
                query_info,
                objects
            )
            self._merge_reasoning_into_response(response, reasoning_result)
            if qtype == QueryType.COUNTING and reasoning_result.get('count') is not None:
                response["answer"] = str(reasoning_result['count'])
            if reasoning_result.get('raw', {}).get('unable_to_answer'):
                fallback_objects = reasoning_result.get('context_objects', objects)
                fallback = await self._pipeline_vlm(query, query_info, fallback_objects)
                if fallback.get('answer'):
                    response["answer"] = fallback['answer']
                    base_pipeline = response.get("pipeline_used") or "vlm_reasoning"
                    response["pipeline_used"] = f"{base_pipeline} + vlm_backup"
            return self._attach_common_metadata(response)

        # Route to pipelines
        if qtype == QueryType.GROUNDING:
            return self._attach_common_metadata(response)
            found_objects = result.get('objects', [])
            response["bounding_boxes"] = self._format_bounding_boxes(found_objects)
            response["answer"] = self._format_obbs_output(found_objects)
            response["pipeline_used"] = "vlm"
        
        elif qtype == QueryType.COUNTING:
            if query_info['is_vrs_query']:
                # VRS counting from storage
                count = sum(1 for obj in objects if any(
                    cls in obj['class'].lower() for cls in query_info['classes']
                ))
                response["answer"] = str(count)
                response["pipeline_used"] = "storage"
            else:
                # Non-VRS counting with SAM
                result = await self._pipeline_counting(query, query_info)
                count = result.get('count')
                if count is None:
                    fallback_objects = self._filter_objects_by_classes(objects, query_info.get('classes', []))
                    if fallback_objects:
                        count = len(fallback_objects)
                        response["bounding_boxes"] = self._format_bounding_boxes(fallback_objects)
                        response["pipeline_used"] = "storage"
                        response["answer"] = str(count)
                        return self._attach_common_metadata(response)
                    response["answer"] = result.get('answer', '')
                    response["pipeline_used"] = result.get('pipeline', 'sam_counting')
                else:
                    if count == 0 and query_info.get('classes'):
                        fallback_objects = self._filter_objects_by_classes(objects, query_info['classes'])
                        if fallback_objects:
                            count = len(fallback_objects)
                            response["bounding_boxes"] = self._format_bounding_boxes(fallback_objects)
                            response["pipeline_used"] = "storage + sam_counting"
                            response["answer"] = str(count)
                            return self._attach_common_metadata(response)
                    response["answer"] = str(count)
                    response["pipeline_used"] = result.get('pipeline', 'sam_counting')
            return self._attach_common_metadata(response)
        
        elif qtype == QueryType.NUMERIC:
            result = await self._pipeline_mensuration(query, query_info, objects)
            measurements = self._truncate_measurements(result.get('measurements', []))
            if measurements:
                # Return first measurement value
                attr = query_info.get('attributes', ['area'])[0]
                value = measurements[0].get(attr, 0)
                formatted_value = self._metric_to_string(value)
                if formatted_value is not None:
                    response["answer"] = formatted_value
                else:
                    response["answer"] = str(value)
            else:
                response["answer"] = result.get('answer', "0")
            response["measurements"] = measurements
            response["pipeline_used"] = result.get('pipeline', 'sam_mensuration')
            if result.get('bounding_boxes'):
                response["bounding_boxes"] = result['bounding_boxes']
        
        elif qtype == QueryType.BINARY:
            result = await self._pipeline_vlm(query, query_info, objects)
            # Extract Yes/No from VLM response
            answer = result.get('answer', '').lower()
            positive_markers = ['yes', 'true', 'correct', 'present', 'exists', 'affirmative']
            negative_markers = ['no', 'false', 'absent', 'none']
            if any(marker in answer for marker in positive_markers):
                response["answer"] = "Yes"
            elif any(marker in answer for marker in negative_markers):
                response["answer"] = "No"
            else:
                response["answer"] = result.get('answer', '')
            response["pipeline_used"] = "vlm"
        
        elif qtype == QueryType.SEMANTIC:
            result = await self._pipeline_vlm(query, query_info, objects)
            # SEMANTIC: Max 5 words
            response["answer"] = result.get('answer', '')
            response["pipeline_used"] = "vlm"
        
        elif qtype == QueryType.CAPTIONING:
            result = await self._pipeline_vlm(query, query_info, objects)
            # CAPTIONING: Max 50 words
            response["answer"] = result.get('answer', '')
            response["pipeline_used"] = "vlm"
        
        else:
            # Unknown type
            # print(f"Unknown query type: {qtype}")
            result = await self._pipeline_vlm(query, query_info, objects)
            response["answer"] = result.get('answer', '')
            response["pipeline_used"] = "vlm_fallback"
        
        return self._attach_common_metadata(response)
    
    def _format_obbs_output(self, objects: List[Dict]) -> str:
        """Format OBBs as JSON string"""
        obbs = []
        for obj in objects:
            bbox = obj.get('bbox', [])
            if isinstance(bbox, list) and len(bbox) >= 4:
                obb = {
                    "object_id": obj.get('id', ''),
                    "obbox": [
                        float(bbox[0]),  # center_x
                        float(bbox[1]),  # center_y
                        float(bbox[2]),  # width
                        float(bbox[3]),  # height
                        float(bbox[4]) if len(bbox) > 4 else 0.0  # angle
                    ],
                    "box_points": obj.get('box', [])
                }
                obbs.append(obb)
        return json.dumps(obbs, indent=2)
    
    async def _query_storage(self, query_info: Dict, objects: List[Dict]) -> Optional[Dict]:
        """Query storage for answers"""
        qtype = query_info['type']
        classes = query_info['classes']
        attributes = query_info['attributes']
        
        if qtype == QueryType.GROUNDING:
            if not classes:
                return None
            
            found_objects = [obj for obj in objects if any(
                cls in obj['class'].lower() for cls in classes
            )]
            
            if found_objects:
                return {
                    "found": True,
                    "answer": f"Found {len(found_objects)} {classes[0]}(s) in the image.",
                    "objects": found_objects
                }
            else:
                return {"found": False, "answer": "", "objects": []}
        
        elif qtype == QueryType.COUNTING and query_info['is_vrs_query']:
            count = sum(1 for obj in objects if any(
                cls in obj['class'].lower() for cls in classes
            ))
            return {
                "found": True,
                "answer": f"There are {count} {classes[0]}(s) in the image.",
                "count": count
            }

        elif qtype == QueryType.BINARY and classes:
            matched_objects = [
                obj for obj in objects if any(cls in obj['class'].lower() for cls in classes)
            ]
            answer = "Yes" if matched_objects else "No"
            return {
                "found": True,
                "answer": answer,
                "objects": matched_objects,
                "count": len(matched_objects)
            }
        
        elif qtype == QueryType.NUMERIC:
            if not attributes or not classes:
                return None

            attr = attributes[0]
            relevant_objects = [
                obj for obj in objects
                if any(cls in obj.get('class', '').lower() for cls in classes)
            ]

            objects_with_attr = []
            lines = []
            for obj in relevant_objects:
                value = obj.get(attr)
                if value is None:
                    attr_block = obj.get('attributes')
                    if isinstance(attr_block, dict):
                        value = attr_block.get(attr)
                normalized_value = self._truncate_metric(value)
                if normalized_value is None:
                    continue
                objects_with_attr.append(obj)
                lines.append(f"{obj.get('class', 'object')}: {normalized_value:.2f}")

            if objects_with_attr:
                return {
                    "found": True,
                    "answer": f"Attribute '{attr}' found:\n" + "\n".join(lines[:5]),
                    "objects": objects_with_attr,
                    "attribute": attr
                }
        
        return None
    
    async def _pipeline_vlm(self, query: str, query_info: Dict, objects: List[Dict]) -> Dict:
        """VLM pipeline with query type passed for adapter selection"""
        try:
            resp = await self.client.post(
                f"{VLM_URL}/query",
                json={
                    "session_id": self.session_id,
                    "image_path": self.image_path,
                    "prompt": query,
                    "known_bboxes": objects,
                    "include_history": False,
                    "query_type": query_info['type'].value  # Pass query type for adapter selection
                }
            )
            resp.raise_for_status()
            result = resp.json()
            
            return {"answer": result.get('response', ''), "objects": objects}
        except Exception as e:
            return {"answer": f"VLM error: {str(e)}", "objects": []}
    
    async def _pipeline_counting(self, query: str, query_info: Dict) -> Dict:
        """SAM counting pipeline"""
        try:
            prompt_text = self._compose_object_prompt(query, query_info)
            resp = await self.client.post(
                f"{SAM_URL}/count",
                json={
                    "session_id": self.session_id,
                    "image_path": self.image_path,
                    "prompt": prompt_text
                }
            )
            resp.raise_for_status()
            result = resp.json()
            count = result.get("count", 0)
            
            return {
                "answer": f"There are approximately {count} objects matching your query.",
                "count": count,
                "pipeline": "sam_counting"
            }
        except Exception as e:
            return {"answer": f"Counting error: {str(e)}", "pipeline": "sam_counting_error"}
    
    async def _pipeline_mensuration(
        self,
        query: str,
        query_info: Dict,
        objects: List[Dict],
        target_objects: Optional[List[Dict]] = None
    ) -> Dict:
        """SAM mensuration pipeline - only calculate requested metric"""
        classes = query_info['classes']
        is_vrs = query_info['is_vrs_query']
        attributes = query_info.get('attributes', ['area'])  # Default to area
        
        # Determine which metric to calculate
        requested_metric = attributes[0] if attributes else 'area'
        selection_metric, selection_order = self._determine_selection_hint(query_info)

        if query_info.get('needs_spatial_resolution') and not self.spatial_resolution:
            inline_resolution = self._extract_spatial_resolution(query)
            if inline_resolution:
                self.spatial_resolution = inline_resolution
            else:
                if query_info.get('type') == QueryType.NUMERIC:
                    self.pending_resolution_query = query
                return self._resolution_request_response()
        
        if is_vrs and classes:
            # VRS-Bench mensuration
            candidate_objects = target_objects or [obj for obj in objects if any(
                cls in obj['class'].lower() for cls in classes
            )]
            
            if not candidate_objects:
                return {"answer": "No objects found", "measurements": []}
            try:
                payload = {
                    "session_id": self.session_id,
                    "image_path": self.image_path,
                    "object_prompt": classes[0],
                    "known_bboxes": candidate_objects,
                    "spatial_resolution": self.spatial_resolution,
                    "is_vrs_object": True
                }
                if selection_metric:
                    payload["selection_metric"] = selection_metric
                if selection_order:
                    payload["selection_order"] = selection_order
                resp = await self.client.post(
                    f"{SAM_URL}/mensuration",
                    json=payload
                )
                resp.raise_for_status()
                result = resp.json()
                
                # Update storage
                if result.get('update_lattice'):
                    await self.client.post(
                        f"{STORAGE_URL}/update",
                        json={
                            "session_id": self.session_id,
                            "updates": result['measurements']
                        }
                    )
                
                measurements = self._truncate_measurements(result.get('measurements', []))
                
                # Extract only requested metric value
                if measurements:
                    value = measurements[0].get(requested_metric, 0)
                    formatted_value = self._metric_to_string(value) or str(value)
                    return {
                        "answer": formatted_value,
                        "measurements": measurements,
                        "pipeline": "sam_vrs_mensuration",
                        "bounding_boxes": self._format_bounding_boxes(candidate_objects),
                        "metadata": {"needs_spatial_resolution": False}
                    }
                else:
                    return {"answer": "0", "measurements": []}
            except Exception as e:
                return {"answer": f"Mensuration error: {str(e)}", "measurements": []}
        else:
            # Non-VRS mensuration
            prompt_text = self._compose_object_prompt(query, query_info)
            known_bboxes = target_objects or []
            if not known_bboxes and classes:
                known_bboxes = [
                    obj for obj in objects
                    if any(cls in obj.get('class', '').lower() for cls in classes)
                ]
            try:
                payload = {
                    "session_id": self.session_id,
                    "image_path": self.image_path,
                    "object_prompt": prompt_text,
                    "known_bboxes": known_bboxes,
                    "spatial_resolution": self.spatial_resolution,
                    "is_vrs_object": False
                }
                if selection_metric:
                    payload["selection_metric"] = selection_metric
                if selection_order:
                    payload["selection_order"] = selection_order
                resp = await self.client.post(
                    f"{SAM_URL}/mensuration",
                    json=payload
                )
                resp.raise_for_status()
                result = resp.json()
                measurements = self._truncate_measurements(result.get('measurements', []))
                answer_value = "0"
                if measurements:
                    value = measurements[0].get(requested_metric)
                    formatted_value = self._metric_to_string(value)
                    if formatted_value is not None:
                        answer_value = formatted_value
                    elif value is not None:
                        answer_value = str(value)
                bbox_objects = []
                for measurement in measurements:
                    bbox = measurement.get('bbox')
                    if isinstance(bbox, list) and len(bbox) >= 4:
                        bbox_objects.append({
                            "id": measurement.get('id'),
                            "class": measurement.get('class', prompt_text),
                            "bbox": bbox,
                            "confidence": 1.0,
                            "box": measurement.get('box', bbox)
                        })
                return {
                    "answer": answer_value,
                    "measurements": measurements,
                    "pipeline": "sam_non_vrs_mensuration",
                    "bounding_boxes": self._format_bounding_boxes(bbox_objects),
                    "metadata": {"needs_spatial_resolution": False}
                }
            except Exception as exc:
                return {
                    "answer": f"Mensuration error: {str(exc)}",
                    "measurements": [],
                    "pipeline": "sam_non_vrs_mensuration"
                }

    async def _pipeline_reasoning(
        self,
        query: str,
        query_info: Dict,
        objects: List[Dict],
        base_answer: Optional[str] = None,
        storage_snapshot: Optional[Dict] = None
    ) -> Dict:
        structured_objects = self._filter_objects_by_classes(objects, query_info.get('classes', []))
        if not structured_objects:
            structured_objects = objects

        structured_objects = await self._ensure_measurements(query, query_info, structured_objects, objects)

        metadata_payload = self._prepare_object_metadata(structured_objects)

        try:
            resp = await self.client.post(
                f"{VLM_URL}/query",
                json={
                    "session_id": self.session_id,
                    "image_path": self.image_path,
                    "prompt": query,
                    "known_bboxes": structured_objects,
                    "query_type": query_info['type'].value,
                    "structured_reasoning": True,
                    "object_metadata": metadata_payload,
                    "classes": query_info.get('classes', []),
                    "attributes": query_info.get('attributes', []),
                    "spatial_cues": query_info.get('spatial_reasoning', {}),
                    "base_answer": base_answer
                }
            )
            resp.raise_for_status()
            vlm_result = resp.json()
        except Exception as e:
            return {
                "answer": f"Reasoning error: {str(e)}",
                "selected_objects": [],
                "pipeline": "vlm_reasoning_error",
                "raw": {"error": str(e)}
            }

        structured = vlm_result.get('structured_result', {})
        answer = structured.get('answer') or vlm_result.get('response', '')
        raw_selected = structured.get('selected_object_ids', [])
        if isinstance(raw_selected, (str, int)):
            selected_ids = {str(raw_selected)}
        elif isinstance(raw_selected, list):
            selected_ids = {str(obj_id) for obj_id in raw_selected if obj_id is not None}
        else:
            selected_ids = set()

        selected_objects = []
        if selected_ids:
            for obj in structured_objects:
                obj_id = str(obj.get('id')) if obj.get('id') is not None else str(obj.get('object_id', ''))
                if obj_id in selected_ids:
                    selected_objects.append(obj)

        attributes_to_update = structured.get('attributes_to_update') or []
        if isinstance(attributes_to_update, dict):
            attributes_to_update = [attributes_to_update]
        elif not isinstance(attributes_to_update, list):
            attributes_to_update = []
        applied_attributes = await self._update_storage_attributes(attributes_to_update)

        measurements = []
        for obj in selected_objects:
            measurement_entry = {
                'id': obj.get('id'),
                'class': obj.get('class')
            }
            has_metric = False
            for key in ['area', 'length', 'perimeter']:
                if obj.get(key) is not None:
                    measurement_entry[key] = obj.get(key)
                    has_metric = True
            if has_metric:
                measurements.append(measurement_entry)

        count_value = structured.get('count')
        if isinstance(count_value, str) and count_value.strip().isdigit():
            count_value = int(count_value.strip())
        elif isinstance(count_value, float):
            count_value = int(round(count_value))
        elif not isinstance(count_value, int):
            count_value = None

        return {
            "answer": answer,
            "selected_objects": selected_objects,
            "count": count_value,
            "pipeline": vlm_result.get('method', 'vlm_reasoning'),
            "attributes_applied": applied_attributes,
            "measurements": measurements,
            "raw": structured,
            "context_objects": structured_objects
        }

    def _merge_reasoning_into_response(self, response: Dict, reasoning_result: Optional[Dict]) -> None:
        if not reasoning_result:
            return

        response["pipeline_used"] = reasoning_result.get("pipeline", "vlm_reasoning")
        answer = reasoning_result.get("answer")
        if answer:
            response["answer"] = answer

        count_value = reasoning_result.get("count")
        if count_value is not None and not answer:
            response["answer"] = str(count_value)

        selected_objects = reasoning_result.get("selected_objects", [])
        if selected_objects:
            response["bounding_boxes"] = self._format_bounding_boxes(selected_objects)

        measurements = reasoning_result.get("measurements")
        if measurements:
            response["measurements"] = measurements

        metadata = response.setdefault("metadata", {})
        metadata["reasoning_details"] = reasoning_result.get("raw", {})
        metadata["selected_object_ids"] = [obj.get('id') for obj in selected_objects if obj.get('id')]
        metadata["attributes_applied"] = reasoning_result.get("attributes_applied", [])

    def _filter_objects_by_classes(self, objects: List[Dict], classes: List[str]) -> List[Dict]:
        if not classes:
            return objects
        normalized = [cls.lower().replace('-', ' ').strip() for cls in classes]
        filtered = []
        for obj in objects:
            obj_class = (obj.get('class') or obj.get('original_class') or '').lower().replace('-', ' ')
            if any(token in obj_class for token in normalized):
                filtered.append(obj)
        return filtered

    def _prepare_object_metadata(self, objects: List[Dict]) -> List[Dict]:
        cleaned = []
        for obj in objects:
            entry = {
                "id": str(obj.get('id', obj.get('object_id', ''))),
                "class": obj.get('class') or obj.get('original_class') or '',
                "confidence": obj.get('confidence'),
                "bbox": obj.get('bbox'),
                "box": obj.get('box')
            }
            attributes = {}
            for key, value in obj.items():
                if key in entry or key in ['bbox', 'box']:
                    continue
                if isinstance(value, (list, dict)):
                    continue
                if hasattr(value, "item"):
                    try:
                        value = value.item()
                    except Exception:
                        continue
                if isinstance(value, (str, int, float, bool)) or value is None:
                    attributes[key] = value
                    continue
                try:
                    attributes[key] = float(value)
                except (TypeError, ValueError):
                    continue
            if attributes:
                filtered_attrs = {k: v for k, v in attributes.items() if v is not None}
                if filtered_attrs:
                    entry['attributes'] = filtered_attrs
            cleaned.append(entry)
        return cleaned[:40]

    async def _update_storage_attributes(self, updates: List[Dict]) -> List[Dict]:
        if not updates:
            return []
        flattened_updates = []
        for update in updates:
            obj_id = update.get('id')
            if not obj_id:
                continue
            flattened = {'id': obj_id}
            attrs_block = update.get('attributes') or {}
            for key, value in update.items():
                if key in {'id', 'attributes'}:
                    continue
                flattened[key] = value
            for key, value in attrs_block.items():
                flattened[key] = value
            flattened_updates.append(flattened)

        if not flattened_updates:
            return []
        payload = {
            "session_id": self.session_id,
            "updates": flattened_updates
        }
        try:
            resp = await self.client.post(f"{STORAGE_URL}/update", json=payload)
            resp.raise_for_status()
            return flattened_updates
        except Exception as exc:
            print(f"[Reasoning] Failed to update storage: {exc}")
            return []

    async def _ensure_measurements(
        self,
        query: str,
        query_info: Dict,
        relevant_objects: List[Dict],
        all_objects: List[Dict]
    ) -> List[Dict]:
        spatial = query_info.get('spatial_reasoning', {}) or {}
        comparative = spatial.get('comparative')
        metric_map = {
            'largest': 'area',
            'smallest': 'area',
            'longest': 'length',
            'shortest': 'length'
        }
        metric = metric_map.get(comparative)
        if metric and not query_info.get('is_vrs_query'):
            metric = None

        measurement_attrs = {'area', 'length', 'perimeter'}
        requested_metric = None
        for attr in query_info.get('attributes', []):
            if attr in measurement_attrs:
                requested_metric = attr
                break

        candidate_metric = metric or requested_metric
        if not candidate_metric or not query_info.get('is_vrs_query'):
            return relevant_objects

        missing_metric = any(obj.get(candidate_metric) in (None, 0) for obj in relevant_objects)
        if not missing_metric:
            return relevant_objects

        mensuration_result = await self._pipeline_mensuration(query, query_info, all_objects)
        if mensuration_result.get('measurements'):
            updated_objects = await self._fetch_storage_objects()
            refreshed = self._filter_objects_by_classes(updated_objects, query_info.get('classes', []))
            return refreshed or updated_objects
        return relevant_objects

    def _determine_selection_hint(self, query_info: Dict) -> Tuple[Optional[str], Optional[str]]:
        spatial = query_info.get('spatial_reasoning') or {}
        comparative = (spatial.get('comparative') or '').lower()
        if not comparative:
            return None, None
        mapping = {
            'longest': ('length', 'max'),
            'shortest': ('length', 'min'),
            'largest': ('area', 'max'),
            'biggest': ('area', 'max'),
            'smallest': ('area', 'min'),
            'tiniest': ('area', 'min'),
        }
        return mapping.get(comparative, (None, None))

    def _compose_object_prompt(self, query: str, query_info: Dict) -> str:
        descriptive_attrs = [
            attr for attr in query_info.get('attributes', [])
            if attr not in {'area', 'length', 'perimeter'}
        ]
        parts = descriptive_attrs + query_info.get('classes', [])
        if parts:
            prompt = " ".join(parts).strip()
            if prompt:
                return prompt
        simplified = self._extract_query_target(query)
        if simplified:
            return simplified
        return query

    def _extract_query_target(self, query: str) -> Optional[str]:
        if not query:
            return None
        text = query.strip()
        match = re.search(r'\bof the\s+(.+)', text, re.IGNORECASE)
        if not match:
            match = re.search(r'\bof\s+(.+)', text, re.IGNORECASE)
        candidate = match.group(1) if match else None
        if not candidate:
            match = re.search(r'^(?:what is|what\'s|give me|show me|provide)\s+(.+)', text, re.IGNORECASE)
            if match:
                candidate = match.group(1)
        if not candidate:
            return None
        candidate = re.split(r'[\?\n]', candidate)[0]
        candidate = re.sub(r'\b(area|length|perimeter|size|width|height)\b', '', candidate, flags=re.IGNORECASE)
        candidate = candidate.strip(" ,.:;!?")
        return candidate or None
    
    def _format_bounding_boxes(self, objects: List[Dict]) -> List[Dict]:
        """Format bounding boxes for frontend"""
        bboxes = []
        for obj in objects:
            bbox = obj.get('bbox', [])
            if isinstance(bbox, list) and len(bbox) >= 4:
                center_x = float(bbox[0])
                center_y = float(bbox[1])
                width = float(bbox[2])
                height = float(bbox[3])
                rotation = float(bbox[4]) if len(bbox) > 4 else 0.0

                top_left_x = center_x - width / 2.0
                top_left_y = center_y - height / 2.0

                obj_id = obj.get('id', '')
                bboxes.append({
                    "id": obj_id,
                    "object_id": obj_id,
                    "class": obj.get('class', ''),
                    "confidence": obj.get('confidence', 0),
                    "x": top_left_x,
                    "y": top_left_y,
                    "width": width,
                    "height": height,
                    "rotation": rotation,
                    "obbox": [center_x, center_y, width, height, rotation]
                })
        return bboxes

# Session management: one session per image
active_sessions = {}  # {image_hash: {session_id, processor}}

def get_image_hash(image_file: bytes) -> str:
    """Generate hash for image to detect duplicates"""
    import hashlib
    return hashlib.md5(image_file).hexdigest()

@app.post("/api/analyze")
async def analyze(
    prompt: str = Form(...),
    image: UploadFile = File(...)
):
    """
    Main API endpoint for frontend integration
    Reuses session for same image, creates new session for new image
    """
    print(prompt)
    try:
        # Read image content
        image_content = await image.read()
        image_hash = get_image_hash(image_content)
        
        # Check if we have an active session for this image
        if image_hash in active_sessions:
            # Reuse existing session
            session_id = active_sessions[image_hash]['session_id']
            image_path = active_sessions[image_hash]['image_path']
            processor = active_sessions[image_hash]['processor']
        else:
            # New image - create new session
            session_id = str(uuid.uuid4())
            image_path = UPLOAD_DIR / f"{session_id}_{image.filename}"
            
            # Save image
            with open(image_path, "wb") as f:
                f.write(image_content)
            
            # Create processor and initialize
            processor = QueryProcessor(session_id, str(image_path))
            
            # Initialize session (YOLO + Storage) - only once per image
            init_result = await processor.initialize_session()
            if not init_result['success']:
                await processor.close()
                return JSONResponse(
                    status_code=500,
                    content={
                        "error": "Failed to initialize session",
                        "detail": init_result.get('error', '')
                    }
                )
            
            # Store session
            active_sessions[image_hash] = {
                'session_id': session_id,
                'image_path': str(image_path),
                'processor': processor
            }
        
        # Process query using existing or new session
        result = await processor.process_query(prompt)
        print(result)
        return JSONResponse(content=result)
    
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )

@app.delete("/api/session/clear")
async def clear_all_sessions():
    """Clear all active sessions"""
    for sess_data in active_sessions.values():
        try:
            await sess_data['processor'].close()
        except:
            pass
    active_sessions.clear()
    return {"status": "all sessions cleared"}

@app.get("/api/health")
async def health_check():
    """Check health of all backend services"""
    async with httpx.AsyncClient(timeout=5.0) as client:
        services = {
            "api": "healthy",
            "yolo": "unknown",
            "vlm": "unknown",
            "sam": "unknown",
            "storage": "unknown"
        }
        
        for service_name, url in [
            ("yolo", YOLO_URL),
            ("vlm", VLM_URL),
            ("sam", SAM_URL),
            ("storage", STORAGE_URL)
        ]:
            try:
                resp = await client.get(f"{url}/health")
                services[service_name] = "healthy" if resp.status_code == 200 else "unhealthy"
            except:
                services[service_name] = "unreachable"
        

        return {"services": services}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="192.168.209.81", port=9067, reload=True)
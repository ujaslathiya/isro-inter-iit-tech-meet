"""
Query Classification Module
Classifies user queries using regex patterns with VLM fallback
"""
import re
from typing import Dict, Optional, List
from enum import Enum
import httpx
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class QueryType(Enum):
    GROUNDING = "grounding"          # "where is the car?"
    COUNTING = "counting"            # "how many buildings?"
    NUMERIC = "numeric"              # "what is the area of building?"
    SEMANTIC = "semantic"            # "what color is the car?"
    BINARY = "binary"                # "is there a plane?"
    CAPTIONING = "captioning"        # "describe the image"
    UNKNOWN = "unknown"

class VRSBenchClasses:
    """VRS-Bench object classes (26 classes)"""
    CLASSES = [
        "airplane",
        "airport",
        "baseball-diamond",
        "basketball-court",
        "bridge",
        "chimney",
        "dam",
        "expressway-service-area",
        "expressway-toll-station",
        "golffield",
        "ground-track-field",
        "helicopter",
        "harbor",
        "overpass",
        "roundabout",
        "ship",
        "stadium",
        "storage-tank",
        "soccer-ball-field",
        "swimming-pool",
        "tennis-court",
        "trainstation",
        "vehicle",
        "windmill",
        "container-crane",
        "helipad"
    ]
    
    # Common variations and aliases for better matching
    ALIASES = {
        "plane": "airplane",
        "planes": "airplane",
        "aircraft": "airplane",
        "aeroplane": "airplane",
        "aeroplanes": "airplane",
        "baseball diamond": "baseball-diamond",
        "baseball field": "baseball-diamond",
        "basketball court": "basketball-court",
        "expressway service area": "expressway-service-area",
        "service area": "expressway-service-area",
        "toll station": "expressway-toll-station",
        "expressway toll station": "expressway-toll-station",
        "golf field": "golffield",
        "golf course": "golffield",
        "ground track field": "ground-track-field",
        "track field": "ground-track-field",
        "soccer field": "soccer-ball-field",
        "soccer ball field": "soccer-ball-field",
        "football field": "soccer-ball-field",
        "swimming pool": "swimming-pool",
        "pool": "swimming-pool",
        "tennis court": "tennis-court",
        "train station": "trainstation",
        "railway station": "trainstation",
        "storage tank": "storage-tank",
        "tank": "storage-tank",
        "container crane": "container-crane",
        "crane": "container-crane",
        "ships": "ship",
        "boats": "ship",
        "boat": "ship",
        "dock": "harbor",
        "cars": "vehicle",
        "truck": "vehicle",
        "trucks": "vehicle",
        "vehicles": "vehicle",
        "lorry": "vehicle",
        "lorries": "vehicle",
    }
    
    @classmethod
    def is_vrs_class(cls, text: str) -> bool:
        """Check if text contains VRS-Bench class"""
        text_lower = text.lower()
        
        # Check direct class match
        if any(vrs_class in text_lower for vrs_class in cls.CLASSES):
            return True
        
        # Check aliases
        if any(alias in text_lower for alias in cls.ALIASES.keys()):
            return True
        
        return False
    
    @classmethod
    def extract_classes(cls, text: str) -> List[str]:
        """Extract all VRS-Bench classes mentioned in text"""
        text_lower = text.lower()
        # Normalize: replace underscores and hyphens with spaces
        text_normalized = text_lower.replace('_', ' ').replace('-', ' ')
        found = []
        
        # Check direct class names (normalized)
        for vrs_class in cls.CLASSES:
            vrs_class_normalized = vrs_class.replace('_', ' ').replace('-', ' ')
            if vrs_class_normalized in text_normalized:
                found.append(vrs_class_normalized)
        
        # Check aliases and map to canonical names (normalized)
        for alias, canonical in cls.ALIASES.items():
            if alias in text_normalized:
                canonical_normalized = canonical.replace('_', ' ').replace('-', ' ')
                if canonical_normalized not in found:
                    found.append(canonical_normalized)
        
        return found
    
    @classmethod
    def normalize_class_name(cls, text: str) -> str:
        """Normalize class name to canonical VRS-Bench name"""
        text_lower = text.lower().strip()
        
        # Check if it's already a canonical name
        if text_lower in cls.CLASSES:
            return text_lower
        
        # Check aliases
        if text_lower in cls.ALIASES:
            return cls.ALIASES[text_lower]
        
        return text_lower

class QueryClassifier:
    def __init__(self, vlm_url: str = "http://localhost:8035", vlm_timeout: int = 10):
        # Regex patterns for query classification
        self.patterns = {
            QueryType.GROUNDING: [
                r'\b(where|locate|find|position|show|point out|identify|mark|detect)\b',
                r'\b(identify|mark|detect)\b.*\b(location|position)\b',
            ],
            QueryType.COUNTING: [
                r'\b(how many|count|number of)\b',
                r'\b(total|sum of)\b.*\b(objects|items)\b',
            ],
            QueryType.NUMERIC: [
                r'\b(area|size|dimension|length|width|height|perimeter)\b',
                r'\bwhat is the (area|size|length|perimeter)\b',
                r'\bmeasure\b',
            ],
            QueryType.SEMANTIC: [
                r'\b(what color|what colour|what type|what kind|describe)\b',
                r'\b(material|texture|condition|state)\b',
            ],
            QueryType.BINARY: [
                r'^(is there|are there|does|do|can you see)\b',
                r'\b(yes or no|true or false)\b',
            ],
            QueryType.CAPTIONING: [
                r'\b(describe|caption|tell me about|what do you see)\b.*\b(image|scene|picture)\b',
                r'^(what is in|what\'s in)\b.*\b(image|picture)\b',
            ],
        }
        
        # Compile regex patterns
        self.compiled_patterns = {
            qtype: [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
            for qtype, patterns in self.patterns.items()
        }
        
        # VLM fallback configuration
        self.vlm_url = vlm_url
        self.vlm_timeout = vlm_timeout
        self.query_cache = {}  # Session-level cache for VLM classifications
    
    
    def _call_vlm_classifier(self, query: str) -> Optional[Dict]:
        """
        Call VLM service to classify query when regex fails or to enrich heuristics.
        Returns a payload containing QueryType, confidence, and reasoning flag when available.
        """
        # Check cache first
        if query in self.query_cache:
            logger.info(f"[Classifier] Cache hit for: {query[:50]}...")
            return self.query_cache[query]
        
        try:
            logger.info(f"[Classifier] Calling VLM classifier for: {query[:50]}...")
            
            with httpx.Client(timeout=self.vlm_timeout) as client:
                resp = client.post(
                    f"{self.vlm_url}/classify",
                    json={"query": query}
                )
                resp.raise_for_status()
                result = resp.json()
                
                classified_type_str = result.get("classified_type", "unknown").lower()
                confidence = result.get("confidence", 0.0)
                reasoning = result.get("reasoning", "")
                requires_reasoning = bool(result.get("requires_reasoning", False))
                
                logger.info(f"[Classifier] VLM classified as: {classified_type_str} (conf: {confidence}) - {reasoning}")
                
                # Map string type to QueryType enum
                type_mapping = {
                    "grounding": QueryType.GROUNDING,
                    "counting": QueryType.COUNTING,
                    "numeric": QueryType.NUMERIC,
                    "semantic": QueryType.SEMANTIC,
                    "binary": QueryType.BINARY,
                    "captioning": QueryType.CAPTIONING,
                    "unknown": QueryType.UNKNOWN,
                }
                
                classified_type = type_mapping.get(classified_type_str, QueryType.UNKNOWN)
                payload = {
                    "type": classified_type,
                    "confidence": confidence,
                    "requires_reasoning": requires_reasoning,
                    "source": "vlm"
                }
                # Only cache if confidence is reasonable
                if confidence >= 0.35:
                    self.query_cache[query] = payload
                
                return payload
        
        except httpx.TimeoutException:
            logger.warning(f"[Classifier] VLM timeout for query: {query[:50]}...")
            return None
        except httpx.ConnectError:
            logger.warning(f"[Classifier] VLM connection error for query: {query[:50]}...")
            return None
        except Exception as e:
            logger.warning(f"[Classifier] VLM error: {str(e)} for query: {query[:50]}...")
            return None

    def _infer_reasoning_flag(self, query: str, spatial_reasoning: Dict) -> bool:
        query_lower = query.lower()
        reasoning_keywords = [
            "largest", "smallest", "biggest", "leftmost", "rightmost",
            "topmost", "bottommost", "second", "third", "closest",
            "nearest", "furthest", "farthest", "between", "within"
        ]

        if spatial_reasoning.get('extreme'):
            return True

        if spatial_reasoning.get('comparative') or spatial_reasoning.get('ordinal'):
            return True

        if any(keyword in query_lower for keyword in reasoning_keywords):
            return True

        return False
    
    def classify(self, query: str) -> Dict:
        """
        Classify query and extract relevant information
        
        Returns:
            {
                'type': QueryType,
                'query': str,
                'classes': List[str],  # VRS-Bench classes mentioned
                'is_vrs_query': bool,
                'attributes': List[str],  # Attributes mentioned (color, area, etc.)
                'needs_spatial_resolution': bool,
                'spatial_reasoning': Dict  # Position, comparative, ordinal cues
            }
        """
        query = query.strip()
        
        # Extract spatial reasoning cues
        spatial_reasoning = self._extract_spatial_reasoning(query)
        attributes = self._extract_attributes(query)
        classes = VRSBenchClasses.extract_classes(query)
        is_vrs = VRSBenchClasses.is_vrs_class(query)

        vlm_payload = None
        requires_reasoning = self._infer_reasoning_flag(query, spatial_reasoning)

        # Determine base type using heuristics
        determined_type = None
        needs_spatial_resolution = False

        if self._matches_type(query, QueryType.NUMERIC):
            determined_type = QueryType.NUMERIC
            needs_spatial_resolution = True
        else:
            for qtype in [QueryType.GROUNDING, QueryType.COUNTING, QueryType.BINARY,
                          QueryType.SEMANTIC, QueryType.CAPTIONING]:
                if self._matches_type(query, qtype):
                    determined_type = qtype
                    break

        classified_by = 'regex'

        if determined_type is None:
            # Fall back to VLM only when regex rules cannot classify
            vlm_payload = self._call_vlm_classifier(query)
            if vlm_payload:
                determined_type = vlm_payload['type']
                needs_spatial_resolution = (determined_type == QueryType.NUMERIC)
                classified_by = 'vlm'
            else:
                determined_type = QueryType.UNKNOWN
                classified_by = 'unknown'
        else:
            # Regex provided a type; consult VLM only if type is still unknown
            if determined_type == QueryType.UNKNOWN:
                vlm_payload = self._call_vlm_classifier(query)

        if spatial_reasoning.get('extreme'):
            requires_reasoning = True

        if vlm_payload and classified_by != 'vlm':
            # Use VLM to refine reasoning flag for ambiguous cases without overriding type
            if vlm_payload.get('requires_reasoning') is not None:
                requires_reasoning = vlm_payload['requires_reasoning']
        elif vlm_payload and classified_by == 'vlm':
            requires_reasoning = vlm_payload.get('requires_reasoning', False)
        else:
            requires_reasoning = self._infer_reasoning_flag(query, spatial_reasoning)

        measurement_attrs = {'area', 'perimeter', 'length'}
        if any(attr in measurement_attrs for attr in attributes):
            needs_spatial_resolution = True

        return {
            'type': determined_type,
            'query': query,
            'classes': classes,
            'is_vrs_query': is_vrs,
            'attributes': attributes,
            'needs_spatial_resolution': needs_spatial_resolution,
            'spatial_reasoning': spatial_reasoning,
            'requires_reasoning': requires_reasoning,
            'classified_by': classified_by
        }
    
    def _matches_type(self, query: str, qtype: QueryType) -> bool:
        """Check if query matches a specific type"""
        patterns = self.compiled_patterns.get(qtype, [])
        return any(pattern.search(query) for pattern in patterns)
    
    def _extract_attributes(self, query: str) -> List[str]:
        """Extract attributes mentioned in query"""
        attributes = []
        attribute_patterns = {
            'color': r'\b(color|colour)\b',
            'area': r'\b(area|size)\b',
            'length': r'\blength\b',
            'perimeter': r'\bperimeter\b',
            'width': r'\bwidth\b',
            'height': r'\bheight\b',
            'material': r'\bmaterial\b',
            'type': r'\b(type|kind)\b',
            'condition': r'\bcondition\b',
            'shape': r'\bshape\b',
        }
        
        for attr, pattern in attribute_patterns.items():
            if re.search(pattern, query, re.IGNORECASE):
                attributes.append(attr)
        
        return attributes
    
    def _extract_spatial_reasoning(self, query: str) -> Dict:
        """Extract spatial reasoning cues from query"""
        spatial_cues = {
            'position': None,
            'comparative': None,
            'ordinal': None,
            'extreme': None
        }
        
        # Position patterns
        position_patterns = {
            'top-left': r'\b(top left|upper left|northwest)\b',
            'top-right': r'\b(top right|upper right|northeast)\b',
            'bottom-left': r'\b(bottom left|lower left|southwest)\b',
            'bottom-right': r'\b(bottom right|lower right|southeast)\b',
            'center': r'\b(center|middle|central)\b',
            'top': r'\b(top|upper)\b',
            'bottom': r'\b(bottom|lower)\b',
            'left': r'\bleft\b',
            'right': r'\bright\b',
        }
        
        for pos, pattern in position_patterns.items():
            if re.search(pattern, query, re.IGNORECASE):
                spatial_cues['position'] = pos
                break
        
        extreme_patterns = {
            'leftmost': r'\b(left\s*-?\s*most|furthest\s+to\s+the\s+left)\b',
            'rightmost': r'\b(right\s*-?\s*most|furthest\s+to\s+the\s+right)\b',
            'topmost': r'\b(top\s*-?\s*most|upper\s*-?\s*most|highest)\b',
            'bottommost': r'\b(bottom\s*-?\s*most|lower\s*-?\s*most|lowest)\b'
        }

        for extreme, pattern in extreme_patterns.items():
            if re.search(pattern, query, re.IGNORECASE):
                spatial_cues['extreme'] = extreme
                break

        # Comparative patterns
        comparative_patterns = {
            'largest': r'\b(largest|biggest|maximum)\b',
            'smallest': r'\b(smallest|tiniest|minimum)\b',
            'longest': r'\blongest\b',
            'shortest': r'\bshortest\b',
        }
        
        for comp, pattern in comparative_patterns.items():
            if re.search(pattern, query, re.IGNORECASE):
                spatial_cues['comparative'] = comp
                break
        
        # Ordinal patterns
        ordinal_patterns = {
            'first': r'\b(first|1st)\b',
            'second': r'\b(second|2nd)\b',
            'third': r'\b(third|3rd)\b',
        }
        
        for ord_val, pattern in ordinal_patterns.items():
            if re.search(pattern, query, re.IGNORECASE):
                spatial_cues['ordinal'] = ord_val
                break
        
        return spatial_cues

# Standalone function for easy import
def classify_query(query: str, vlm_url: str = "http://localhost:8035") -> Dict:
    """
    Classify a user query using regex + VLM fallback.
    
    Args:
        query: User's query text
        vlm_url: URL of VLM service for fallback classification
    
    Returns:
        Dictionary with classification info including 'type' (QueryType enum)
    """
    classifier = QueryClassifier(vlm_url=vlm_url)
    return classifier.classify(query)
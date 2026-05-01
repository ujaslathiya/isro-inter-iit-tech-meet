"""
Attribute Lattice Storage Service with FAISS
Python/Conda Environment: storage_env
Port: 8004
"""
import faiss
import numpy as np
import uuid
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

app = FastAPI(title="Attribute Lattice Storage Service")

class AttributeLattice:
    def __init__(self):
        # 1. The Lattice (Metadata Storage)
        self.lattice = {}
        
        # 2. FAISS Index (Spatial Indexing)
        self.dimension = 2
        self.index = faiss.IndexFlatL2(self.dimension)
        self.id_map = []  # Maps FAISS index ID to UUID strings

    def populate(self, detections):
        """Initial load from YOLO"""
        self.lattice = {}
        self.index.reset()
        self.id_map = []
        
        vectors = []
        
        for det in detections:
            obj_id = det['id']
            xywhr = det['xywhr']
            center_x, center_y = xywhr[0], xywhr[1]
            
            # Normalize class name: replace underscores/hyphens with spaces, lowercase
            class_name = det['class_name'].replace('_', ' ').replace('-', ' ').lower().strip()
            
            # Lattice Entry
            self.lattice[obj_id] = {
                "id": obj_id,
                "class": class_name,
                "original_class": det['class_name'],  # Keep original for reference
                "bbox": xywhr,
                "box": det['box'],
                "confidence": det['confidence'],
                "color": None,
                "area": None,
                "length": None,
                "perimeter": None
            }
            
            self.id_map.append(obj_id)
            vectors.append([center_x, center_y])
            
        if vectors:
            self.index.add(np.array(vectors).astype('float32'))
            print(f"[Storage] Populated {len(vectors)} objects into Lattice & FAISS.")
        
        return len(vectors)

    def query_lattice(self, class_name=None, attribute=None):
        """Search metadata with normalized class names"""
        results = []
        
        # Normalize search class name
        if class_name:
            class_name = class_name.replace('_', ' ').replace('-', ' ').lower().strip()
        
        for obj_id, data in self.lattice.items():
            if class_name and class_name not in data['class']:
                continue
            
            if attribute:
                if data.get(attribute) is not None:
                    results.append(data)
            else:
                results.append(data)
        return results

    def update_lattice(self, updates: list):
        """Dynamic Update from VLM or SAM"""
        updated = []
        for up in updates:
            obj_id = up.get('id')
            if obj_id in self.lattice:
                # Merge keys
                for k, v in up.items():
                    if k != "id":
                        self.lattice[obj_id][k] = v
                print(f"[Storage] Updated Object {obj_id} -> {up}")
                updated.append(obj_id)
        return updated

    def spatial_search(self, x, y, k=5):
        """Find k nearest objects to (x, y) using FAISS"""
        if self.index.ntotal == 0:
            return []
        
        query_vector = np.array([[x, y]]).astype('float32')
        distances, indices = self.index.search(query_vector, min(k, self.index.ntotal))
        
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx < len(self.id_map):
                obj_id = self.id_map[idx]
                obj_data = self.lattice[obj_id].copy()
                obj_data['distance'] = float(dist)
                results.append(obj_data)
        
        return results

    def get_all_objects(self):
        """Return all objects in lattice"""
        return list(self.lattice.values())

    def get_object(self, obj_id):
        """Get single object by ID"""
        return self.lattice.get(obj_id)

    def clear(self):
        """Clear all data"""
        self.lattice = {}
        self.index.reset()
        self.id_map = []

# Storage per session
sessions = {}

def get_lattice(session_id: str) -> AttributeLattice:
    """Get or create lattice for session"""
    if session_id not in sessions:
        sessions[session_id] = AttributeLattice()
    return sessions[session_id]

# --- Request/Response Models ---

class PopulateRequest(BaseModel):
    session_id: str
    detections: List[Dict[str, Any]]

class UpdateRequest(BaseModel):
    session_id: str
    updates: List[Dict[str, Any]]

class QueryRequest(BaseModel):
    session_id: str
    class_name: Optional[str] = None
    attribute: Optional[str] = None

class SpatialSearchRequest(BaseModel):
    session_id: str
    x: float
    y: float
    k: int = 5

# --- Endpoints ---

@app.post("/populate")
async def populate(req: PopulateRequest):
    """Populate lattice from YOLO detections"""
    try:
        lattice = get_lattice(req.session_id)
        count = lattice.populate(req.detections)
        
        return {
            "session_id": req.session_id,
            "objects_stored": count,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/update")
async def update(req: UpdateRequest):
    """Update object attributes (from VLM/SAM)"""
    try:
        lattice = get_lattice(req.session_id)
        updated_ids = lattice.update_lattice(req.updates)
        
        return {
            "session_id": req.session_id,
            "updated_count": len(updated_ids),
            "updated_ids": updated_ids,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
async def query(req: QueryRequest):
    """Query lattice by class and/or attribute"""
    try:
        lattice = get_lattice(req.session_id)
        results = lattice.query_lattice(
            class_name=req.class_name,
            attribute=req.attribute
        )
        
        return {
            "session_id": req.session_id,
            "results": results,
            "count": len(results)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/spatial_search")
async def spatial_search(req: SpatialSearchRequest):
    """Find nearest objects to a point using FAISS"""
    try:
        lattice = get_lattice(req.session_id)
        results = lattice.spatial_search(req.x, req.y, req.k)
        
        return {
            "session_id": req.session_id,
            "query_point": {"x": req.x, "y": req.y},
            "results": results,
            "count": len(results)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/session/{session_id}/all")
async def get_all(session_id: str):
    """Get all objects in session"""
    try:
        lattice = get_lattice(session_id)
        objects = lattice.get_all_objects()
        
        return {
            "session_id": session_id,
            "objects": objects,
            "count": len(objects)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/session/{session_id}/object/{obj_id}")
async def get_object(session_id: str, obj_id: str):
    """Get specific object by ID"""
    try:
        lattice = get_lattice(session_id)
        obj = lattice.get_object(obj_id)
        
        if obj is None:
            raise HTTPException(status_code=404, detail="Object not found")
        
        return {
            "session_id": session_id,
            "object": obj
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    """Clear session lattice"""
    if session_id in sessions:
        sessions[session_id].clear()
        del sessions[session_id]
    
    return {
        "session_id": session_id,
        "status": "cleared"
    }

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "storage",
        "sessions": len(sessions)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8037)
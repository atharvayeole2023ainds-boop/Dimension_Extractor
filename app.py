import streamlit as st 
import cv2 
import numpy as np 
import pandas as pd 
import json 
import time 
import os 
import math 
import re 
from typing import Dict, List, Optional, Tuple, Any 
from dataclasses import dataclass, asdict 
from PIL import Image 
from concurrent.futures import ThreadPoolExecutor, as_completed 
 
# Google Gemini imports 
import google.generativeai as genai 
from google.generativeai.types import HarmCategory, HarmBlockThreshold 
 
# ==================== CONFIGURATION ==================== 
 
class GeminiConfig: 
    """Configuration settings""" 
    # Expanded model list to include more stable versioned IDs
    MODELS = [
        "gemini-1.5-flash", 
        "gemini-1.5-pro", 
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-2.0-flash-exp",
        "gemini-1.5-flash-002",
        "gemini-1.5-pro-002"
    ] 
    TEMPERATURE = 0.0  # Deterministic 
    MAX_OUTPUT_TOKENS = 8192 
    MIN_CONFIDENCE = 0.75  # CAD heuristics threshold 
     
    API_RETRY_ATTEMPTS = 3 
    API_RETRY_DELAY = 2 
 
# ==================== DATA MODELS ==================== 
 
@dataclass 
class DimensionData: 
    value: str 
    dimension_type: str 
    unit: Optional[str] 
    tolerance: Optional[str] 
    orientation: str 
    position_x: float  # normalized [0,1] 
    position_y: float  # normalized [0,1] 
    angle: float 
    confidence: float 
    context: str 
    reasoning: str 
     
    def to_dict(self) -> Dict: 
        return asdict(self) 
 
@dataclass 
class ExtractionResult: 
    success: bool 
    dimensions: List[DimensionData] 
    processing_time: float 
    token_usage: Dict[str, int] 
    cost_estimate: float 
    heuristics_passed: int 
    error_message: Optional[str] = None 
 
# ==================== CAD HEURISTICS ==================== 
 
def extract_numeric(value): 
    """Extract numeric value from dimension text""" 
    nums = re.findall(r"\d+\.?\d*", value or "") 
    return float(nums[0]) if nums else None 
 
def apply_cad_heuristics(dimensions: List[DimensionData], image: np.ndarray, min_confidence=0.75) -> Tuple[List[DimensionData], int]: 
    """ 
    CAD-specific validation using computer vision + engineering rules 
    Guarantees: No hallucinated dimensions without geometry support 
    """ 
     
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) 
    edges = cv2.Canny(gray, 50, 150) 
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) 
     
    h, w = image.shape[:2] 
    validated = [] 
    passed_count = 0 
     
    for d in dimensions: 
        d.reasoning = d.reasoning or "" 
         
        # 1. GEOMETRY PROXIMITY CHECK 
        x, y = int(d.position_x * w), int(d.position_y * h) 
        r = max(30, min(w, h) // 40) 
        region = edges[max(0,y-r):min(h,y+r), max(0,x-r):min(w,x+r)] 
        
        if region.size > 0:
            edge_density = np.count_nonzero(region) / (region.shape[0] * region.shape[1]) 
        else:
            edge_density = 0

        if edge_density < 0.02:  # Low geometry density 
            d.confidence *= 0.3 
            d.reasoning += " | No nearby geometry" 
         
        # 2. DIAMETER REQUIRES CIRCULAR GEOMETRY 
        if d.dimension_type == "diameter": 
            found_circle = False 
            for cnt in contours: 
                area = cv2.contourArea(cnt) 
                if area < 100: continue 
                (_, _), radius = cv2.minEnclosingCircle(cnt) 
                circularity = area / (math.pi * radius**2 + 1e-6) 
                if circularity > 0.75: 
                    dist = math.hypot(x - cnt[:, 0, 0].mean(), y - cnt[:, 0, 1].mean()) 
                    if dist < radius * 3: 
                        found_circle = True 
                        break 
            if not found_circle: 
                d.confidence *= 0.2 
                d.reasoning += " | Ø without circle" 
         
        # 3. ANGULAR REQUIRES DEGREE SYMBOL 
        if d.dimension_type == "angular" and "°" not in d.value: 
            d.confidence *= 0.3 
            d.reasoning += " | Angular w/o °" 
         
        # 4. CHAMFER VALIDATION 
        if d.dimension_type == "chamfer": 
            v = (d.value or "").lower() 
            if not any(c in v for c in ["c", "x", "×"]): 
                d.confidence *= 0.2 
                d.reasoning += " | Invalid chamfer" 
         
        # 5. SYMBOL CONSISTENCY 
        if d.dimension_type == "radius" and not d.value.upper().startswith("R"): 
            d.confidence *= 0.5 
            d.reasoning += " | R without R prefix" 
        if d.dimension_type == "diameter" and "Ø" not in d.value and "⌀" not in d.value: 
            d.confidence *= 0.5 
            d.reasoning += " | Ø without Ø symbol" 
         
        # 6. SCALE PLAUSIBILITY 
        val = extract_numeric(d.value) 
        max_dim = max(h, w) / 100  # Normalize to ~1% of image 
        if val and val > max_dim * 1000: 
            d.confidence *= 0.3 
            d.reasoning += " | Implausible scale" 
         
        # 7. TOLERANCE DEPENDENCY 
        if d.tolerance and not any( 
            o.dimension_type == d.dimension_type and o.value and not o.tolerance 
            for o in dimensions if o is not d 
        ): 
            d.confidence *= 0.25 
            d.reasoning += " | Orphan tolerance" 
         
        d.confidence = round(min(d.confidence, 0.95), 2) 
         
        if d.confidence >= min_confidence: 
            validated.append(d) 
            passed_count += 1 
     
    return validated, passed_count 
 
# ==================== BACKEND LOGIC ==================== 
 
class ImagePreprocessor: 
    """OpenCV image enhancements""" 
     
    @staticmethod 
    def process(image_bytes: bytes, enable_deskew: bool = True, enable_denoise: bool = True) -> Tuple[bytes, np.ndarray]: 
        """Return both processed bytes and numpy array for heuristics""" 
        nparr = np.frombuffer(image_bytes, np.uint8) 
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR) 
         
        if img is None: 
            raise ValueError("Invalid image") 
         
        # Deskew 
        if enable_deskew: 
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) 
            edges = cv2.Canny(gray, 50, 150, apertureSize=3) 
            lines = cv2.HoughLines(edges, 1, np.pi/180, 200) 
            if lines is not None: 
                angles = [np.degrees(theta)-90 for rho,theta in lines[:,0] if abs(np.degrees(theta)-90) < 45] 
                if angles: 
                    angle = np.median(angles) 
                    if abs(angle) > 0.5: 
                        h, w = img.shape[:2] 
                        M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0) 
                        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE) 
         
        # Denoise + Contrast 
        if enable_denoise: 
            # Use a slightly faster/less memory-intensive denoising for better performance in Streamlit
            img = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21) 
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB) 
            l, a, b = cv2.split(lab) 
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8)) 
            img = cv2.cvtColor(cv2.merge((clahe.apply(l),a,b)), cv2.COLOR_LAB2BGR) 
         
        # Encode 
        _, buffer = cv2.imencode('.png', img) 
        return buffer.tobytes(), img 
 
class GeminiService: 
    """Gemini API wrapper""" 
     
    def __init__(self, api_key: str, model_name: str): 
        genai.configure(api_key=api_key) 
        self.model = genai.GenerativeModel( 
            model_name=model_name, 
            generation_config={ 
                'temperature': GeminiConfig.TEMPERATURE, 
                'response_mime_type': "application/json", 
                'max_output_tokens': GeminiConfig.MAX_OUTPUT_TOKENS 
            } 
        ) 
        self.model_name = model_name 
 
    def _get_cad_prompt(self) -> str: 
        return """ 
You are extracting dimensions from CAD/engineering drawings. Apply CAD standards. 
 
CRITICAL RULES: 
1. ONLY extract dimensions that are EXPLICITLY VISIBLE 
2. No hallucination or inference 
3. Include position_x/position_y as normalized coordinates [0,1] 
4. Classify correctly per ASME/ISO standards 
 
Output ONLY this JSON structure: 
{ 
  "dimensions": [ 
    { 
      "value": "50mm", 
      "dimension_type": "linear|diameter|radius|angular|chamfer|thread|tolerance", 
      "unit": "mm|in|deg|null", 
      "tolerance": "±0.01|null", 
      "orientation": "horizontal|vertical|tilted", 
      "position_x": 0.42, 
      "position_y": 0.35, 
      "angle": 0.0, 
      "confidence": 0.95, 
      "context": "shaft diameter", 
      "reasoning": "Clear Ø symbol with arrows" 
    } 
  ] 
} 
""" 
 
    def _estimate_cost(self, prompt_tok: int, resp_tok: int) -> float: 
        if "pro" in self.model_name: return (prompt_tok * 3.50 + resp_tok * 10.50) / 1_000_000 
        return (prompt_tok * 0.075 + resp_tok * 0.30) / 1_000_000 
 
    def extract(self, image_bytes: bytes) -> ExtractionResult: 
        for attempt in range(GeminiConfig.API_RETRY_ATTEMPTS):
            try: 
                image_part = {"mime_type": "image/png", "data": image_bytes} 
                response = self.model.generate_content([self._get_cad_prompt(), image_part]) 
                 
                # Usage stats 
                usage = response.usage_metadata 
                p_tok = getattr(usage, 'prompt_token_count', 0) 
                r_tok = getattr(usage, 'candidates_token_count', 0) 
                 
                # Parse response 
                try: 
                    data = json.loads(response.text) 
                    raw_dims = data if isinstance(data, list) else data.get("dimensions", []) 
                except: 
                    text = response.text.replace('```json', '').replace('```', '').strip() 
                    data = json.loads(text) 
                    raw_dims = data if isinstance(data, list) else data.get("dimensions", []) 
                 
                dimensions = [DimensionData(**d) for d in raw_dims] 
                 
                return ExtractionResult( 
                    success=True, 
                    dimensions=dimensions, 
                    processing_time=0,  # Updated by caller 
                    token_usage={"prompt": p_tok, "response": r_tok}, 
                    cost_estimate=self._estimate_cost(p_tok, r_tok), 
                    heuristics_passed=0 
                ) 
            except Exception as e: 
                error_str = str(e)
                if "429" in error_str or "quota" in error_str.lower():
                    if attempt < GeminiConfig.API_RETRY_ATTEMPTS - 1:
                        wait_time = GeminiConfig.API_RETRY_DELAY * (2 ** attempt)
                        time.sleep(wait_time)
                        continue
                
                return ExtractionResult( 
                    success=False, 
                    dimensions=[], 
                    processing_time=0, 
                    token_usage={}, 
                    cost_estimate=0.0, 
                    heuristics_passed=0, 
                    error_message=str(e) 
                ) 
 
# ==================== MAIN PROCESSOR ==================== 
 
class DimensionProcessor: 
    def __init__(self, api_key: str, model_name: str): 
        self.preprocessor = ImagePreprocessor() 
        self.service = GeminiService(api_key, model_name) 
     
    def process_single(self, image_bytes: bytes, deskew: bool, denoise: bool) -> ExtractionResult: 
        start_time = time.time() 
         
        try: 
            # Preprocess (get both bytes and numpy) 
            proc_bytes, proc_img = self.preprocessor.process(image_bytes, deskew, denoise) 
             
            # Gemini extraction 
            gemini_result = self.service.extract(proc_bytes) 
             
            if not gemini_result.success: 
                return gemini_result 
             
            # CAD HEURISTICS VALIDATION ⚙️ 
            validated_dims, passed = apply_cad_heuristics( 
                gemini_result.dimensions, proc_img, GeminiConfig.MIN_CONFIDENCE 
            ) 
             
            gemini_result.dimensions = validated_dims 
            gemini_result.heuristics_passed = passed 
            gemini_result.processing_time = time.time() - start_time 
             
            return gemini_result 
             
        except Exception as e: 
            return ExtractionResult( 
                success=False, 
                dimensions=[], 
                processing_time=time.time() - start_time, 
                token_usage={}, 
                cost_estimate=0.0, 
                heuristics_passed=0, 
                error_message=str(e) 
            ) 
 
# ==================== STREAMLIT UI (CLEAN) ==================== 
 
def main(): 
    st.set_page_config(page_title="CAD Dimension Extractor", page_icon="📐", layout="wide") 
     
    col1, col2 = st.columns([3, 1]) 
    with col1: 
        st.title("📐 CAD Dimension Extractor") 
        st.markdown("*Gemini Vision + Engineering Heuristics*") 
    with col2: 
        st.info("⚙️ **CAD Validation**\n• Geometry proximity\n• Circle detection\n• Symbol rules\n• Scale limits") 
     
    # Sidebar 
    with st.sidebar: 
        st.subheader("🔑 API") 
        api_key = st.text_input("Gemini API Key", type="password") 
        model = st.selectbox("Model", GeminiConfig.MODELS, index=0) 

        # Helper to check available models if 404 persists
        if api_key and st.button("🔍 List My Available Models"):
            try:
                genai.configure(api_key=api_key)
                models = [m.name.replace('models/', '') for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
                st.write("Your API key has access to:")
                st.code("\n".join(models))
            except Exception as e:
                st.error(f"Could not list models: {e}")
         
        st.divider() 
        st.subheader("🖼️ Preprocessing") 
        deskew = st.checkbox("Auto-Rotation", value=True) 
        denoise = st.checkbox("Contrast/Noise", value=True) 
         
        batch_mode = st.toggle("📦 Batch Mode", value=False) 
 
    if not api_key: 
        st.warning("👈 Enter Gemini API key") 
        return 
 
    # Use st.cache_resource for the processor to avoid recreating it on every rerun
    @st.cache_resource 
    def get_processor(api_key, model): 
        return DimensionProcessor(api_key, model) 
 
    processor = get_processor(api_key, model) 
 
    # Single file mode 
    if not batch_mode: 
        uploaded = st.file_uploader("Upload CAD Drawing", type=['png', 'jpg', 'tiff', 'jpeg']) 
         
        if uploaded: 
            bytes_data = uploaded.read() 
            col1, col2 = st.columns([1, 1]) 
             
            with col1: 
                st.image(bytes_data, caption="Original", use_container_width=True) 
                if st.button("🚀 Extract + Validate", type="primary"): 
                    with st.spinner("Gemini → CAD Validation"): 
                        result = processor.process_single(bytes_data, deskew, denoise) 
                        st.session_state.result = result 
             
            with col2: 
                if 'result' in st.session_state: 
                    r = st.session_state.result 
                    if r.success: 
                        # Metrics 
                        c1,c2,c3,c4,c5 = st.columns(5) 
                        c1.metric("Found", len(r.dimensions)) 
                        c2.metric("CAD Pass", f"{r.heuristics_passed}/{len(r.dimensions)}") 
                        if r.dimensions:
                            c3.metric("Avg Conf", f"{np.mean([d.confidence for d in r.dimensions]):.0%}") 
                        else:
                            c3.metric("Avg Conf", "N/A")
                        c4.metric("Time", f"{r.processing_time:.1f}s") 
                        c5.metric("Cost", f"${r.cost_estimate:.5f}") 
                         
                        # Table 
                        if r.dimensions:
                            df = pd.DataFrame([d.to_dict() for d in r.dimensions]) 
                            st.dataframe(df[['value','dimension_type','confidence','reasoning']], height=400) 
                             
                            # Downloads 
                            csv = df.to_csv(index=False) 
                            st.download_button("📥 CSV", csv, "dimensions.csv", use_container_width=True) 
                        else:
                            st.info("No dimensions detected.")
                    else: 
                        if "429" in r.error_message:
                            st.error("⚠️ Quota Exceeded (429). Please wait a minute or switch to a different model (like Gemini 1.5 Flash).")
                        else:
                            st.error(f"❌ {r.error_message}") 
    else: 
        # Batch mode implementation
        files = st.file_uploader("Batch upload", accept_multiple_files=True, type=['png','jpg','jpeg','tiff']) 
        if files: 
            st.write(f"Files uploaded: {len(files)}") 
            if st.button(f"Process {len(files)} drawings", type="primary"): 
                results = [] 
                progress_bar = st.progress(0) 
                status_text = st.empty() 
                 
                # Using a smaller pool size for stability in Streamlit Cloud or local
                with ThreadPoolExecutor(max_workers=2) as executor: 
                    futures = []
                    for f in files:
                        futures.append(executor.submit(processor.process_single, f.getvalue(), deskew, denoise))
                        # Small delay between submissions to respect RPM
                        time.sleep(1.0)
                    
                    future_to_file = {futures[i]: files[i].name for i in range(len(files))}
                     
                    for i, future in enumerate(as_completed(future_to_file)): 
                        filename = future_to_file[future] 
                        try: 
                            res = future.result() 
                            results.append({"filename": filename, "result": res}) 
                        except Exception as e: 
                            results.append({"filename": filename, "result": ExtractionResult(False, [], 0, {}, 0.0, 0, str(e))}) 
                         
                        progress_bar.progress((i + 1) / len(files)) 
                        status_text.text(f"Processed {i+1}/{len(files)}: {filename}") 
                 
                st.success("Batch processing complete!") 
                 
                # Summary 
                summary_data = [] 
                for r in results: 
                    res = r["result"] 
                    summary_data.append({ 
                        "Filename": r["filename"], 
                        "Success": res.success, 
                        "Dimensions Found": len(res.dimensions), 
                        "CAD Pass": res.heuristics_passed, 
                        "Time (s)": round(res.processing_time, 2), 
                        "Cost ($)": f"{res.cost_estimate:.5f}", 
                        "Error": "Quota Exceeded (429)" if res.error_message and "429" in res.error_message else (res.error_message if not res.success else "") 
                    }) 
                 
                st.subheader("Batch Summary")
                st.dataframe(pd.DataFrame(summary_data), use_container_width=True) 
                 
                # Detailed Export 
                all_dims = [] 
                for r in results: 
                    res = r["result"] 
                    for d in res.dimensions: 
                        d_dict = d.to_dict() 
                        d_dict["filename"] = r["filename"] 
                        all_dims.append(d_dict) 
                 
                if all_dims: 
                    full_df = pd.DataFrame(all_dims) 
                    csv = full_df.to_csv(index=False) 
                    st.download_button("📥 Download All Results (CSV)", csv, "batch_dimensions.csv", use_container_width=True) 
 
if __name__ == "__main__": 
    main()

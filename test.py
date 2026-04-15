# Load model directly
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

extractor = AutoImageProcessor.from_pretrained("ayoubkirouane/Segments-Sidewalk-SegFormer-B0")
model = SegformerForSemanticSegmentation.from_pretrained("ayoubkirouane/Segments-Sidewalk-SegFormer-B0")

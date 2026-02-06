# Font AI Pipeline

Developer-facing library for reconstructing text and font attributes from images.

## Install

```bash
pip install -r requirements.txt
```

## Usage

```python
from font_ai import FontReconstructionPipeline
import cv2

font_db = ["Roboto", "OpenSans", "Arial"]
pipeline = FontReconstructionPipeline(font_db=font_db)

image = cv2.imread("example.png")
results = pipeline.run(image, image_id="example")

for item in results:
    print(
        item.text,
        item.font_family,
        item.font_size,
        item.style,
        item.baseline,
        item.layout.letter_spacing,
        item.layout.line_spacing,
        item.similarity_score,
    )
```

## Batch Processing

```python
batch = [("doc-1", cv2.imread("doc-1.png")), ("doc-2", cv2.imread("doc-2.png"))]
batch_results = pipeline.run_batch(batch)
for response in batch_results.results:
    print(response.image_id, response.error, len(response.results))
```

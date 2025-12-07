# RoadRecognition-ECS271-Fall2025

## Instance Segmentation Program
- Using SegFormer-B0
TODO

## Object Counting Program
- Using YOLOv11

### Overview
Instructions on how this was trained, how to use infrence, and where benchmarking is done are all in `Count_Objects_In_Scene.ipynb`. I suggest you open this in Google Colab no matter what, even just to read over it and understand it.

### Training
If you just want to train your own model locally, then I've abstracted functionality for this into `training_script.py`. It's a very simple file where you can easily edit the number of epochs. All code to run it should be available in this repository, with two exceptions:

1. the training/testing/validation set - which you'll need to download. The instructions on where to download this from are in the `.ipynb` file, in `Step 0`. It uses a specialized version of BDD100k with data structured for YOLO models from Weights & Biases `av-team/bdd100k-perception/bdd100k-yolov5:v0` - then performs more data cleaning for YOLOv11 specifically.
2. There are two different ways to train this model - either using all 10 of BDD100k's labels, or just the 3 related to vehicles (cars, trucks and busses). To train the later model, you need to change `training_script.py` to point to `dataset_limited.yaml`. More cleaning will need to be done on the data, which there is an excerpt for in `Step 1.2` of the `.ipynb` file.

After getting the data, I suggest running this model from a virtual environment: `python3 -m venv venv`. Then run all python code for the project only when the venv is activated, `source venv/bin/activate`. Before running the script, make sure you have all necessary packages installed (run from your venv): `pip install ultralytics opencv-python pandas torch`. Finally, run `python training_script.py`

### Inference
There are two already trained models in this folder: `segmentation.pt` - which can perform object detection for 1 of BDD100k's 10 classes, and `segmentation_limited.pt`, which only does so for cars, trucks, and busses. The bare-minimum python code to use either of these models is as follows:

```python
from ultralytics import YOLO
trained_model = YOLO('./segmentation_limited')
result = trained_model('<PATH-TO-YOUR-FILE>', save=True)
```

This will produce a file in `runs/detect/predict` with bounding boxes around each object. The `result` object is usable for other things in Python, which we do in our main notebook.
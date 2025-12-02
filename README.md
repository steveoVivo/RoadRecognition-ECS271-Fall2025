# RoadRecognition-ECS271-Fall2025

## Object Counting Program

### Requirements to Run:
I suggest running this code from a virtual environment. For my windows device running Ubuntu on WSL, the command to create one is `python3 -m venv venv`. Then run all python code for the project only when the venv is activated, `source venv/bin/activate`.

Before running the script, make sure you have all necessary packages installed (run from your venv):
`pip install ultralytics opencv-python pandas`

### Programs Available
This project uses ultralytics' YOLOv11 model to perform object counting.

1. `python trainInstanceSegmentation.py` uses the generic YOLOv11 model (yolo11n.pt at the top-level of the directory) to train an object couting model specialized to the provided data. Change `NUM_EPOCHS` at the top of the file to determine how many epochs are used in training.
The output will be a file containing an object counting algorithm, located in `InstanceSegmentation/runs/detect/train/weights/best.pt`

2. `python testObjectCounting.py` will use the model generated above to count objects in the scene. Currently it selects `SAMPLE_SIZE` datapoints and will count how many of each of the specified label is in them, printing the answer to the console.
This code failed to run on my WSL Ubuntu distibution. I created a [Google Colab](https://colab.research.google.com/drive/1Ldv2ab3QHP7KX1tiP7w8E_QV8n4e-U31?usp=sharing) proof-of-concept using example data (brain tumor type detection).

3. `python testInstanceSegmentation.py` is just a proof-of-concept instance segmentation model that labels where each item is in the testing dataset. It will output these to the `InstanceSegmentation/runs/detect/predict#` folders.
This doesn't have anything to do with our project
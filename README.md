# RoadRecognition-ECS271-Fall2025

## Object Counting Program

### Requirements to Run:
If you would like to see, from start to finish, how the model was trained - I suggest you open `Count_Objects_In_Scene.ipynb` in GoogleColab.

If you just want to train your own model, then I've abstracted functionality for this into `training_script.py`. It's a very simple file where you can easily edit the number of epochs. All code to run it should be available in this repository, except the training/testing/validation set - which you'll need to download following the instructions in the ipynb file.
To do this, I suggest running it from a virtual environment: `python3 -m venv venv`. Then run all python code for the project only when the venv is activated, `source venv/bin/activate`. Before running the script, make sure you have all necessary packages installed (run from your venv): `pip install ultralytics opencv-python pandas torch`
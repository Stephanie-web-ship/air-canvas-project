# Air Canvas using OpenCV

A computer vision virtual drawing application that lets users draw on screen using real-time hand gestures captured via webcam.

## Features

- Real-time hand tracking with MediaPipe Hands
- Draw in mid-air using index finger movements with position smoothing
- Top-bar color palette (`RED`, `GREEN`, `BLUE`, `YELLOW`) and `ERASER` mode
- Keyboard shortcuts: `c` to clear the canvas and `q` to quit

## Tech Stack

- Python
- OpenCV (`opencv-python`)
- NumPy
- MediaPipe

## Project Structure

```text
air_canvas_project/
├── air_canvas.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup and Run

```bash
pip install -r requirements.txt
python air_canvas.py
```

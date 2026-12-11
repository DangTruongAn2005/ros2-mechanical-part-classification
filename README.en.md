# ROS 2 Mechanical Part Classification

A ROS 2 + Gazebo Classic simulation of an automated sorting cell. A camera above a conveyor belt sends images to a YOLO26n detector that classifies each part (gear, copper/bronze nut, steel nut). A robot arm then picks the parts and places them into one bin per class.

<!-- Add a GIF or screenshot of the simulation here: ![demo](docs/demo.gif) -->
<!-- Add a demo video link here: [Watch the demo](https://youtu.be/...) -->

## Overview

| Item | Details |
|---|---|
| Task | Detect and classify 3 types of mechanical parts on a conveyor belt |
| Model | YOLO26n (Ultralytics 8.4.175), input size 640 |
| Simulation | Gazebo Classic with ROS 2 Humble |
| Robot | ROBOTIS OpenManipulator-X (4 revolute joints + gripper), modified for this simulation |
| Inference | ONNX Runtime on CPU (preferred) or PyTorch, no GPU needed |

### Classes

The detector uses 3 classes. Nuts of the same shape are separated only by material, so the model must rely on color and surface appearance.

| ID | Class in the model | Part | Name in the simulation |
|---|---|---|---|
| 0 | `gear` | Gear | `gearsd2` |
| 1 | `nutcropper` | Copper/bronze nut | `nutbonze` |
| 2 | `nutsteel` | Steel nut | `nutsteel` |

## How it works

```
Gazebo camera ──► camera_inspection.py ──► /inspection/detections ──► auto_sort.py ──► robot arm
  (image_raw)      (YOLO26n detector)                                  (tracking, IK,      (pick & place
                                                                        pick & place)       into bins)
```

| Node (`src/arm_demo/scripts/`) | Role |
|---|---|
| `product_spawner.py` | Spawns parts onto the conveyor (random, or fixed with `spawn_seed`) |
| `camera_inspection.py` | Receives camera images, runs the detector, publishes detections and an annotated image |
| `ai_detector.py` | Loads the model (ONNX Runtime or PyTorch), pre-processes images, decodes outputs |
| `belt_tracker.py` | Tracks parts moving along the belt |
| `auto_sort.py` | Uses the detections to plan arm motion and place each part in its class bin |
| `arm_kinematics.py` | Inverse kinematics and collision checks for the arm |
| `camera_view.py` | Window that shows the annotated camera image |
| `control_panel.py` | Manual control panel (optional) |

Main topics: `/inspection/camera/image_raw`, `/inspection/detections`, `/inspection/processed_image`, `/arm/set_joint_trajectory`.

## Repository structure

```
.
├── run.sh                  # Launch the simulation
├── setup_ai.sh             # Create the Python AI environment (.venv-ai)
├── requirements-ai.txt     # Python dependencies for the detector
└── src/arm_demo/           # ROS 2 package
    ├── launch/             # display.launch.py
    ├── scripts/            # Python nodes
    ├── src/                # Gazebo plugin (workcell_plugin.cpp)
    ├── urdf/               # Robot description
    ├── worlds/             # Gazebo world (conveyor workcell)
    ├── meshes/             # Robot and part meshes
    └── models/             # Put the trained weights here
```

## Requirements

- Ubuntu 22.04
- ROS 2 Humble with Gazebo Classic (`ros-humble-gazebo-ros-pkgs`)
- `cv_bridge`, `python3-opencv`, `python3-tk`, `python3-numpy`
- `python3-pip`

## Installation

1. Clone the repository and install ROS dependencies:

   ```bash
   git clone https://github.com/DangTruongAn2005/ros2-mechanical-part-classification.git
   cd ros2-mechanical-part-classification
   source /opt/ros/humble/setup.bash
   rosdep install --from-paths src --ignore-src -r -y
   ```

2. Create the Python AI environment (CPU-only PyTorch 2.5.1 and the packages in `requirements-ai.txt`). It creates `.venv-ai` in the workspace, and you do not need to activate it:

   ```bash
   ./setup_ai.sh
   ```

3. Download the trained weights and put them in `src/arm_demo/models/` as `best.pt` (or `best.onnx`). The weights are not stored in this repository.
   Download: [add link to weights here]
   SHA-256 of `best.pt`: `80f1cb51f5c654d820186e79286e7c9ef9e4a6500125f66f995fa786b740d55b`

   If both files exist, `best.onnx` is used automatically. To export ONNX from the weights:

   ```bash
   .venv-ai/bin/yolo export model=src/arm_demo/models/best.pt format=onnx
   ```

4. Build the workspace:

   ```bash
   colcon build --symlink-install
   ```

## Usage

```bash
./run.sh
```

`run.sh` sources ROS 2 Humble and the workspace, then runs `ros2 launch arm_demo display.launch.py`. Launch arguments can be passed through:

```bash
./run.sh gui:=false ai_confidence:=0.5 spawn_seed:=42
```

| Argument | Default | Description |
|---|---|---|
| `gui` | `true` | Show the Gazebo window |
| `automatic` | `true` | Run the automatic spawner and sorting. Set `false` for manual mode |
| `control_panel` | `false` | Open the manual control panel (works when `automatic:=false`) |
| `camera_view` | `true` | Show the annotated camera image |
| `software_rendering` | `true` | Use software OpenGL (useful in WSL or without a GPU) |
| `ai_model` | `models/best.onnx` if present, else `models/best.pt` | Path to the model |
| `ai_confidence` | `0.45` | Detection confidence threshold |
| `ai_threads` | `3` | CPU threads per ONNX Runtime session |
| `ai_workers` | `2` | Parallel detector workers (ONNX only) |
| `spawn_seed` | `-1` | Random seed for part spawning (`-1` = random) |

## Dataset and training

- Images were collected by the author from the simulated camera in the workcell: about 600 images, 3 classes.
- Split: 70% train, 20% validation, 10% test.
- Model: YOLO26n (Ultralytics), initialized from the pretrained `yolo26n.pt` weights, 100 epochs, batch size 16, image size 640, `auto` optimizer, initial learning rate 0.01. All other parameters (augmentation, loss weights...) use the Ultralytics defaults.
- `best.pt` is the best checkpoint on the validation set (epoch 87).
- The dataset is private and is not included in this repository. The training code is not included either.

## Results

Metrics on the validation set after 100 epochs:

| Metric | Value |
|---|---|
| mAP50 | 0.995 |
| mAP50-95 | 0.931 |
| Precision | 0.999 |
| Recall | 0.997 |

Test set (10%): [add results here after evaluating on the test split]

| mAP50-95 | mAP50 |
|---|---|
| ![mAP50-95](docs/metrics_mAP50-95.png) | ![mAP50](docs/metrics_mAP50.png) |
| ![Precision](docs/metrics_precision.png) | ![Recall](docs/metrics_recall.png) |

Confusion matrix on the validation set (confidence threshold 0.25). Confusion between classes is very low, and the remaining errors are mostly false detections on the background:

![Confusion matrix](docs/confusion_matrix.png)

### Limitations

The images come from a simulated camera with a simple scene and visually distinct classes, so these numbers do not predict performance with a real camera. Using this on real parts would require new data with different lighting, backgrounds and camera angles, and the model would need to be retrained and re-evaluated.

## Contributions

- Dataset collection, model training and evaluation: Dang Truong An
- Simulation workcell and robot control: [describe your part, if any]

## Credits and licenses

- Robot geometry and meshes derive from [ROBOTIS OpenManipulator-X](https://github.com/ROBOTIS-GIT/open_manipulator) (Apache-2.0), modified for this simulation (colors, Gazebo position control, feedback, disabled link gravity).
- The conveyor workcell geometry was created locally. [IFRA-Cranfield/IFRA_ConveyorBelt](https://github.com/IFRA-Cranfield/IFRA_ConveyorBelt) was used as a reference.
- The package is licensed under Apache-2.0 (see `src/arm_demo/LICENSE` and `src/arm_demo/NOTICE`). The trained model, part meshes and dataset are the author's own work and are not automatically covered by that license.
- Object detection uses [Ultralytics](https://github.com/ultralytics/ultralytics), which has its own license terms (AGPL-3.0). Check them if you reuse the model or code.

## Author

Dang Truong An - [github.com/DangTruongAn2005](https://github.com/DangTruongAn2005)

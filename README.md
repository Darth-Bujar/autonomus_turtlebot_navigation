# Frontier-Based AprilTag Localization

An autonomous exploration and localization pipeline developed for the [**Autonomous Robotics**](https://cw.fel.cvut.cz/b242/courses/aro/start) course at the [Faculty of Electrical Engineering](https://fel.cvut.cz/en) at [CTU](https://www.cvut.cz/en) in Prague. This project implements a full software stack in **ROS** to navigate an unknown maze, detect hidden AprilTags, and return to a starting position using a TurtleBot.

---

## Project Overview
The primary objective of this system is to autonomously explore an environment, localize the robot relative to an absolute marker with a known position, identify a hidden relative AprilTag, and navigate back to the origin. The architecture integrates Factor Graph optimization, ICP SLAM, and frontier-based exploration to ensure robust performance in both **Gazebo/RVIZ simulations** and **real-world laboratory arenas**.

## Core Features

### 📍 Localization & Factor Graph Optimization
* **Multi-Source Fusion:** Fuses odometry and visual measurements using Factor Graph optimization.
* **Adaptive Tuning:** Optimized measurement costs and optimizer parameters (iterations/loss functions) to ensure convergence.
* **Adverse Motion Handling:** Detects high acceleration or collisions to dynamically adjust measurement weights, mitigating odometry drift.
* **Precision Refinement:** If time permits after locating the marker, the robot plans a direct path back to the tag to refine localization accuracy.

### 🗺️ SLAM (Simultaneous Localization and Mapping)
* **Environment-Specific Configs:** Separate ICP configurations for virtual and physical environments to handle varying noise characteristics.
* **ICP Parameters:** Supports frame-to-map alignment, point-to-plane loss, and normal-based descriptors.
* **Motion Constraints:** Velocity limits are enforced within the control node to maintain mapping consistency during maneuvers.

### 🔍 Frontier Detection & Exploration
* **Occupancy-Based Search:** Utilizes the `visible_occupancy` topic to incorporate unseen wall segments into the search space.
* **Heuristic Selection:** Frontiers are prioritized based on the number of unknown voxels and the physical cost of travel.
* 

### 🚀 Path Planning & Following
* **Path Straightening:** Generates shorter paths with minimal turns to reduce localization error.
* **Dynamic Velocity Scaling:** Automatically adjusts linear velocity based on turning angles and proximity to obstacles.
* **Recovery Behaviors:** Support for "turn-on-spot" maneuvers when the heading error is significant.
* **Safety Logic:** Accounts for mapping imprecision by allowing navigation even if the robot’s current footprint overlaps with perceived occupied space.

---

## Technical Stack
* **Middleware:** ROS (Robot Operating System)
* **Robot Platform:** TurtleBot
* **Environment:** Singularity Container
* **Simulation:** Gazebo, RVIZ

---

## Getting Started

### Prerequisites
The implementation is contained within a **Singularity** environment to ensure all dependencies (Factor Graph libraries, ICP suites) are correctly configured. The enviroment can be downloaded from the subject web page.

### Running the Pipeline
To reproduce the results in a simulated environment, execute the following command inside your singularity shell:

```bash
roslaunch aro_exploration aro_exploration_sim.launch
```
## Credits
- [Ing. Danylo Begim](https://github.com/Darth-Bujar)
- [Ing. Elizaveta Isianova](https://github.com/benythiny)